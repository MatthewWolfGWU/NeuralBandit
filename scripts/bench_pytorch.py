"""Time one NB2 committee step (forward all 15x7 networks + update the played arm) in
NumPy (the project's MLPBank / PPBank) versus several PyTorch implementations.

    python scripts/bench_pytorch.py --steps 20000            # needs torch; numpy part uses bandits/
    python scripts/bench_pytorch.py --only numpy             # NumPy only (project env)

Single-threaded (like the sweep) unless --threads is given. Reports microseconds per step.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

HIDDEN = [1, 5, 25, 50, 100]
LRS_SGD = [0.01, 0.1, 1.0]
LRS_ADAM = [1e-4, 3e-4, 1e-3]
K, D = 7, 94


def grid(lrs):
    hs = [h for h in HIDDEN for _ in lrs]
    ls = [l for _ in HIDDEN for l in lrs]
    return hs, ls


def load_data(n):
    z = np.load(ROOT / "data/processed/covertype_94.npz")
    return z["X"][:n].astype(np.float64), z["y"][:n].astype(np.int64)


def timeit(step, X, y, warmup=500):
    for t in range(warmup):
        step(X[t], int(y[t]))
    t0 = time.perf_counter()
    for t in range(warmup, len(X)):
        step(X[t], int(y[t]))
    return 1e6 * (time.perf_counter() - t0) / (len(X) - warmup)


# ----------------------------------------------------------------------------- NumPy
def numpy_step(net):
    from bandits.nbpp import make_bank

    hs, ls = grid(LRS_ADAM if net else LRS_SGD)
    bank = make_bank(D, K, hs, ls, np.random.default_rng(0), net=net)

    def step(x, label):
        out = bank.forward(x)  # (M, K)
        arm = int(out[0].argmax())
        bank.update(x, arm, float(arm == label), 1.0)

    return step


# --------------------------------------------------------------------------- PyTorch
class TorchBank:
    """Same layout as MLPBank: W1 (K, H, D), W2 (K, H), hidden units of all models concatenated."""

    def __init__(self, torch, lrs, device, dtype, adam=False, wd=0.0, sparse=True):
        self.t, self.dev, self.dt, self.adam, self.wd, self.sparse = torch, device, dtype, adam, wd, sparse
        hs, ls = grid(lrs)
        g = torch.Generator().manual_seed(0)
        self.H, self.M = sum(hs), len(hs)
        u = lambda *s: (torch.rand(*s, generator=g, dtype=dtype) - 0.5).to(device)
        self.W1, self.W2 = u(K, self.H, D), u(K, self.H)
        self.seg = torch.repeat_interleave(torch.arange(self.M), torch.tensor(hs)).to(device)
        self.S = torch.zeros(self.H, self.M, dtype=dtype, device=device)  # membership matrix
        self.S[torch.arange(self.H, device=device), self.seg] = 1.0
        self.lr_h = torch.tensor(ls, dtype=dtype, device=device)[self.seg]
        if adam:
            self.m1, self.v1 = torch.zeros_like(self.W1), torch.zeros_like(self.W1)
            self.m2, self.v2 = torch.zeros_like(self.W2), torch.zeros_like(self.W2)
            self.n = torch.zeros(K, dtype=torch.long)

    # hand-written forward/backward, mirrors MLPBank (no autograd)
    def step_manual(self, x, label):
        t = self.t
        with t.inference_mode():
            xt = t.from_numpy(x).to(self.dev, self.dt)
            if self.sparse:
                nz = t.from_numpy(np.flatnonzero(x)).to(self.dev)
                a1 = self.W1[:, :, nz].sum(-1)  # inputs are 0/1
            else:
                a1 = self.W1 @ xt
            h = t.sigmoid(a1)
            out = t.sigmoid((self.W2 * h) @ self.S)  # (K, M)
            arm = int(out[:, 0].argmax())  # sync point, as in the real algorithm
            r = float(arm == label)
            o, hk = out[arm], h[arm]
            d2 = ((o - r) * o * (1 - o))[self.seg]
            d1 = d2 * self.W2[arm] * hk * (1 - hk)
            g2 = d2 * hk
            if not self.adam:
                self.W2[arm] -= self.lr_h * g2
                if self.sparse:
                    self.W1[arm][:, nz] -= (self.lr_h * d1)[:, None]
                else:
                    self.W1[arm] -= t.outer(self.lr_h * d1, xt)
            else:
                self._adam(arm, t.outer(d1, xt), g2)

    def _adam(self, k, g1, g2, b1=0.9, b2=0.999, eps=1e-8):
        self.n[k] += 1
        n = int(self.n[k])
        c1, c2 = 1 - b1 ** n, 1 - b2 ** n
        for W, m, v, g, lr in ((self.W1, self.m1, self.v1, g1, self.lr_h[:, None]),
                               (self.W2, self.m2, self.v2, g2, self.lr_h)):
            m[k].mul_(b1).add_(g, alpha=1 - b1)
            v[k].mul_(b2).addcmul_(g, g, value=1 - b2)
            W[k].mul_(1 - lr * self.wd)
            W[k].sub_(lr / c1 * m[k] / ((v[k] / c2).sqrt() + eps))


class AutogradBank:
    """The 'textbook' PyTorch version: nn-style parameters, autograd, torch.optim."""

    def __init__(self, torch, lrs, device, dtype, opt="sgd", wd=0.0):
        self.t, self.dev, self.dt = torch, device, dtype
        hs, ls = grid(lrs)
        g = torch.Generator().manual_seed(0)
        self.H, self.M = sum(hs), len(hs)
        u = lambda *s: (torch.rand(*s, generator=g, dtype=dtype) - 0.5).to(device).requires_grad_()
        # one parameter pair per arm so the optimizer only steps the played arm's networks
        self.W1 = [u(self.H, D) for _ in range(K)]
        self.W2 = [u(self.H) for _ in range(K)]
        seg = torch.repeat_interleave(torch.arange(self.M), torch.tensor(hs))
        self.S = torch.zeros(self.H, self.M, dtype=dtype)
        self.S[torch.arange(self.H), seg] = 1.0
        self.S = self.S.to(device)
        self.lr_m = torch.tensor(ls, dtype=dtype, device=device)
        # per-model learning rates are folded into the loss (exact for SGD; for Adam we use
        # one lr per arm group, which is only a timing stand-in)
        if opt == "sgd":
            self.opts = [torch.optim.SGD([self.W1[k], self.W2[k]], lr=1.0) for k in range(K)]
        else:
            self.opts = [torch.optim.AdamW([self.W1[k], self.W2[k]], lr=1e-3, weight_decay=wd) for k in range(K)]
        self.sgd = opt == "sgd"

    def step(self, x, label):
        t = self.t
        xt = t.from_numpy(x).to(self.dev, self.dt)
        with t.no_grad():
            out = t.stack([t.sigmoid((self.W2[k] * t.sigmoid(self.W1[k] @ xt)) @ self.S) for k in range(K)])
        arm = int(out[:, 0].argmax())
        r = float(arm == label)
        o = t.sigmoid((self.W2[arm] * t.sigmoid(self.W1[arm] @ xt)) @ self.S)  # (M,)
        loss = 0.5 * ((o - r) ** 2 * (self.lr_m if self.sgd else 1.0)).sum()
        self.opts[arm].zero_grad(set_to_none=True)
        loss.backward()
        self.opts[arm].step()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--only", choices=["numpy", "torch"])
    p.add_argument("--no-gpu", action="store_true")
    a = p.parse_args()
    X, y = load_data(a.steps)
    rows = []

    if a.only != "torch":
        rows.append(("NumPy MLPBank, SGD (original NB2)", timeit(numpy_step(None), X, y)))
        rows.append(("NumPy PPBank, AdamW only", timeit(numpy_step({"optimizer": "adamw", "weight_decay": 0.01}), X, y)))
        full = {"optimizer": "adamw", "weight_decay": 0.01, "lr_schedule": "inverse_sqrt", "norm": "layernorm",
                "dropout": 0.1, "activation": "gelu"}
        rows.append(("NumPy PPBank, full ++", timeit(numpy_step(full), X, y)))

    if a.only != "numpy":
        import torch

        torch.set_num_threads(a.threads)
        cpu = torch.device("cpu")
        f32, f64 = torch.float32, torch.float64
        rows.append(("Torch autograd + optim.SGD, CPU f32", timeit(AutogradBank(torch, LRS_SGD, cpu, f32).step, X, y)))
        rows.append(("Torch autograd + optim.AdamW, CPU f32",
                     timeit(AutogradBank(torch, LRS_ADAM, cpu, f32, "adamw", 0.01).step, X, y)))
        rows.append(("Torch manual SGD, dense, CPU f32",
                     timeit(TorchBank(torch, LRS_SGD, cpu, f32, sparse=False).step_manual, X, y)))
        rows.append(("Torch manual SGD, sparse, CPU f32", timeit(TorchBank(torch, LRS_SGD, cpu, f32).step_manual, X, y)))
        rows.append(("Torch manual SGD, sparse, CPU f64", timeit(TorchBank(torch, LRS_SGD, cpu, f64).step_manual, X, y)))
        rows.append(("Torch manual AdamW, CPU f32",
                     timeit(TorchBank(torch, LRS_ADAM, cpu, f32, adam=True, wd=0.01, sparse=False).step_manual, X, y)))
        if torch.cuda.is_available() and not a.no_gpu:
            gpu = torch.device("cuda")
            rows.append(("Torch manual SGD, GPU f32", timeit(TorchBank(torch, LRS_SGD, gpu, f32, sparse=False).step_manual,
                                                             X[:5000], y[:5000])))
            rows.append(("Torch autograd + optim.AdamW, GPU f32",
                         timeit(AutogradBank(torch, LRS_ADAM, gpu, f32, "adamw", 0.01).step, X[:5000], y[:5000])))

    print(f"\n{'implementation':42s} {'us/step':>8s} {'2.5M-step run':>14s}")
    for name, us in rows:
        print(f"{name:42s} {us:8.0f} {us * 2.5e6 / 6e7:12.1f} min")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
