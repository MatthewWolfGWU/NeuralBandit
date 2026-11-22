"""PyTorch re-implementation of the network bank (MLPBank / PPBank), for cross-checking.

Selected with `net: {backend: torch, ...}` in a config; all other `net` keys mean the
same as for PPBank. It is written the "textbook" way so that it shares no gradient or
optimizer code with the NumPy banks:
  - gradients come from autograd (no hand-written backprop),
  - updates come from torch.optim.SGD / Adam / AdamW (no hand-written optimizer),
  - the learning-rate schedule sets each param group's lr.

Layout. Each (model m, arm k) network owns its own parameters, and each arm has its own
optimizer with one param group per learning rate (models sharing an lr share a group). Only
the played arm's optimizer steps, and Adam keeps a per-network step count, as in PPBank
(P2). For speed, a forward pass concatenates the 15 models of an arm into one
(H, D) matrix (hidden units end to end, like MLPBank) and splits the output back per
model with a 0/1 membership matrix. LayerNorm statistics are computed per model over
its own hidden units and skipped for 1-unit models (P5). Weight decay applies to W1/W2
only (P4). Dropout is inverted dropout on hidden activations during updates only (P6).
GELU uses the tanh approximation (P7). Inputs are used dense (all 94 columns).

Initialisation draws W1 and W2 from the same NumPy generator in the same order as
MLPBank, so with float64 and default settings the two banks start identical.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .nbpp import lr_factor


class TorchBank:
    def __init__(
        self,
        n_features: int,
        n_arms: int,
        hidden_sizes: list[int],
        lrs: list[float],
        rng: np.random.Generator,
        init_scale: float = 0.5,
        bias: bool = False,
        optimizer: str = "sgd",
        weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        adam_mode: str = "dense",
        lr_schedule: str = "none",
        schedule_horizon: int | None = None,
        schedule_tau: float = 10_000.0,
        norm: str = "none",
        ln_eps: float = 1e-5,
        dropout: float = 0.0,
        activation: str = "sigmoid",
        dtype: str = "float64",
        threads: int = 1,
    ):
        if bias:
            raise NotImplementedError("bias terms are not used in any experiment (A1)")
        if adam_mode != "dense":
            raise ValueError("the torch backend implements dense Adam only (torch.optim semantics)")
        if norm not in ("none", "layernorm"):
            raise ValueError(f"unknown norm {norm!r}")
        if activation not in ("sigmoid", "relu", "gelu"):
            raise ValueError(f"unknown activation {activation!r}")
        lr_factor(lr_schedule, 0, schedule_horizon, schedule_tau)  # validate early
        torch.set_num_threads(threads)

        self.D, self.K, self.M = n_features, n_arms, len(hidden_sizes)
        self.hidden_sizes = list(map(int, hidden_sizes))
        self.lrs = np.asarray(lrs, dtype=np.float64)
        self.H = sum(self.hidden_sizes)
        self.dt = getattr(torch, dtype)
        self.layernorm, self.ln_eps = norm == "layernorm", ln_eps
        self.dropout, self.activation = dropout, activation
        self.lr_schedule, self.schedule_horizon, self.schedule_tau = lr_schedule, schedule_horizon, schedule_tau
        self.t = 0
        self.gen = torch.Generator().manual_seed(int(rng.integers(2**62)) if dropout > 0 else 0)

        # Same draws as MLPBank: W1 (K, H, D) then W2 (K, H).
        W1 = rng.uniform(-init_scale, init_scale, size=(self.K, self.H, self.D))
        W2 = rng.uniform(-init_scale, init_scale, size=(self.K, self.H))
        starts = np.concatenate([[0], np.cumsum(self.hidden_sizes)[:-1]])
        sl = [slice(s, s + c) for s, c in zip(starts, self.hidden_sizes)]
        P = lambda a: torch.nn.Parameter(torch.tensor(a, dtype=self.dt))
        # params[k][m] = dict of that network's tensors
        self.params = [[{"W1": P(W1[k, s]), "W2": P(W2[k, s])} for s in sl] for k in range(self.K)]
        self.ln_on = [c >= 2 for c in self.hidden_sizes]
        if self.layernorm:
            for k in range(self.K):
                for m, c in enumerate(self.hidden_sizes):
                    if self.ln_on[m]:
                        self.params[k][m]["g"] = torch.nn.Parameter(torch.ones(c, dtype=self.dt))
                        self.params[k][m]["beta"] = torch.nn.Parameter(torch.zeros(c, dtype=self.dt))

        # membership matrix S (H, M), per-unit model size and LayerNorm mask
        seg = np.repeat(np.arange(self.M), self.hidden_sizes)
        self.S = torch.zeros(self.H, self.M, dtype=self.dt)
        self.S[torch.arange(self.H), torch.from_numpy(seg)] = 1.0
        self.size_h = torch.tensor(np.asarray(self.hidden_sizes)[seg], dtype=self.dt)
        self.ln_mask = torch.tensor(np.asarray(self.ln_on)[seg])

        # one optimizer per arm; within it one param group per (model, decayed/not):
        # W1/W2 are decayed, LayerNorm params are not
        if optimizer not in ("sgd", "adam", "adamw"):
            raise ValueError(f"unknown optimizer {optimizer!r}")
        self.opts = []
        for k in range(self.K):
            # models sharing a learning rate share a group (same semantics, far fewer optimizer calls)
            by_key: dict[tuple[float, bool], list] = {}
            for m in range(self.M):
                lr = float(self.lrs[m])
                ps = self.params[k][m]
                by_key.setdefault((lr, True), []).extend([ps["W1"], ps["W2"]])
                if "g" in ps:
                    by_key.setdefault((lr, False), []).extend([ps["g"], ps["beta"]])
            groups = [{"params": v, "lr": lr, "weight_decay": weight_decay if dec else 0.0, "base_lr": lr}
                      for (lr, dec), v in by_key.items()]
            if optimizer == "sgd":
                self.opts.append(torch.optim.SGD(groups, lr=float(self.lrs[0]), foreach=True))
            elif optimizer == "adam":
                self.opts.append(torch.optim.Adam(groups, lr=float(self.lrs[0]), betas=betas, eps=eps, foreach=True))
            else:
                self.opts.append(torch.optim.AdamW(groups, lr=float(self.lrs[0]), betas=betas, eps=eps, foreach=True))

        # detached copy of all arms' concatenated weights for arm selection; refreshed per update
        self._eval = None
        self._x = None

    # ---------------------------------------------------------------- network
    def _cat(self, k: int, detach: bool):
        ps = self.params[k]
        get = (lambda t: t.detach()) if detach else (lambda t: t)
        W1 = torch.cat([get(p["W1"]) for p in ps])  # (H, D)
        W2 = torch.cat([get(p["W2"]) for p in ps])  # (H,)
        if self.layernorm:
            ones = lambda c: torch.ones(c, dtype=self.dt)
            zeros = lambda c: torch.zeros(c, dtype=self.dt)
            g = torch.cat([get(p["g"]) if "g" in p else ones(c) for p, c in zip(ps, self.hidden_sizes)])
            b = torch.cat([get(p["beta"]) if "beta" in p else zeros(c) for p, c in zip(ps, self.hidden_sizes)])
            return W1, W2, g, b
        return W1, W2, None, None

    def _segmean(self, a):  # per-model mean over own hidden units, broadcast back to (..., H)
        return ((a @ self.S) @ self.S.T) / self.size_h

    def _out(self, x, W1, W2, g, b, train: bool):
        a = W1 @ x  # (..., H)
        if self.layernorm:
            c = a - self._segmean(a)
            n = c / torch.sqrt(self._segmean(c * c) + self.ln_eps)
            a = torch.where(self.ln_mask, n * g + b, a)
        if self.activation == "sigmoid":
            h = torch.sigmoid(a)
        elif self.activation == "relu":
            h = torch.relu(a)
        else:
            h = F.gelu(a, approximate="tanh")
        if train and self.dropout > 0:
            keep = torch.rand(h.shape, generator=self.gen, dtype=self.dt) >= self.dropout
            h = h * keep / (1.0 - self.dropout)
        return torch.sigmoid((W2 * h) @ self.S)  # (..., M)

    # ---------------------------------------------------------------- interface
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Eval-mode outputs (no dropout) for every (model, arm): shape (M, K)."""
        with torch.no_grad():
            xt = torch.from_numpy(np.asarray(x, dtype=np.float64)).to(self.dt)
            if self._eval is None:
                cats = [self._cat(k, detach=True) for k in range(self.K)]
                self._eval = [torch.stack([c[i] for c in cats]) if cats[0][i] is not None else None
                              for i in range(4)]  # W1 (K, H, D), W2 (K, H), g, b
            out = self._out(xt, *self._eval, train=False)  # (K, M)
        self._x = x
        return out.T.numpy()

    def update(self, x: np.ndarray, arm: int, reward: float, scale) -> None:
        """One optimizer step on arm `arm` of every model; loss_m = 0.5 * scale_m * (out_m - r)^2."""
        f = lr_factor(self.lr_schedule, self.t, self.schedule_horizon, self.schedule_tau)
        self.t += 1
        opt = self.opts[arm]
        for grp in opt.param_groups:
            grp["lr"] = grp["base_lr"] * f
        xt = torch.from_numpy(np.asarray(x, dtype=np.float64)).to(self.dt)
        sc = torch.as_tensor(np.broadcast_to(np.asarray(scale, dtype=np.float64), (self.M,)).copy(), dtype=self.dt)
        out = self._out(xt, *self._cat(arm, detach=False), train=True)  # (M,)
        loss = (0.5 * sc * (out - reward) ** 2).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if self._eval is not None:
            with torch.no_grad():
                for buf, new in zip(self._eval, self._cat(arm, detach=True)):
                    if buf is not None:
                        buf[arm] = new
        self._x = None

    def loss(self, x: np.ndarray, rewards: np.ndarray) -> np.ndarray:
        """Eval-mode 0.5 (out - r_k)^2 for every (model, arm). Test helper."""
        return 0.5 * (self.forward(x) - rewards[None, :]) ** 2

    # pickling (final-state snapshots): keep tensors, drop the generator object
    def __getstate__(self):
        d = self.__dict__.copy()
        d["gen"] = self.gen.get_state()
        d["_eval"] = None
        return d

    def __setstate__(self, d):
        state = d.pop("gen")
        self.__dict__.update(d)
        self.gen = torch.Generator()
        self.gen.set_state(state)
