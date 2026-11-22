"""The PyTorch bank (autograd + torch.optim) must match the NumPy banks (hand-written
backprop and optimizers) step by step when they start from the same weights."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bandits.mlp_bank import MLPBank  # noqa: E402
from bandits.nbpp import PPBank, make_bank  # noqa: E402
from bandits.torch_bank import TorchBank  # noqa: E402

HS, K, D = [1, 3, 8], 4, 20


def sparse_x(rng):
    x = np.zeros(D)
    x[rng.choice(D, 5, replace=False)] = 1.0
    return x


def run_pair(np_bank, t_bank, steps=150, seed=1, vector_scale=False):
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        x = sparse_x(rng)
        o_np, o_t = np_bank.forward(x), t_bank.forward(x)
        np.testing.assert_allclose(o_t, o_np, rtol=0, atol=1e-10)
        arm = int(rng.integers(K))
        r = float(rng.random() < 0.5)
        scale = rng.uniform(0.5, 3.0, size=len(HS)) if vector_scale else float(rng.uniform(0.5, 3.0))
        np_bank.update(x, arm, r, scale)
        t_bank.update(x, arm, r, scale)
    x = sparse_x(rng)
    np.testing.assert_allclose(t_bank.forward(x), np_bank.forward(x), rtol=0, atol=1e-10)


def test_sgd_matches_mlpbank():
    lrs = [0.5, 0.1, 1.0]
    a = MLPBank(D, K, HS, lrs, np.random.default_rng(0))
    b = TorchBank(D, K, HS, lrs, np.random.default_rng(0))
    run_pair(a, b, vector_scale=True)


@pytest.mark.parametrize("opt,wd", [("adam", 0.0), ("adam", 0.01), ("adamw", 0.01), ("sgd", 0.01)])
@pytest.mark.parametrize("norm,act", [("none", "sigmoid"), ("layernorm", "gelu"), ("layernorm", "relu")])
def test_modern_options_match_ppbank(opt, wd, norm, act):
    kw = dict(optimizer=opt, weight_decay=wd, norm=norm, activation=act, lr_schedule="inverse_sqrt",
              schedule_tau=20.0)
    lrs = [1e-2, 3e-3, 1e-3] if opt != "sgd" else [0.5, 0.1, 1.0]
    a = PPBank(D, K, HS, lrs, np.random.default_rng(0), **kw)
    b = TorchBank(D, K, HS, lrs, np.random.default_rng(0), **kw)
    run_pair(a, b)


def test_only_played_arm_changes_under_adam():
    b = TorchBank(D, K, HS, [1e-2] * 3, np.random.default_rng(0), optimizer="adamw", weight_decay=0.01)
    x = sparse_x(np.random.default_rng(3))
    b.update(x, 0, 1.0, 1.0)
    before = [[{n: t.detach().clone() for n, t in p.items()} for p in arm] for arm in b.params]
    b.update(x, 2, 1.0, 1.0)
    for k in range(K):
        for m in range(len(HS)):
            same = all(torch.equal(before[k][m][n], b.params[k][m][n]) for n in before[k][m])
            assert same == (k != 2)


def test_dropout_runs_and_is_seeded():
    kw = dict(optimizer="adamw", weight_decay=0.01, norm="layernorm", activation="gelu", dropout=0.5)
    outs = []
    for _ in range(2):
        b = TorchBank(D, K, HS, [1e-2] * 3, np.random.default_rng(0), **kw)
        rng = np.random.default_rng(1)
        for _ in range(30):
            x = sparse_x(rng)
            b.update(x, int(rng.integers(K)), 1.0, 1.0)
        outs.append(b.forward(x))
    np.testing.assert_array_equal(outs[0], outs[1])


def test_make_bank_backend_switch_and_pickle():
    import pickle

    b = make_bank(D, K, HS, [0.1] * 3, np.random.default_rng(0), net={"backend": "torch", "dropout": 0.1})
    assert isinstance(b, TorchBank)
    assert isinstance(make_bank(D, K, HS, [0.1] * 3, np.random.default_rng(0), net={"backend": "numpy"}), MLPBank)
    x = sparse_x(np.random.default_rng(0))
    b.update(x, 1, 1.0, 1.0)
    c = pickle.loads(pickle.dumps(b))
    np.testing.assert_array_equal(b.forward(x), c.forward(x))
