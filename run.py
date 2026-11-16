"""Run one bandit experiment:  python run.py --config configs/x.yaml --seed 0

Writes results/<name>/<seed>.csv (metrics every log_every steps) and
results/<name>/<seed>.json (resolved config, git commit, summary, timing).
A run is fully determined by (config, seed).
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from bandits import make_bandit
from env.metrics import Metrics, recovery_times
from env.stream import N_ARMS, Stream, load_covertype, random_offset

ROOT = Path(__file__).resolve().parent

DEFAULTS = {
    "env": {
        "data": "data/processed/covertype_94.npz",
        "horizon": 2_500_000,
        "drift_every": None,
    },
    "log_every": 1000,
    "params": {},
}


def deep_update(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in new.items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    with open(path) as f:
        cfg = deep_update(DEFAULTS, yaml.safe_load(f) or {})
    if overrides:
        cfg = deep_update(cfg, overrides)
    for key in ("name", "algorithm"):
        if key not in cfg:
            raise ValueError(f"config missing required key {key!r}")
    return cfg


def git_info() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def seed_everything(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Independent generators for the stream offset and the bandit."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
    ss_stream, ss_bandit = np.random.SeedSequence(seed).spawn(2)
    return np.random.default_rng(ss_stream), np.random.default_rng(ss_bandit)


def run(cfg: dict, seed: int, out_dir: str | Path | None = "results", data=None, verbose: bool = True) -> dict:
    env = cfg["env"]
    X, y = data if data is not None else load_covertype(ROOT / env["data"])
    stream_rng, bandit_rng = seed_everything(seed)
    stream = Stream(X, y, env["horizon"], random_offset(len(y), stream_rng), env["drift_every"])
    bandit = make_bandit(cfg["algorithm"], X.shape[1], N_ARMS, bandit_rng, **cfg["params"])
    metrics = Metrics(env["horizon"], cfg["log_every"])

    t0 = time.perf_counter()
    report_every = max(env["horizon"] // 10, 1)
    for t, x, label in stream:
        arm, prob = bandit.select(x)
        reward = float(arm == label)
        bandit.update(x, arm, reward, prob)
        if metrics.record(reward):
            metrics.snapshot(bandit.diagnostics())
        if verbose and (t + 1) % report_every == 0:
            el = time.perf_counter() - t0
            s = metrics.summary()
            print(f"[{cfg['name']} seed={seed}] step {t + 1:,}  acc(last100k)={s['final_accuracy']:.4f}  "
                  f"regret93={s['regret_oracle93']:.0f}  {el:.0f}s ({el / (t + 1) * 1e6:.1f} us/step)", flush=True)
    wall = time.perf_counter() - t0

    summary = metrics.summary()
    summary["wall_seconds"] = wall
    summary["us_per_step"] = wall / env["horizon"] * 1e6
    summary["recovery_times"] = recovery_times(metrics.rewards, stream.drift_steps())
    record = {"config": cfg, "seed": seed, "offset": stream.offset, "git": git_info(), "summary": summary}

    if out_dir is not None:
        d = Path(out_dir) / cfg["name"]
        metrics.save(d / f"{seed}.csv")
        with open(d / f"{seed}.json", "w") as f:
            json.dump(record, f, indent=2, default=float)
    return record


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--horizon", type=int, help="override env.horizon (e.g. for timing)")
    p.add_argument("--out", default="results")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    overrides = {"env": {"horizon": a.horizon}} if a.horizon else None
    cfg = load_config(a.config, overrides)
    rec = run(cfg, a.seed, a.out, verbose=not a.quiet)
    print(json.dumps(rec["summary"], indent=2, default=float))


if __name__ == "__main__":
    main()
