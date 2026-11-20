# NeuralBandit++

Reproduction and extension of Allesiardo, Féraud & Bouneffouf (2014),
*A Neural Networks Committee for the Contextual Bandit Problem* (arXiv:1409.8191).

## Setup

Python 3.11.

```bash
conda create -n neuralbandit --override-channels -c conda-forge python=3.11
conda activate neuralbandit
pip install -r requirements.txt
```

## Data preparation

```bash
python data/prepare_covertype.py
```

This downloads UCI Covertype to `data/raw/` and verifies its sha256. It then writes
`data/processed/covertype_94.npz`, which contains:

- `X`: (581012, 94) uint8
- `y`: (581012,) int8 in 0..6
- `perm`, `bin_edges`, `feature_names`, `shuffle_seed`, `raw_sha256`

The build is deterministic and takes about 3 seconds. Encoding choices are listed in
[`docs/assumptions.md`](docs/assumptions.md).

## Stream and metrics

- `env/stream.py`: `Stream(X, y, horizon, offset, drift_every)` serves the shuffled data in a loop, starting at `offset`. With drift enabled it rotates labels every `drift_every` steps.
- `env/metrics.py`: `Metrics.record(reward)` is called once per step. It writes the logged columns every 1,000 steps: step, cumulative reward, both regrets, 10k rolling accuracy, last-100k accuracy, and extras such as EXP3 weights.
- `recovery_times(...)` computes drift recovery time.

## Running

```bash
python run.py --config configs/nb1_c25_lr0.1.yaml --seed 0              # full 2.5M steps (~1 min)
python run.py --config configs/nb1_c25_lr0.1.yaml --seed 0 --horizon 100000
python run.py --config configs/nb2.yaml --seed 0                        # ~4 min
python run.py --config configs/nb3.yaml --seed 0                        # ~4 min
```

Configs ending in `_iwtrue` use the paper's literal 1/P importance weighting. The plain configs
are the reproduction baseline without it; see `docs/assumptions.md` A5. Set
`OMP_NUM_THREADS=1` when running several seeds in parallel.

| Algorithm | µs/step | 2.5M-step run |
|---|---|---|
| NB1 (C=25) | ~25 | ~1 min |
| NB2 (15 models) | ~89 | ~4 min |
| NB3 (15 models) | ~94 | ~4 min |
| LinUCB / linear TS | ~32 | ~80 s |
| Banditron | ~11 | ~30 s |

| NB1++ (full) | ~94 | ~4 min |
| NB2++ / NB3++ (full) | ~325 | ~13.5 min |

NeuralBandit++ configs: `configs/nb1pp.yaml`, `nb2pp.yaml`, `nb3pp.yaml`. The `params.net` block
holds the toggles (optimizer, weight_decay, lr_schedule, norm, dropout, activation);
`importance_weighting` sits next to it. Ablations flip one key.

Configs for the baselines: `configs/linucb.yaml`, `configs/lints.yaml`, `configs/banditron.yaml`.

This writes `results/<name>/<seed>.csv` (metrics) and `results/<name>/<seed>.json`
(resolved config, git commit, offset, summary).

## Experiments

Each experiment is a file in `configs/experiments/` that expands into (config, seed) runs.
Results go to `results/<experiment>/<run>[_drift]/<seed>.{csv,npz,json}`. Seed 0 also gets a
`_state.pkl` (final model). The `.json` is written last and marks a run as complete.

```bash
python scripts/run_experiment.py configs/experiments/exp1_reproduction.yaml --dry-run   # plan + projected time
python scripts/run_experiment.py configs/experiments/exp1_reproduction.yaml --workers 8
scripts/run_all.sh                                   # all experiments, in order; resumable
HORIZON=3000 OUT=/tmp/smoke scripts/run_all.sh       # ~1 min end-to-end smoke test
```

| Experiment | Hypothesis | Runs | CPU time |
|---|---|---|---|
| exp1_reproduction | reproduction | 112 | ~5 h |
| exp2_original_vs_pp | H1, H2 | 80 | ~11 h |
| exp3_leave_one_out | H1, H2 | 120 | ~8 h |
| exp4_importance_weighting | IW ablation | 90 | ~10 h |
| exp5_single_vs_committee (+ exp5b) | H3 | 45 (+20) | ~2.5 h (+1.3 h) |
| exp6 drift recovery | H2 | analysis only | 0 |

The full sweep takes ~37 CPU-hours, about 4.5–5 h on 8 cores. Rerunning the same command
resumes it: completed runs are skipped. Experiment design decisions are E1–E7 in
`docs/assumptions.md`.

## Tests

```bash
pytest -q
```

The `processed` tests are skipped until the npz has been built.
