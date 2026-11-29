# NeuralBandit++

Reproduction and extension of Allesiardo, Féraud & Bouneffouf (2014),
*A Neural Networks Committee for the Contextual Bandit Problem*
([arXiv:1409.8191](https://arxiv.org/abs/1409.8191)).

**Paper:** [`paper/NeuralBanditPP.pdf`](paper/NeuralBanditPP.pdf) (6 pages, ACM `sigconf`).

## Results in brief

- **Reproduction.** NB3, LinUCB, linear Thompson sampling and the Banditron land within about 2 points of the
  original paper. NB2 reaches 81.4% (paper: 76%) because we turn off the 1/P importance weights, which
  make single SGD steps up to ~1,400x too large; with them NB2 drops to ~62–64%.
- **H1 (modern training helps on stationary data): not supported.** Turning on AdamW, an inverse-sqrt
  LR schedule, LayerNorm, dropout and GELU lowers accuracy for NB1, NB2 and NB3.
- **H2 (modern training helps after drift): partly.** The decaying LR schedule is what hurts under drift.
  Without it, NB2++ beats NB2 under drift (75.3% vs 70.9%, lower regret on 10/10 seeds) and recovers
  faster after each label change. LayerNorm has no measurable effect.
- **H3 (one network replaces the committee): yes against the ++ committees, no against the original NB2,**
  which is still the most accurate model on stationary data.

## Repository layout

```
data/prepare_covertype.py   download + encode Covertype -> data/processed/covertype_94.npz
env/                        looping stream with label-rotation drift; metrics (regret, accuracy, recovery)
bandits/                    NB1/NB2/NB3, EXP3, NeuralBandit++ network bank (nbpp.py), LinUCB, linear TS,
                            Banditron; optional PyTorch backend (torch_bank.py)
configs/                    one YAML per algorithm; configs/experiments/ = one file per experiment
run.py                      one run:  python run.py --config configs/nb2.yaml --seed 0
scripts/                    experiment runner, full sweep (run_all.sh), paper build, PyTorch comparison
analysis/make_figures.py    results/ -> figures/ and tables/ (every number in the paper)
results/                    per-run summaries (<seed>.json); per-step data is not in git (see below)
figures/, tables/           generated outputs used by the paper
paper/                      LaTeX source and the built PDF
docs/assumptions.md         every interpretation of, and deviation from, the original paper
tests/                      pytest suite
```

## Setup

Python 3.11.

```bash
conda create -n neuralbandit --override-channels -c conda-forge python=3.11
conda activate neuralbandit
pip install -r requirements.txt
# optional, only for the PyTorch cross-check backend:
pip install -r requirements-torch.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The paper is built with [Tectonic](https://tectonic-typesetting.github.io/) 0.17.0, a self-contained
LaTeX engine that fetches packages such as `acmart` on first use. It needs no sudo and no full TeX Live:

```bash
conda create -n latex --override-channels -c conda-forge tectonic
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
| exp2b_pp_no_schedule | H1, H2 (post hoc) | 40 | ~9 h |
| exp6 drift recovery | H2 | analysis only | 0 |
| exp7_torch_crosscheck | exploration (not in paper) | 36 | ~57 h (5.0 h wall, 12 workers) |

The full sweep takes ~46 CPU-hours. On the 8-core dev laptop the measured wall time was 9.3 h for
exp1–exp5b plus 3.3 h for exp2b (committee runs are memory-bandwidth bound, ~3.3x effective speedup).
exp2b (NB2++/NB3++ without the LR schedule) was added after exp3 showed the schedule hurt most under drift. Rerunning the same command
resumes it: completed runs are skipped. Experiment design decisions are E1–E7 in
`docs/assumptions.md`.

## PyTorch cross-check backend

`bandits/torch_bank.py` re-implements the network bank with PyTorch autograd and `torch.optim`
(no hand-written gradients or optimizer). Select it in any config with `net.backend: torch`, e.g.
`python run.py --config configs/nb2.yaml --seed 0 --set params.net.backend='"torch"'`.
`tests/test_torch_bank.py` checks that it matches the NumPy banks to 1e-10 from the same initial
weights. It is ~5x slower per step than NumPy (1.4 ms vs 0.3 ms for NB2++), so it is not used for the
main results. `scripts/bench_pytorch.py` times one NB2 step in several NumPy and PyTorch styles.

`configs/experiments/exp7_torch_crosscheck.yaml` reruns NB1/2/3 and NB1/2/3++ (no LR schedule) with
the PyTorch backend: 36 runs, 3 seeds, stationary and drift. The measured wall time was 5.0 h with 12
workers. Compare the results with the NumPy runs on the same seeds with:

```bash
python scripts/run_experiment.py configs/experiments/exp7_torch_crosscheck.yaml --workers 12
python scripts/compare_torch.py
```

Result: NB1 is bit-identical to NumPy after 2.5M steps (stationary and drift). The committees diverge
after a few steps, because EXP3 sampling amplifies float rounding differences, but they land within
the seed-to-seed spread of the NumPy runs. This is an exploration only; it is not in the paper.

## Result data

Git holds each run's summary (`results/<experiment>/<run>/<seed>.json`: resolved config, seed, offset,
git commit, final metrics). The per-step files that `analysis/make_figures.py` reads (`.csv`, `.npz`,
`.pkl`, ~1.3 GB in total) are not in git. To regenerate the figures, either get the archived `results/`
directory from the author, or rerun the sweep with `scripts/run_all.sh` (~46 CPU-hours; every run is
deterministic given its config and seed). The committed `figures/` and `tables/` are the outputs used in
the paper.

## Figures and tables

```bash
python analysis/make_figures.py        # results/ -> figures/*.pdf|png, tables/*.tex
```

| Output | Content |
|---|---|
| `figures/fig1_reproduction_regret` | Paper Figure 1: cumulative regret, stationary and drift (exp 1) |
| `figures/fig2_original_vs_pp_regret` | Original vs ++ vs ++ without LR schedule, regret for NB1/2/3 (exp 2, 2b; H1, H2) |
| `figures/fig3_drift_rolling_accuracy` | Rolling 10k accuracy through the drifts (exp 2; H2) |
| `figures/fig4_leave_one_out` | Change in accuracy when one ++ component is removed (exp 3) |
| `figures/fig5_single_model_grid` | Standalone NB1++ accuracy over the C × LR grid (exp 5) |
| `tables/tab_reproduction.tex` | Accuracy and regret vs the paper (exp 1) |
| `tables/tab_original_vs_pp.tex` | Paired original vs ++ deltas and win counts (exp 2) |
| `tables/tab_pp_no_schedule.tex` | Original vs ++ vs ++ without LR schedule (exp 2b + exp 3) |
| `tables/tab_leave_one_out.tex` | Leave-one-out ablation (exp 3) |
| `tables/tab_importance_weighting.tex` | IW true / none / clipped, SGD vs ++ (exp 4) |
| `tables/tab_single_vs_committee.tex` | Best single NB1++ vs committees (exp 5; H3) |
| `tables/tab_drift_recovery.tex` | Drift recovery times (exp 6; H2) |
| `tables/tab_nb3_exp3.tex` | NB3 per-arm EXP3 diagnostics |
| `tables/macros.tex` | Every number quoted in the paper text, as LaTeX macros |

Sections whose results are missing are skipped. Drift recovery is recomputed from the per-step
rewards, so `--recovery-window` and `--recovery-tol` can be changed without rerunning anything.
For a quick end-to-end check:
`HORIZON=40000 DRIFT_EVERY=10000 OUT=/tmp/smoke scripts/run_all.sh && python analysis/make_figures.py --results /tmp/smoke --figures /tmp/f --tables /tmp/t`.

## Paper

The built paper is committed as `paper/NeuralBanditPP.pdf`. `paper/main.tex` (ACM `sigconf`) pulls every figure from `figures/` and every table and quoted number from
`tables/`, so nothing is typed by hand. Missing assets show as boxed placeholders, so a draft still compiles.

```bash
scripts/build_paper.sh                 # -> paper/build/main.pdf (set TECTONIC=... if it is not on PATH)
cp paper/build/main.pdf paper/NeuralBanditPP.pdf   # refresh the committed copy
FIGURES=1 scripts/build_paper.sh       # regenerate figures/tables from results/ first
```

## Tests

```bash
pytest -q
```

The `processed` tests are skipped until the npz has been built.
