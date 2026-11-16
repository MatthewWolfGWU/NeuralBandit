# Assumptions and resolved ambiguities

Defaults below are used everywhere unless a config explicitly overrides them.
Do not change these silently; flag any change in the commit message and here.

## Data (`data/prepare_covertype.py`)

| # | Assumption | Rationale |
|---|---|---|
| D1 | Raw data is UCI `covtype.data.gz` (581,012 rows, sha256 `614360d0…5771`), verified on load. | Paper uses the UCI Forest Cover Type dataset. |
| D2 | Bin edges are the 20/40/60/80% quantiles (`np.quantile`, linear interpolation) of each continuous column over the **full** dataset, computed once offline. | Paper says "equal frequencies into five binary variables"; computing them offline over the full data is what the paper implies. This leaks marginal distribution information into the online stream, but not labels. |
| D3 | Bins are left-closed: value `v` goes to bin `#{edges ≤ v}`. | Covertype columns are integer-valued, so ties at edges are unavoidable. Bin occupancy ranges from 16.5% to 22.3% (worst case: Slope). No bin is empty. |
| D4 | Wilderness (4) and soil (40) columns are kept as-is; they are already one-hot. | 50 + 4 + 40 = 94, which matches the paper. |
| D5 | Labels 1..7 are mapped to arms 0..6. | Implementation detail. |
| D6 | Rows are shuffled once with `np.random.default_rng(0).permutation`. The permutation and seed are stored in the npz. Per-run randomness comes only from the stream's random start offset. | "It is shuffled" plus "each run began at a random position". |

## Stream (`env/stream.py`)

| # | Assumption | Rationale |
|---|---|---|
| S1 | At step t (0-based), the stream serves row `(offset + t) mod N` of the once-shuffled data. `offset` is drawn uniformly from the run's seeded RNG. | "Played in loop", plus "each run began at a random position". |
| S2 | Drift: from step t on, the label is `(y + t // drift_every) mod 7`, which is 1→2, …, 7→1 at each drift. The first drift is at t = 500,000. | Paper, Section 5. |

## Metrics (`env/metrics.py`)

| # | Assumption | Rationale |
|---|---|---|
| M1 | "Accuracy" is the mean reward of the arm actually played, exploration included. It is **not** the greedy argmax prediction. | The paper reports the "classification rate" of predictions made online. With γ = 0.005, the difference is at most about 0.5 points. |
| M2 | `regret_oracle93 = 0.93·t − cum_reward`, `regret_perfect = t − cum_reward`. | Paper (93% offline oracle), plus the perfect-oracle variant. |
| M3 | Final accuracy is the mean reward over the last 100k steps. Rolling accuracy uses a 10k window. Both use fewer steps early in a run. | CLAUDE.md. |
| M4 | Drift recovery time is the number of steps after a drift until the trailing 10k-step accuracy is ≥ (accuracy over the 10k steps before the drift) − 0.02. Only windows lying entirely after the drift count, so the minimum is 10k. It is NaN if accuracy hasn't recovered by the next drift or the end of the run. | Without the full-window rule, a window straddling the drift would count as "recovered" immediately. |

## Algorithms

### NeuralBandit1 (`bandits/nb1.py`, `bandits/mlp_bank.py`)

| # | Assumption | Rationale |
|---|---|---|
| A1 | No bias terms by default (`bias: false`). | The paper counts N = dim(X)·C + C connections per network. One-hot input groups always contain a 1, so the first layer still has an implicit bias. |
| A2 | The loss is 0.5·(out − r)². δ includes the sigmoid derivative out·(1 − out). | "Quadratic error function and a sigmoid activation function." |
| A3 | Only the played arm k̃ is updated, with its step scaled by 1/P(k̃). | CLAUDE.md: use the algorithm box, not Eq. (1). |
| A4 | When scores tie, argmax picks the lowest arm index. | Ties don't happen in practice with random init. |

### A5 (decided 2026-11-16): reproduction baseline uses `importance_weighting: false`; the literal 1/P version is kept as a variant

With γ = 0.005, an exploration update is scaled by 1/P = K/γ = 1400. On Covertype, NB1 with
C=25 over 200k steps (seed 0), accuracy over the last 50k steps:

| λ | IW = true (paper) | IW = false | IW clipped at 10 | IW clipped at 100 |
|---|---|---|---|---|
| 0.01 | 0.363 | 0.683 | 0.684 | 0.681 |
| 0.1  | 0.363 | 0.712 | 0.709 | 0.421 |
| 1.0  | 0.388 | 0.746 | 0.746 | 0.127 |

The cause is saturation. One 1400× step pins a non-greedy arm's sigmoid output at about 0, or at about 1 if the
reward was 1. Its gradient out·(1 − out) then vanishes and the arm never recovers. Swapping δ for a
cross-entropy-style (out − r) does not help either (0.13–0.45, oscillation). The implementation
passes a finite-difference gradient check and the Theorem-1 unbiasedness test, so this looks
like a property of the specified algorithm, not a bug.

**Decision:** run both.
- The working reproduction baseline for NB1/NB2/NB3, and the "original" side of the ++
  comparisons, uses `importance_weighting: false`.
- The literal 1/P variant (`*_iwtrue` configs) is run and reported as a faithful-reproduction
  finding.
- Experiment 4 (IW ablation) covers true / false / clipped.
- This deviates from CLAUDE.md's reproduction spec. Say so explicitly in the paper.

