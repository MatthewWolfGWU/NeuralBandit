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

## Algorithms

(Defaults 1–3 from CLAUDE.md go here as they are implemented: IW probability in NB2/NB3, horizon, baseline hyperparameters.)
