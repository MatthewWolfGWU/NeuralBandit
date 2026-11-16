# NeuralBandit++ — Deep Learning Final Project

## What this project is
Reproduce and extend **"A Neural Networks Committee for the Contextual Bandit Problem"**
(Allesiardo, Féraud, Bouneffouf, 2014, arXiv:1409.8191), then test whether modern
optimization and regularization (Adam/AdamW, LayerNorm, dropout, weight decay, LR
schedules) improve it. The original PDF is in `docs/neural_bandit.pdf`. Read it
before changing algorithm code.

**Deliverables**
- Research paper, ACM WWW format (`acmart`, `sigconf`), 6–8 pages. **Due Dec 1, 2026.**
- Reproducible GitHub repo: code, README, configs, results, plots, `requirements.txt`.
- Presentation with a live demo or code walkthrough. **Dec 14, 2026.**

**Schedule**
- By Nov 20: reproduction done (NB1/2/3 + LinUCB, linear TS, Banditron).
- Nov 21–26: ++ variants, ablations, drift analysis.
- Nov 25–30: write the paper.

When choosing between polishing and finishing, finish.

## Hypotheses (every experiment should serve one of these)
- **H1**: Modern optimizers and LR schedules converge faster and reach lower cumulative regret on stationary data.
- **H2**: LayerNorm and weight decay improve recovery after concept drift (loss-of-plasticity angle).
- **H3**: With modern training, a single network matches the 15-model EXP3 committee (NB2/NB3), making the committee unnecessary.

## Reproduction spec (from the paper)
**Data**
- UCI Covertype, 581,012 rows.
- Shuffle once with a fixed seed.
- Replay the data in a loop as a stream.
- Each run starts at a random offset (seeded).

**Features**: 94 binary inputs.
- Each of the 10 continuous columns becomes 5 equal-frequency bins, one-hot encoded (50 features).
- Plus 4 wilderness and 40 soil one-hot columns (44 features).
- Assert `X.shape[1] == 94`.
- Bin edges are computed on the full dataset (offline), as the paper implies.

**Actions and reward**: the 7 classes are the arms. Reward is 1 if the chosen arm equals the label, else 0.

**NeuralBandit1**
- One MLP per arm: 94 → C hidden (sigmoid) → 1 (sigmoid).
- Squared-error loss.
- Weights initialized uniformly in (−0.5, 0.5).
- Pure SGD, batch size 1.

**Exploration**: P(k) = (1−γ)·1[k = argmax] + γ/K, with γ = 0.005.
- Only the network of the *played* arm k̃ is updated.
- Its gradient step is scaled by 1/P(k̃) (importance weighting).
- Eq. (1) in the paper writes 1[k̂ = k], but the algorithm box uses the played arm. Use the played arm.

**Model grid**: C ∈ {1, 5, 25, 50, 100} × λ ∈ {0.01, 0.1, 1}, giving M = 15 models.

**EXP3**: γ_model = 0.1.
- P(m) = (1−γ_model)·w_m/Σw + γ_model/M
- On the chosen model m: w_m ← w_m · exp(γ_model · r / (P(m)·M)).
- Compute in log-space to avoid overflow.

**NB2**
- One EXP3 over the 15 NB1 models.
- The chosen model picks the action.
- After the reward, update the played-arm network of **every** model, then update EXP3.

**NB3**: one EXP3 per arm.
- For each arm k, sample a model m_k from that arm's EXP3.
- Score arm k with model m_k's network.
- Use ε-explore on the argmax arm.
- Update the played-arm network of every model.
- Update the EXP3 of the played arm with the reward.

**Regret**: report both.
- `regret_oracle93 = 0.93·t − cumulative_reward`, as in the paper.
- `regret_perfect = t − cumulative_reward`.

**Accuracy**: classification rate over the last 100k steps.

**Non-stationary setting**: every 500k steps, rotate labels (1→2, …, 7→1).

**Runs**: 10 seeds per configuration. Report mean ± std.

**Paper's results to sanity-check against**: final accuracy of NB2 76%, NB3 73%, LinUCB 72%, linear TS 73%, Banditron 57%.

**Ambiguities**: these are our defaults. Document each one in `docs/assumptions.md` and don't silently change it.
1. **Importance weight in NB2/NB3**: we use each model's own P_m(k̃). Alternative to ablate: the mixture probability of k̃.
2. **Horizon**: match the x-axis of Figure 1 in the paper. If unclear, use 2.5M steps, which gives 4 drifts in the non-stationary setting.
3. **Banditron and linear TS hyperparameters**: standard values from their original papers. Record them in the configs.

## NeuralBandit++ (the extension)
These are toggleable per config, so leave-one-out ablations need only config changes:
- `optimizer: sgd | adam | adamw`, plus `weight_decay`.
- `lr_schedule: none | cosine | inverse_sqrt`.
  - Note: drift makes decaying schedules risky, so report this.
- `norm: none | layernorm`.
  - **No BatchNorm**: batch size is 1 online. Optional: `replay_buffer` mini-batches; only then is BatchNorm allowed.
- `dropout: float`.
- `activation: sigmoid | relu | gelu`.
- `importance_weighting: true | false | clipped`.
  - Key ablation: Adam's normalization interacts with the up-to-~1400× IW scaling (K/γ).
- Adam LR grid: {1e-4, 3e-4, 1e-3}, replacing SGD's {0.01, 0.1, 1}. Keep M = 15 for fair committee comparisons.

**Experiments**
1. Reproduction.
2. Original vs ++ for NB1/2/3, stationary and drift.
3. Leave-one-out ablation from the full ++ model.
4. IW ablation.
5. Best single ++ model vs committees (H3).
6. Drift recovery time: steps until the rolling 10k-step accuracy returns within 2 points of its pre-drift level.

**Stretch only, after all of the above**: MC-dropout Thompson exploration, NeuralLinear baseline.

## Repo layout
```
data/prepare_covertype.py     # download + encode -> data/processed/covertype_94.npz
bandits/                      # one file per algorithm; shared Bandit interface
  base.py  nb1.py  nb2.py  nb3.py  exp3.py  linucb.py  lints.py  banditron.py  nbpp.py
env/stream.py                 # looping stream, random offset, label-rotation drift
configs/*.yaml                # one config per experiment; no hard-coded hyperparameters
run.py                        # python run.py --config configs/x.yaml --seed 0
scripts/run_all.sh            # every experiment in the paper
analysis/make_figures.py      # results/ -> figures/ and tables/ (LaTeX)
results/                      # raw per-run logs (gitignore large files)
paper/                        # acmart LaTeX source
docs/assumptions.md
```

**Bandit interface**: `select(x) -> (arm, prob)` and `update(x, arm, reward, prob)`.

## Engineering rules
- **Speed matters.** Runs are millions of single-sample steps with up to 15×7 = 105 tiny networks.
  - Vectorize across models and arms: stacked weight tensors, one `einsum` per step.
  - Avoid per-network Python objects in the hot loop.
  - NumPy or PyTorch-on-CPU is fine; a GPU is unlikely to help at batch size 1.
  - Before launching sweeps, time 100k steps and report the projected cost of the full experiment grid.
- **Determinism.** Every run is fully defined by (config, seed).
  - Seed NumPy, torch and random.
  - Save the resolved config and git commit hash alongside the results.
- **Logging.** Write metrics every 1,000 steps to `results/<exp>/<seed>.parquet` (or .csv):
  - step, cumulative reward, both regrets, rolling accuracy, EXP3 model weights.
- **Tests** (`tests/`, pytest). Required:
  - Feature shape is 94.
  - The stream wraps around and rotates labels correctly.
  - P(k) sums to 1.
  - EXP3 probabilities stay valid.
  - The IW update is unbiased in expectation (Theorem 1), checked on a toy case.
  - A tiny-horizon smoke run of every algorithm.
- **Figures** come only from `analysis/make_figures.py` reading `results/`. Never paste numbers by hand into the paper.
- Keep `requirements.txt` pinned. Python 3.11.
- Small, focused commits with clear messages.

## How to work with me (Claude)
- Build in this order, verifying each step before the next:
  1. data
  2. stream and metrics
  3. NB1 (confirm it learns)
  4. EXP3, NB2, NB3
  5. linear baselines
  6. ++ variants
  7. experiment scripts
- When a result looks off (e.g., reproduction accuracy more than 5 points from the paper), stop and investigate before scaling up. Summarize what's different and why.
- Ask before starting any run expected to take more than 30 minutes.
- Don't change the reproduction spec or `docs/assumptions.md` defaults without flagging it.
- Keep the README current: setup, data prep, how to reproduce each figure and table.
