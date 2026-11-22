"""Compare the PyTorch cross-check runs (exp7) with their NumPy counterparts, seed by seed.

    python scripts/compare_torch.py

Exploration only: not used by analysis/make_figures.py or the paper.
"""

import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
PAIRS = {  # torch run -> numpy run
    "nb1_torch": "exp2_original_vs_pp/nb1",
    "nb2_torch": "exp1_reproduction/nb2",
    "nb3_torch": "exp1_reproduction/nb3",
    "nb1pp_nosched_torch": "exp3_leave_one_out/minus_schedule",
    "nb2pp_nosched_torch": "exp2b_pp_no_schedule/nb2pp_nosched",
    "nb3pp_nosched_torch": "exp2b_pp_no_schedule/nb3pp_nosched",
}


def load(d, seed):
    j = json.loads((d / f"{seed}.json").read_text())
    return j["offset"], j["summary"]


def main():
    print(f"{'run':28s} {'acc numpy':>14s} {'acc torch':>14s} {'d acc':>7s} {'numpy sd(10)':>12s} "
          f"{'reg numpy':>10s} {'reg torch':>10s} {'us/step np/t':>14s}")
    for t, n in PAIRS.items():
        for suf in ("", "_drift"):
            td, nd = R / "exp7_torch_crosscheck" / (t + suf), R / (n + suf)
            seeds = sorted(int(p.stem) for p in td.glob("*.json"))
            a_n, a_t, r_n, r_t, s_n, s_t = [], [], [], [], [], []
            for s in seeds:
                (on, sn), (ot, st) = load(nd, s), load(td, s)
                assert on == ot, f"offset mismatch {t}{suf} seed {s}"
                a_n.append(100 * sn["final_accuracy"]); a_t.append(100 * st["final_accuracy"])
                r_n.append(sn["regret_oracle93"] / 1e3); r_t.append(st["regret_oracle93"] / 1e3)
                s_n.append(sn["us_per_step"]); s_t.append(st["us_per_step"])
            sd10 = np.std([100 * load(nd, int(p.stem))[1]["final_accuracy"] for p in nd.glob("*.json")], ddof=1)
            d = np.array(a_t) - np.array(a_n)
            print(f"{t + suf:28s} {np.mean(a_n):6.2f}±{np.std(a_n, ddof=1):4.2f}  {np.mean(a_t):6.2f}±{np.std(a_t, ddof=1):4.2f} "
                  f"{d.mean():+7.2f} {sd10:12.2f} {np.mean(r_n):10.1f} {np.mean(r_t):10.1f} "
                  f"{np.mean(s_n):6.0f}/{np.mean(s_t):<6.0f}")
            print(f"{'':28s} per-seed d acc: " + " ".join(f"{x:+.2f}" for x in d))


if __name__ == "__main__":
    main()
