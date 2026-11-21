"""Aggregate closed-loop metrics (mpc vs random vs noop, per hand) into a table + bar chart."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/compare")
    args = ap.parse_args()
    d = Path(args.dir)

    rows = defaultdict(list)  # (hand, policy) -> list of (init, final)
    for f in sorted(d.glob("metrics_*.json")):
        m = json.loads(f.read_text())
        rows[(m["hand_name"], m["policy"])].append((m["init_cd_plus_emd"], m["final_cd_plus_emd"]))

    if not rows:
        raise SystemExit(f"No metrics_*.json found in {d}")

    hands = sorted({h for h, _ in rows})
    policies = [p for p in ("noop", "random", "mpc") if any(k[1] == p for k in rows)]
    print(f"{'hand':14s} {'policy':8s} {'n':>3s} {'init':>8s} {'final':>8s} {'improve':>9s}")
    stats = {}
    for h in hands:
        for p in policies:
            if (h, p) not in rows:
                continue
            arr = np.array(rows[(h, p)])
            init, fin = arr[:, 0].mean(), arr[:, 1].mean()
            stats[(h, p)] = (init, fin, arr[:, 1].std())
            print(f"{h:14s} {p:8s} {len(arr):3d} {init:8.4f} {fin:8.4f} {100 * (init - fin) / init:8.1f}%")

    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.8 / len(policies)
    for j, p in enumerate(policies):
        vals = [stats.get((h, p), (np.nan,) * 3)[1] for h in hands]
        errs = [stats.get((h, p), (np.nan,) * 3)[2] for h in hands]
        ax.bar(np.arange(len(hands)) + j * w, vals, w, yerr=errs, label=p, capsize=3)
    ax.set_xticks(np.arange(len(hands)) + w * (len(policies) - 1) / 2)
    ax.set_xticklabels(hands)
    ax.set_ylabel("final CD + EMD to goal (m)  (lower = better)")
    ax.set_title("Closed-loop box pushing: world-model MPC vs baselines")
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "summary.png", dpi=150)
    print(f"Saved {d / 'summary.png'}")


if __name__ == "__main__":
    main()
