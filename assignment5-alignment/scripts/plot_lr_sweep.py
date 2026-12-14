"""Plot the learning-rate sweep: final validation accuracy vs lr, and validation curves per lr.

Usage: uv run --no-project --with matplotlib --with numpy python scripts/plot_lr_sweep.py . Note/figures
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out = Path(sys.argv[1]), Path(sys.argv[2])
runs = {
    3e-6: [root / f"outputs/lr_sweep/lr3e-6-seed{s}/metrics.jsonl" for s in (0, 1)],
    1e-5: [root / "outputs/grpo_modal_seed0/metrics.jsonl"]
    + [root / f"outputs/grpo_a800/std200-seed{s}/metrics.jsonl" for s in (1, 2, 3)],
    3e-5: [root / f"outputs/lr_sweep/lr3e-5-seed{s}/metrics.jsonl" for s in (0, 1)],
}
COLORS = {3e-6: "#257de0", 1e-5: "#f47230", 3e-5: "#00b894"}
TEXT, GRID = "#333333", "#e6e6e6"


def val_curve(path):
    rows = [json.loads(line) for line in open(path)]
    pts = [(r["rollout_step"], r["val/reward"] * 100) for r in rows if r.get("val/reward") is not None]
    return np.array(pts)


def style(ax, title, xlabel):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#999999")
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT)


fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4))
lrs = sorted(runs)
for lr in lrs:
    finals = [val_curve(p)[-1, 1] for p in runs[lr]]
    ax0.scatter([lr] * len(finals), finals, color=COLORS[lr], s=40, zorder=3, edgecolor="white", linewidth=1)
    ax0.annotate(f"mean {np.mean(finals):.1f}%  (n={len(finals)})", (lr, max(finals)), textcoords="offset points",
                 xytext=(8, 6), fontsize=8, color=TEXT)
means = [np.mean([val_curve(p)[-1, 1] for p in runs[lr]]) for lr in lrs]
ax0.plot(lrs, means, color="#222222", linewidth=2, zorder=2, label="mean over seeds")
ax0.set_xscale("log")
ax0.minorticks_off()
ax0.set_xticks(lrs, ["3e-6", "1e-5", "3e-5"])
ax0.set_ylim(-2, 60)
ax0.legend(frameon=False, fontsize=8, loc="upper left")
style(ax0, "Final validation accuracy (step 200), % — dots are seeds", "learning rate")

for lr in lrs:
    for i, p in enumerate(runs[lr]):
        c = val_curve(p)
        ax1.plot(c[:, 0], c[:, 1], color=COLORS[lr], linewidth=1.2, alpha=0.85, label=f"lr {lr:.0e}" if i == 0 else None)
ax1.legend(frameon=False, fontsize=8, loc="upper left")
style(ax1, "Validation accuracy during training, % (one line per seed)", "rollout step")
fig.tight_layout()
fig.savefig(out / "grpo_lr_sweep.png", dpi=150)
for lr in lrs:
    print(lr, [round(val_curve(p)[-1, 1], 2) for p in runs[lr]])
