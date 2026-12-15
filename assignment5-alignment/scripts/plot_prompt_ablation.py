"""Plot the prompt ablation: final validation accuracy per prompt, and validation accuracy / length curves.

Usage: uv run --no-project --with matplotlib --with numpy python scripts/plot_prompt_ablation.py . Note/figures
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
    "r1_zero": [root / "outputs/grpo_modal_seed0/metrics.jsonl"]
    + [root / f"outputs/grpo_a800/std200-seed{s}/metrics.jsonl" for s in (1, 2, 3)],
    "question_only": [root / f"outputs/prompt_ablation/question_only-seed{s}/metrics.jsonl" for s in (0, 1)],
    "r1_zero_three_shot": [root / f"outputs/prompt_ablation/r1_zero_three_shot-seed{s}/metrics.jsonl" for s in (0, 1)],
}
COLORS = {"r1_zero": "#f47230", "question_only": "#257de0", "r1_zero_three_shot": "#00b894"}
TEXT, GRID = "#333333", "#e6e6e6"


def val_curve(path, key):
    rows = [json.loads(line) for line in open(path)]
    return np.array([(r["rollout_step"], r[key]) for r in rows if r.get("val/reward") is not None])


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


fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [0.8, 1, 1]})
names = list(runs)
for i, name in enumerate(names):
    finals = [val_curve(p, "val/reward")[-1, 1] * 100 for p in runs[name]]
    axes[0].scatter([i] * len(finals), finals, color=COLORS[name], s=40, zorder=3, edgecolor="white", linewidth=1)
    axes[0].hlines(np.mean(finals), i - 0.25, i + 0.25, color="#222222", linewidth=2, zorder=2)
    axes[0].annotate(f"mean {np.mean(finals):.1f}%\n(n={len(finals)})", (i, np.mean(finals)), textcoords="offset points",
                     xytext=(14, -10), fontsize=8, color=TEXT)
axes[0].set_xticks(range(len(names)), names, fontsize=8)
axes[0].set_xlim(-0.5, len(names) - 0.2)
axes[0].set_ylim(25, 56)
style(axes[0], "Final validation accuracy (step 200), %\ndots are seeds, bar is the mean", "prompt")

for name in names:
    for j, p in enumerate(runs[name]):
        acc = val_curve(p, "val/reward")
        length = val_curve(p, "val/mean_response_length")
        label = name if j == 0 else None
        axes[1].plot(acc[:, 0], acc[:, 1] * 100, color=COLORS[name], linewidth=1.2, alpha=0.85, label=label)
        axes[2].plot(length[:, 0], length[:, 1], color=COLORS[name], linewidth=1.2, alpha=0.85, label=label)
axes[1].legend(frameon=False, fontsize=8, loc="lower right")
style(axes[1], "Validation accuracy, % (one line per seed)", "rollout step")
style(axes[2], "Validation mean response length, tokens", "rollout step")
fig.tight_layout()
fig.savefig(out / "grpo_prompt_ablation.png", dpi=150)
