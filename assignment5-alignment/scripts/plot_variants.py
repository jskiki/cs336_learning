"""Plot the section 5 on-policy variants: final validation accuracy per method, and per-method
validation accuracy / response length curves (one line per seed).

Usage: uv run --no-project --with matplotlib --with numpy python scripts/plot_variants.py . Note/figures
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
    "GRPO (std, sequence)": [root / "outputs/grpo_modal_seed0/metrics.jsonl"]
    + [root / f"outputs/grpo_a800/std200-seed{s}/metrics.jsonl" for s in (1, 2, 3)],
    "GRPO_constant": [root / f"outputs/variants/grpo_constant-seed{s}/metrics.jsonl" for s in range(4)],
    "Dr_GRPO": [root / f"outputs/variants/dr_grpo-seed{s}/metrics.jsonl" for s in range(4)],
    "RFT": [root / f"outputs/variants/rft-seed{s}/metrics.jsonl" for s in range(4)],
    "MaxRL": [root / f"outputs/variants/maxrl-seed{s}/metrics.jsonl" for s in range(4)],
}
SEED_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # seed 0..3, fixed order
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


names = list(runs)

# Figure 1: final accuracy per method, dots coloured by seed.
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, name in enumerate(names):
    finals = [val_curve(p, "val/reward")[-1, 1] * 100 for p in runs[name]]
    for s, f in enumerate(finals):
        ax.scatter(i + (s - 1.5) * 0.08, f, color=SEED_COLORS[s], s=46, zorder=3, edgecolor="white", linewidth=1,
                   label=f"seed {s}" if i == 0 else None)
    ax.hlines(np.mean(finals), i - 0.28, i + 0.28, color="#222222", linewidth=2, zorder=2)
    ax.hlines(np.median(finals), i - 0.28, i + 0.28, color="#222222", linewidth=1, linestyle=(0, (2, 2)), zorder=2)
    ax.annotate(f"mean {np.mean(finals):.1f}\nmedian {np.median(finals):.1f}\nsd {np.std(finals, ddof=1):.1f}",
                (i + 0.3, np.mean(finals)), textcoords="offset points", xytext=(2, -14), fontsize=7.5, color=TEXT)
ax.set_xticks(range(len(names)), names, fontsize=8)
ax.set_xlim(-0.5, len(names) - 0.1)
ax.set_ylim(0, 56)
ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=4)
style(ax, "Final validation accuracy (step 200), %  -  solid bar = mean, dashed = median", "method")
fig.tight_layout()
fig.savefig(out / "grpo_variants_final.png", dpi=150)

# Figure 2: small multiples, accuracy (top) and length (bottom) per method.
fig, axes = plt.subplots(2, len(names), figsize=(18, 6.4), sharex=True, sharey="row")
for j, name in enumerate(names):
    for s, p in enumerate(runs[name]):
        acc = val_curve(p, "val/reward")
        length = val_curve(p, "val/mean_response_length")
        axes[0, j].plot(acc[:, 0], acc[:, 1] * 100, color=SEED_COLORS[s], linewidth=1.4, label=f"seed {s}")
        axes[1, j].plot(length[:, 0], length[:, 1], color=SEED_COLORS[s], linewidth=1.4)
    style(axes[0, j], f"{name}\nvalidation accuracy, %", "")
    style(axes[1, j], "validation mean response length, tokens", "rollout step")
axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(out / "grpo_variants_curves.png", dpi=150)

# Figure 3: seed 3 only - share of long (>40 token) validation responses, and validation accuracy, per method.
METHOD_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # fixed method order


def val_files(metrics_path):
    d = metrics_path.parent
    return sorted(((int(p.stem.split("_")[1]), p) for p in d.glob("val_*.jsonl")))


fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for name, color in zip(names, METHOD_COLORS):
    steps, long_share, acc = [], [], []
    for step, p in val_files(runs[name][3]):
        rows = [json.loads(line) for line in open(p)]
        steps.append(step)
        long_share.append(100 * np.mean([r["response_token_count"] > 40 for r in rows]))
        acc.append(100 * np.mean([r["reward"] for r in rows]))
    axes[0].plot(steps, long_share, color=color, linewidth=1.6, marker="o", markersize=3, label=name)
    axes[1].plot(steps, acc, color=color, linewidth=1.6, marker="o", markersize=3, label=name)
rerun = root / "outputs/variants/dr_grpo-seed3-rerun/metrics.jsonl"
if rerun.exists():  # identical config re-run of Dr_GRPO seed 3 (GPU non-determinism makes it diverge)
    steps, long_share, acc = [], [], []
    for step, p in val_files(rerun):
        rows = [json.loads(line) for line in open(p)]
        steps.append(step)
        long_share.append(100 * np.mean([r["response_token_count"] > 40 for r in rows]))
        acc.append(100 * np.mean([r["reward"] for r in rows]))
    for ax, ys in ((axes[0], long_share), (axes[1], acc)):
        ax.plot(steps, ys, color=METHOD_COLORS[2], linewidth=1.6, linestyle=(0, (4, 2)), marker="o", markersize=3,
                markerfacecolor="white", label="Dr_GRPO (re-run, same config)")
axes[0].legend(frameon=False, fontsize=8, loc="center right")
style(axes[0], "Seed 3: share of validation responses longer than 40 tokens, %", "rollout step")
style(axes[1], "Seed 3: validation accuracy, %", "rollout step")
fig.tight_layout()
fig.savefig(out / "grpo_variants_seed3.png", dpi=150)
