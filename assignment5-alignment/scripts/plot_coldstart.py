"""Plot the cold-start extension: SFT warm start, demonstration injection and auxiliary SFT versus standard GRPO.

Usage: uv run --no-project --with matplotlib --with numpy python scripts/plot_coldstart.py . Note/figures
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out = Path(sys.argv[1]), Path(sys.argv[2])
TEXT, GRID = "#333333", "#e6e6e6"
COLD = root / "outputs/coldstart"
STD, G30, C30, SFT, GUIDED, AUX = (
    "standard GRPO", "injection, first 30 steps", "auxiliary SFT, decay to step 30",
    "SFT, then GRPO", "injection, always", "auxiliary SFT, always")
# One color per method in every panel. The two "always" runs are also dashed.
COLORS = {STD: "#257de0", GUIDED: "#f47230", G30: "#00b894", SFT: "#f2a600", AUX: "#ee7fac", C30: "#6a4ce2"}


def run_path(method, seed):
    if method == STD:
        return root / ("outputs/grpo_modal_seed0" if seed == 0 else f"outputs/grpo_a800/std200-seed{seed}")
    prefix = {G30: "guided30", C30: "auxsft-linear30", SFT: "sftgrpo", GUIDED: "guided", AUX: "auxsft-const"}[method]
    return COLD / f"{prefix}-seed{seed}"


def load(method, seed):
    with open(run_path(method, seed) / "metrics.jsonl") as f:
        rows = [json.loads(line) for line in f]
    return [r for r in rows if "reward_mean" in r], [r for r in rows if r.get("val/reward") is not None]


def series(rows, key, scale=1.0):
    pts = np.array([(r["rollout_step"], r[key]) for r in rows if r.get(key) is not None], dtype=float)
    pts[:, 1] *= scale
    return pts


def smooth(y, w=5):
    pad = np.concatenate([np.full(w // 2, y[0]), y, np.full(w - 1 - w // 2, y[-1])])
    return np.convolve(pad, np.ones(w) / w, mode="valid")


def style(ax, title, xlabel="rollout step"):
    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#999999")
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT)


def draw(ax, method, x, y):
    ax.plot(x, y, color=COLORS[method], linewidth=2, label=method,
            linestyle="--" if method in (GUIDED, AUX) else "-")


def demo_weight(row):
    """Demonstrations used this step, weighted by lambda relative to 0.31 (injection has weight 1)."""
    if "sft/num_demos" in row:
        return row["sft/num_demos"] * row["sft/weight"] / 0.31
    return row.get("guide/num_injected", 0)


# Figure 1: validation accuracy of the four methods that have three seeds, one panel per seed.
fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True)
for seed, ax in enumerate(axes):
    for method in (STD, G30, C30, SFT):
        v = series(load(method, seed)[1], "val/reward", 100)
        draw(ax, method, v[:, 0], v[:, 1])
    ax.axhline(25, color="#999999", linewidth=1, linestyle=":")
    style(ax, f"Validation accuracy (%), seed {seed}")
    ax.set_ylim(0, 56)
fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8.5, frameon=False, ncol=4, loc="lower center")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(out / "grpo_coldstart_val.png", dpi=150)
plt.close(fig)

# Figure 2: seed 1, demonstrations kept for the whole run versus removed by step 30.
fig, axes = plt.subplots(1, 3, figsize=(13, 4.1))
for method in (STD, GUIDED, AUX, G30, C30):
    train, val = load(method, 1)
    v = series(val, "val/reward", 100)
    draw(axes[0], method, v[:, 0], v[:, 1])
    e = series(train, "token_entropy")
    draw(axes[1], method, e[:, 0], smooth(e[:, 1]))
    if method != STD:
        draw(axes[2], method, [r["rollout_step"] for r in train], [demo_weight(r) for r in train])
style(axes[0], "Validation accuracy (%), seed 1")
style(axes[1], "Token entropy (5-step mean), seed 1")
style(axes[2], "Weighted demonstrations per step, seed 1")
axes[0].set_ylim(0, 56)
axes[1].set_ylim(0, None)
axes[2].set_ylim(0, 34)
for ax in axes:
    ax.axvline(30, color="#999999", linewidth=1, linestyle=":")
fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8.5, frameon=False, ncol=5, loc="lower center")
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(out / "grpo_coldstart_dynamics.png", dpi=150)
plt.close(fig)
print("saved", out / "grpo_coldstart_val.png", out / "grpo_coldstart_dynamics.png")
