"""Plot the cold-start extension: SFT warm start and guided GRPO versus standard GRPO.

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
SEED_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # seed 0..3, same as earlier figures
TEXT, GRID = "#333333", "#e6e6e6"
STD = [root / "outputs/grpo_modal_seed0/metrics.jsonl"] + [
    root / f"outputs/grpo_a800/std200-seed{s}/metrics.jsonl" for s in (1, 2)]
SFT = [root / f"outputs/coldstart/sftgrpo-seed{s}/metrics.jsonl" for s in range(3)]
SEED1 = {  # method -> (path, color)
    "standard GRPO": (STD[1], SEED_COLORS[0]),
    "guided (always)": (root / "outputs/coldstart/guided-seed1/metrics.jsonl", SEED_COLORS[1]),
    "guided (first 30 steps)": (root / "outputs/coldstart/guided30-seed1/metrics.jsonl", SEED_COLORS[2]),
    "SFT + GRPO": (SFT[1], SEED_COLORS[3]),
}


def load(path):
    rows = [json.loads(line) for line in open(path)]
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


# Figure 1: validation accuracy. Left: standard vs SFT+GRPO per seed. Right: the four methods on seed 1.
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
ax = axes[0]
for s, (std, sft) in enumerate(zip(STD, SFT)):
    v = series(load(std)[1], "val/reward", 100)
    ax.plot(v[:, 0], v[:, 1], color=SEED_COLORS[s], linewidth=2, label=f"standard, seed {s}")
    v = series(load(sft)[1], "val/reward", 100)
    ax.plot(v[:, 0], v[:, 1], color=SEED_COLORS[s], linewidth=2, linestyle="--", label=f"SFT + GRPO, seed {s}")
style(ax, "Validation accuracy (%): standard (solid) vs SFT + GRPO (dashed)")
ax.set_ylim(0, 56)
ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower right")
ax = axes[1]
for name, (path, color) in SEED1.items():
    v = series(load(path)[1], "val/reward", 100)
    ax.plot(v[:, 0], v[:, 1], color=color, linewidth=2, label=name)
ax.axvline(30, color="#999999", linewidth=1, linestyle=":")
ax.text(32, 3, "guidance stops\n(first-30 run)", fontsize=7, color=TEXT)
style(ax, "Validation accuracy (%), seed 1")
ax.set_ylim(0, 56)
ax.legend(fontsize=7.5, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(out / "grpo_coldstart_val.png", dpi=150)
plt.close(fig)

# Figure 2: seed 1 training dynamics. Entropy, groups with no gradient (before injection), injected groups.
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for name, (path, color) in SEED1.items():
    train = load(path)[0]
    e = series(train, "token_entropy")
    axes[0].plot(e[:, 0], smooth(e[:, 1]), color=color, linewidth=2, label=name)
    z = series(train, "zero_std_group_fraction", 100)
    axes[1].plot(z[:, 0], smooth(z[:, 1]), color=color, linewidth=2, label=name)
    if "guided" in name:
        g = series(train, "guide/num_injected")
        axes[2].plot(g[:, 0], smooth(g[:, 1]), color=color, linewidth=2, label=name)
style(axes[0], "Token entropy (5-step mean)")
style(axes[1], "Groups with all-equal rewards (%), before injection")
style(axes[2], "Injected reference answers per step (of 32 groups)")
axes[0].legend(fontsize=7.5, frameon=False, loc="upper right")
axes[2].legend(fontsize=7.5, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(out / "grpo_coldstart_dynamics.png", dpi=150)
plt.close(fig)
print("saved", out / "grpo_coldstart_val.png", out / "grpo_coldstart_dynamics.png")
