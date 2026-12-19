"""Plot section 6 (off-policy GRPO) and section 7 (pass@2 leave-one-out advantage) results.

Usage: uv run --no-project --with matplotlib --with numpy python scripts/plot_offpolicy.py . Note/figures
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
TEXT, GRID, INK = "#333333", "#e6e6e6", "#222222"


def load(path):
    rows = [json.loads(line) for line in open(path)]
    train = [r for r in rows if "reward_mean" in r]
    val = [r for r in rows if r.get("val/reward") is not None]
    return train, val


def series(rows, key):
    pts = [(r["rollout_step"], r[key]) for r in rows if r.get(key) is not None]
    return np.array(pts, dtype=float)


def smooth(y, w=5):
    if len(y) < w:
        return y
    pad = np.concatenate([np.full(w // 2, y[0]), y, np.full(w - 1 - w // 2, y[-1])])
    return np.convolve(pad, np.ones(w) / w, mode="valid")


def style(ax, title, xlabel=""):
    ax.set_title(title, fontsize=9.5, color=TEXT, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#999999")
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT)


# ---------------------------------------------------------------- section 6
on_policy = [root / "outputs/grpo_modal_seed0/metrics.jsonl"] + [
    root / f"outputs/grpo_a800/std200-seed{s}/metrics.jsonl" for s in (1, 2)]
methods = {"on-policy GRPO": on_policy}
for m in ("naive", "noclip", "clip", "gspo"):
    methods[f"offpolicy_{m}"] = [root / f"outputs/offpolicy/offpolicy_{m}-seed{s}/metrics.jsonl" for s in range(3)]
rerun = root / "outputs/offpolicy/offpolicy_naive_rerun-seed1/metrics.jsonl"
names = list(methods)

# Figure 1: final accuracy per method.
fig, ax = plt.subplots(figsize=(9, 4.2))
for i, name in enumerate(names):
    finals = [load(p)[1][-1]["val/reward"] * 100 for p in methods[name]]
    for s, f in enumerate(finals):
        ax.scatter(i + (s - 1) * 0.1, f, color=SEED_COLORS[s], s=46, zorder=3, edgecolor="white", linewidth=1,
                   label=f"seed {s}" if i == 0 else None)
    if name == "offpolicy_naive":
        f = load(rerun)[1][-1]["val/reward"] * 100
        ax.scatter(i + 0.22, f, facecolor="white", edgecolor=SEED_COLORS[1], s=46, linewidth=1.6, zorder=3,
                   label="seed 1 rerun")
    ax.hlines(np.mean(finals), i - 0.28, i + 0.28, color=INK, linewidth=2, zorder=2)
    ax.hlines(np.median(finals), i - 0.28, i + 0.28, color=INK, linewidth=1, linestyle=(0, (2, 2)), zorder=2)
    ax.annotate(f"mean {np.mean(finals):.1f}\nmedian {np.median(finals):.1f}", (i + 0.3, np.mean(finals)),
                textcoords="offset points", xytext=(2, -10), fontsize=7.5, color=TEXT)
ax.set_xticks(range(len(names)), names, fontsize=8)
ax.set_xlim(-0.5, len(names) - 0.1)
ax.set_ylim(-2, 58)
ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=4)
style(ax, "Final validation accuracy (step 200), %  -  solid bar = mean of seeds 0-2, dashed = median", "method")
fig.tight_layout()
fig.savefig(out / "grpo_offpolicy_final.png", dpi=150)

# Figure 2: small multiples - validation accuracy (top), training format reward (bottom).
fig, axes = plt.subplots(2, len(names), figsize=(18, 6.4), sharex=True, sharey="row")
for j, name in enumerate(names):
    for s, p in enumerate(methods[name]):
        train, val = load(p)
        acc, fmt = series(val, "val/reward"), series(train, "format_reward_mean")
        axes[0, j].plot(acc[:, 0], acc[:, 1] * 100, color=SEED_COLORS[s], linewidth=1.4, label=f"seed {s}")
        axes[1, j].plot(fmt[:, 0], smooth(fmt[:, 1]) * 100, color=SEED_COLORS[s], linewidth=1.4)
    if name == "offpolicy_naive":
        train, val = load(rerun)
        acc, fmt = series(val, "val/reward"), series(train, "format_reward_mean")
        axes[0, j].plot(acc[:, 0], acc[:, 1] * 100, color=SEED_COLORS[1], linewidth=1.4, linestyle=(0, (3, 2)),
                        label="seed 1 rerun")
        axes[1, j].plot(fmt[:, 0], smooth(fmt[:, 1]) * 100, color=SEED_COLORS[1], linewidth=1.4,
                        linestyle=(0, (3, 2)))
        axes[0, j].legend(frameon=False, fontsize=7.5, loc="center right")
    style(axes[0, j], f"{name}\nvalidation accuracy, %")
    style(axes[1, j], "training format reward, % (5-step mean)", "rollout step")
axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(out / "grpo_offpolicy_curves.png", dpi=150)

# Figure 3: clip fraction for the two clipping methods, and token entropy per method (separate axes).
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for ax, m, title in ((axes[0], "clip", "offpolicy_clip (eps = 0.2): clipped fraction of active tokens, %"),
                     (axes[1], "gspo", "offpolicy_gspo (eps = 3e-4): clipped fraction of active sequences, %")):
    for s in range(3):
        train, _ = load(root / f"outputs/offpolicy/offpolicy_{m}-seed{s}/metrics.jsonl")
        c = series(train, "clip_fraction_active")
        ax.plot(c[:, 0], smooth(c[:, 1]) * 100, color=SEED_COLORS[s], linewidth=1.4, label=f"seed {s}")
    style(ax, title, "rollout step")
    ax.set_ylim(bottom=0)
axes[0].legend(frameon=False, fontsize=8)
order = ["on-policy GRPO", "offpolicy_naive", "offpolicy_noclip", "offpolicy_clip", "offpolicy_gspo"]
ents = []
for name in order:
    vals = []
    for p in methods[name]:
        train, _ = load(p)
        if name == "offpolicy_naive" and "seed1" in str(p):
            continue  # collapsed run: entropy is that of a frozen model
        e = series(train, "token_entropy")
        vals.append(e[-50:, 1].mean())
    ents.append(vals)
for i, vals in enumerate(ents):
    for k, v in enumerate(vals):
        axes[2].scatter(i, v, color=INK, s=22, zorder=3, alpha=0.75)
    axes[2].hlines(np.mean(vals), i - 0.25, i + 0.25, color=INK, linewidth=2)
axes[2].set_xticks(range(len(order)), [n.replace("offpolicy_", "") for n in order], fontsize=8)
axes[2].set_ylim(bottom=0)
style(axes[2], "token entropy, last-50-step mean (naive seed 1 excluded)", "method")
fig.tight_layout()
fig.savefig(out / "grpo_offpolicy_clip.png", dpi=150)

# ---------------------------------------------------------------- section 7
s7 = {"Dr_GRPO": "s_drgrpo", "pass@2 leave-one-out": "s_pass_two"}
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
for label, prefix in s7.items():
    ls = "-" if label == "Dr_GRPO" else (0, (3, 2))
    for s in range(3):
        _, val = load(root / f"outputs/section7/{prefix}-seed{s}/metrics.jsonl")
        acc, length = series(val, "val/pass@1"), series(val, "val/mean_response_length")
        axes[0].plot(acc[:, 0], acc[:, 1] * 100, color=SEED_COLORS[s], linestyle=ls, linewidth=1.4,
                     label=f"{label}, seed {s}")
        axes[1].plot(length[:, 0], length[:, 1], color=SEED_COLORS[s], linestyle=ls, linewidth=1.4)
style(axes[0], "validation pass@1, %  (solid = Dr_GRPO, dashed = pass@2 leave-one-out)", "rollout step")
style(axes[1], "validation mean response length, tokens", "rollout step")
axes[0].legend(frameon=False, fontsize=7, loc="lower right", ncol=2)
ks = [1, 2, 4]
for j, (label, prefix) in enumerate(s7.items()):
    finals = np.array([[load(root / f"outputs/section7/{prefix}-seed{s}/metrics.jsonl")[1][-1][f"val/pass@{k}"] * 100
                        for k in ks] for s in range(3)])
    x = np.arange(len(ks)) + (j - 0.5) * 0.25
    for s in range(3):
        axes[2].scatter(x, finals[s], color=SEED_COLORS[s], s=34, zorder=3, edgecolor="white", linewidth=1,
                        label=f"seed {s}" if j == 0 else None)
    for xi, m in zip(x, finals.mean(0)):
        axes[2].hlines(m, xi - 0.1, xi + 0.1, color=INK, linewidth=2, zorder=2)
        axes[2].annotate(f"{m:.1f}", (xi, m), textcoords="offset points", xytext=(0, 6), ha="center",
                         fontsize=7.5, color=TEXT)
axes[2].set_xticks(np.arange(len(ks)), [f"pass@{k}" for k in ks], fontsize=8)
axes[2].legend(frameon=False, fontsize=8, loc="lower right")
style(axes[2], "final pass@k, %  (left = Dr_GRPO, right = pass@2 LOO)")
fig.tight_layout()
fig.savefig(out / "grpo_pass2.png", dpi=150)
print("ok")
