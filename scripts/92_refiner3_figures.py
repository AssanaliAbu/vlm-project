"""Refiner run 3 figure: training loss and held-out validation KL per arm and rung (CPU, matplotlib).
Reads ROOT/train/rung{R}_t{4R}/{train_log,val_log}.jsonl (scripts/89). Writes OUT (default
outputs/figures/refiner3_curves.png): top row training KL (per optimiser step, moving average over
--smooth steps; thin = seeds, bold = seed mean), bottom row validation KL (dots = validation points;
star = each seed's best-val point, the checkpoint that is evaluated).

Usage: python scripts/92_refiner3_figures.py --root outputs/results/refiner_run3 [--out outputs/figures/refiner3_curves.png]
"""
import argparse, json, os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", default="outputs/figures/refiner3_curves.png")
ap.add_argument("--smooth", type=int, default=25)
args = ap.parse_args()
COL = {"conv": "#2a78d6", "attn": "#eb6834"}   # palette of scripts/80
NAME = {"conv": "CNN", "attn": "Transformer"}
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a63", "#e6e5df", "#fcfcfb"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "font.family": "DejaVu Sans"})
SEEDS = (0, 1, 2)


def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


def smooth(y, k):
    y = np.asarray(y, float); out = np.empty_like(y)
    for i in range(len(y)):
        a, b = max(0, i - k // 2), min(len(y), i + k // 2 + 1); out[i] = y[a:b].mean()
    return out


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex="col")
for col, (R, T) in enumerate(((140, 560), (280, 1120))):
    d = os.path.join(args.root, "train", f"rung{R}_t{T}")
    ax_t, ax_v = axes[0, col], axes[1, col]
    if not os.path.exists(os.path.join(d, "train_log.jsonl")):
        ax_t.set_title(f"Budget {R}: no log", loc="left"); continue
    tl, vl = jl(os.path.join(d, "train_log.jsonl")), jl(os.path.join(d, "val_log.jsonl"))
    x = np.array([r["samples"] for r in tl]); xv = np.array([r["samples"] for r in vl])
    for arch in ("attn", "conv"):
        specs = [f"{arch}:{s}" for s in SEEDS if f"{arch}:{s}" in tl[0]["kl"]]
        if not specs: continue
        Y = np.array([[r["kl"][s] for r in tl] for s in specs])
        for y in Y: ax_t.plot(x, smooth(y, args.smooth), color=COL[arch], lw=0.7, alpha=0.35)
        ax_t.plot(x, smooth(Y.mean(0), args.smooth), color=COL[arch], lw=2, label=NAME[arch])
        V = np.array([[r["val_kl"][s] for r in vl] for s in specs])
        for y in V:
            ax_v.plot(xv, y, color=COL[arch], lw=0.7, alpha=0.4, marker="o", ms=2.5)
            b = int(np.argmin(y)); ax_v.plot([xv[b]], [y[b]], marker="*", ms=10, color=COL[arch], markeredgecolor=SURF)
        ax_v.plot(xv, V.mean(0), color=COL[arch], lw=2, label=NAME[arch])
    rp = os.path.join(d, "val_ref.json")
    if os.path.exists(rp):   # held-out validation KL of the 4k reference checkpoints (finals of run 1 / run 2), seed mean
        ref = json.load(open(rp))["val_kl"]
        for arch in ("attn", "conv"):
            v = [x for k, x in ref.items() if k.startswith(f"4k/{arch}:") and np.isfinite(x)]
            if v:
                ax_v.axhline(np.mean(v), color=COL[arch], lw=1.2, ls=":")
                ax_v.annotate(f"{NAME[arch]} 4k", (xv[-1], np.mean(v)), xytext=(-4, -12 if arch == "conv" else 4),
                              textcoords="offset points", ha="right", color=COL[arch], fontsize=9)
    if "val_kl_stock" in vl[0]:
        ax_v.axhline(vl[0]["val_kl_stock"], color=MUTED, lw=1, ls="--")
        ax_v.annotate("stock (step 0)", (xv[-1], vl[0]["val_kl_stock"]), xytext=(-4, 4), textcoords="offset points",
                      ha="right", color=MUTED, fontsize=9)
    ax_t.set_title(f"Budget {R} (teacher: stock at {T})", loc="left", fontsize=12)
    ax_v.set_xlabel(f"Training rows seen (one pass, {x[-1]:,} rows)")
    for ax in (ax_t, ax_v): clean(ax); ax.set_ylim(bottom=0)
    ax_t.legend(frameon=False, loc="upper right")
axes[0, 0].set_ylabel("Training KL to teacher")
axes[1, 0].set_ylabel(f"Held-out validation KL")
fig.suptitle("Refiner run 3 (28k mix): training and held-out validation KL, CNN vs Transformer (3 seeds; bold = seed mean)",
             x=0.01, ha="left", fontsize=13)
fig.text(0.01, 0.005, f"Training KL per optimiser step (8 rows), {args.smooth}-step moving average. Validation: held-out rows of the "
         "training mix (images not in training);\nstar = lowest validation KL per seed (the evaluated checkpoint); dotted = 4k reference checkpoints (seed mean).",
         color=MUTED, fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 0.95))
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
fig.savefig(args.out, dpi=200); plt.close(fig)
print("wrote", args.out)
