"""Slide figure for the refiner training (budget 140): held-out validation KL against optimiser steps, both phases stitched
(run 3's cosine pass, then run 4's continuation with halving on plateau). Two panels (CNN, Transformer), one line per seed,
stock level dashed, end of the first pass marked, stop point of each seed marked. Large type for a 1500 x 600 px slide box.

Reads ROOT/train/28k/rung140_t560/{val_log.jsonl,summary.json,phase1/val_log.jsonl} (same files as scripts/97).
Usage: PYTHONNOUSERSITE=1 python scripts/98_refiner_slide_figure.py --root outputs/results/refiner_run4/rung140 --out FILE.png
"""
import argparse, json, math, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
INK, MUTED, GRID, SURF = "#14213D", "#5B6478", "#DDDBD2", "#FCFCFB"
COL = {"conv": "#2A78D6", "attn": "#EB6834"}
NAME = {"conv": "CNN refiner", "attn": "Transformer refiner"}
plt.rcParams.update({"font.size": 19, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "figure.facecolor": SURF, "axes.facecolor": SURF, "font.family": "DejaVu Sans"})


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


d = os.path.join(args.root, "train", "28k", "rung140_t560")
sm = json.load(open(os.path.join(d, "summary.json")))
v1 = jl(os.path.join(d, "phase1", "val_log.jsonl"))
v2 = [r for r in jl(os.path.join(d, "val_log.jsonl")) if r.get("kind") == "point"]
vl, stock, S0 = v1 + v2, v1[0].get("val_kl_stock"), sm["init_step"]

fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True, sharey=True)
for ax, arch in zip(axes, ("conv", "attn")):
    for seed in (0, 1, 2):
        spec = f"{arch}:{seed}"
        pts = [(r["step"], r["val_kl"][spec]) for r in vl if spec in r["val_kl"] and math.isfinite(r["val_kl"][spec])]
        vx, vy = [p[0] for p in pts], [p[1] for p in pts]
        ax.plot(vx, vy, color=COL[arch], lw=2.4, alpha=0.9)
        ax.plot([vx[-1]], [vy[-1]], marker="X", ms=13, color=COL[arch], markeredgecolor=SURF, mew=1.5, zorder=5)
    ax.axhline(stock, color=MUTED, lw=1.6, ls="--")
    ax.axvline(S0, color=MUTED, lw=1.6, ls=":")
    ax.set_title(NAME[arch], loc="left", fontsize=22, color=INK, pad=12)
    ax.set_xlabel("optimiser step (8 samples each)")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylim(0.4, 1.1)
axes[0].set_ylabel("validation loss (KL to teacher)")
axes[0].text(10300, stock + 0.012, "no refiner", ha="right", va="bottom", color=MUTED, fontsize=17)
axes[0].text(S0 + 150, 1.06, "end of first pass", ha="left", va="top", color=MUTED, fontsize=17)
axes[0].text(6800, 0.47, "stopped by the rule", ha="left", va="center", color=COL["conv"], fontsize=17)
fig.tight_layout(w_pad=2.5)
fig.savefig(args.out, dpi=200)
print("wrote", args.out)
