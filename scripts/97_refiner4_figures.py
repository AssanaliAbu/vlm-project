"""Refiner run 4 figure, one rung: per arm (rows CNN / Transformer, columns seeds 0-2) training KL (thin, moving average) and
held-out validation KL (bold, dots) against optimiser steps, both phases stitched into one curve: 28k (phase one = run 3's
cosine pass, then run 4's continuation) and the 4k control (its own cosine pass, then continuation) on the same axes. Marked:
the phase boundary of each side (vertical dashed), the 28k continuation pass boundaries (dotted), learning-rate halvings
(triangles), the stop point (cross; a square = still running at the cap), the stock level (horizontal, step-0 validation of
the stock row).

Reads ROOT/train/{28k,4k}/rung{R}_t{4R}/{train_log,val_log}.jsonl, summary.json, plan.json and phase1/{train_log,val_log}.jsonl.
Usage: python scripts/97_refiner4_figures.py --root outputs/results/refiner_run4/rung140 --rung 140 [--out FILE.png]
(the laptop's matplotlib needs PYTHONNOUSERSITE=1)
"""
import argparse, json, math, os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--rung", type=int, required=True)
ap.add_argument("--out", default=None)
ap.add_argument("--smooth", type=int, default=50)
args = ap.parse_args()
R, T = args.rung, 4 * args.rung
RT = f"rung{R}_t{T}"
COL = {"28k": "#2a78d6", "4k": "#eb6834"}
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a63", "#e6e5df", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "figure.facecolor": SURF, "axes.facecolor": SURF, "font.family": "DejaVu Sans"})
NAME = {"conv": "CNN", "attn": "Transformer"}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def smooth(y, k):
    y = np.asarray(y, float); out = np.empty_like(y)
    for i in range(len(y)):
        a, b = max(0, i - k // 2), min(len(y), i + k // 2 + 1); seg = y[a:b]; seg = seg[np.isfinite(seg)]
        out[i] = seg.mean() if len(seg) else np.nan
    return out


def side(sub):
    d = os.path.join(args.root, "train", sub, RT)
    if not os.path.exists(os.path.join(d, "summary.json")): return None
    sm = json.load(open(os.path.join(d, "summary.json")))
    tl = jl(os.path.join(d, "phase1", "train_log.jsonl")) + jl(os.path.join(d, "train_log.jsonl"))
    v1 = jl(os.path.join(d, "phase1", "val_log.jsonl"))
    v2 = [r for r in jl(os.path.join(d, "val_log.jsonl")) if r.get("kind") == "point"]
    return {"sm": sm, "tl": tl, "vl": v1 + v2, "stock": (v1[0].get("val_kl_stock") if v1 else None), "S0": sm["init_step"]}


S = {k: side(k) for k in ("28k", "4k")}
fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharex=True)
for r_, arch in enumerate(("conv", "attn")):
    for c_, seed in enumerate((0, 1, 2)):
        ax, spec = axes[r_, c_], f"{arch}:{seed}"
        ymax = 0.0
        for sub, sd in S.items():
            if sd is None: continue
            col = COL[sub]
            tx = [r["step"] for r in sd["tl"] if spec in r["kl"]]
            ty = [r["kl"][spec] for r in sd["tl"] if spec in r["kl"]]
            if tx: ax.plot(tx, smooth(ty, args.smooth), color=col, lw=0.6, alpha=0.45)
            vx = [r["step"] for r in sd["vl"] if spec in r["val_kl"]]
            vy = [r["val_kl"][spec] for r in sd["vl"] if spec in r["val_kl"]]
            ax.plot(vx, vy, color=col, lw=1.8, marker="o", ms=2.5, label=f"{sub} validation")
            fin = [y for y in vy if math.isfinite(y)]
            if fin: ymax = max(ymax, max(fin))
            pa = sd["sm"]["per_arm"].get(spec, {})
            at = dict(zip(vx, vy))
            for hstep in pa.get("halve_steps", []):
                ax.plot([hstep], [at.get(hstep, np.nan)], marker="v", ms=7, color=col, markeredgecolor=INK, mew=0.5)
            if pa.get("stop_step") is not None:
                ss = pa["stop_step"]
                yv = at.get(ss, vy[-1] if vy else np.nan)
                ax.plot([ss], [yv], marker="X" if pa["stop_reason"] == "converged" else "s", ms=9, color=col, markeredgecolor=INK, mew=0.6)
            ax.axvline(sd["S0"], color=col, lw=1.0, ls="--", alpha=0.8)
            if sub == "28k":
                sp = sd["sm"]["steps_per_pass"]
                for k in range(1, 1 + (sd["sm"]["final_step"] - sd["S0"]) // sp):
                    ax.axvline(sd["S0"] + k * sp, color=MUTED, lw=0.6, ls=":")
        stock = next((sd["stock"] for sd in S.values() if sd and sd["stock"] is not None), None)
        if stock is not None:
            ax.axhline(stock, color=MUTED, lw=1, ls="--"); ymax = max(ymax, stock)
        ax.set_ylim(0, 1.15 * ymax if ymax > 0 else 1)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(f"{NAME[arch]}, seed {seed}", loc="left", fontsize=11)
        if c_ == 0: ax.set_ylabel("KL to teacher")
        if r_ == 1: ax.set_xlabel("optimiser step")
handles = [plt.Line2D([], [], color=COL["28k"], lw=1.8, marker="o", ms=3, label="28k validation (run 3 pass, then run 4)"),
           plt.Line2D([], [], color=COL["4k"], lw=1.8, marker="o", ms=3, label="4k validation (cosine pass, then continuation)"),
           plt.Line2D([], [], color=MUTED, lw=0.6, label="training KL (moving average)"),
           plt.Line2D([], [], color=MUTED, lw=1, ls="--", label="stock (step 0) / phase boundary"),
           plt.Line2D([], [], color=MUTED, marker="v", ls="", label="lr halved"),
           plt.Line2D([], [], color=MUTED, marker="X", ls="", ms=8, label="stopped (converged)"),
           plt.Line2D([], [], color=MUTED, marker="s", ls="", label="cap / diverged")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle(f"Refiner run 4, budget {R} (teacher {T}): one cosine pass, then continued with halving on plateau", x=0.01, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0.07, 1, 0.95))
out = args.out or os.path.join(args.root, f"refiner4_curves_rung{R}.png")
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
fig.savefig(out, dpi=150); plt.close(fig)
print("wrote", out)
