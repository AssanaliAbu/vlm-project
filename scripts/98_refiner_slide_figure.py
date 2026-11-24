"""Slide figure for the refiner training (budget 140): training KL (mean of the seeds, running mean over 400 steps, pale line) and held-out
validation KL (thick lines) against optimiser steps, both phases stitched (run 3's cosine pass, then run 4's continuation with
halving on plateau). Two panels (CNN, Transformer), one line per seed, stock level dashed, end of the first pass marked, stop
point of each seed marked. Large type for a 1500 x 600 px slide box.

Reads ROOT/train/28k/rung140_t560/{val_log.jsonl,train_log.jsonl,summary.json,phase1/val_log.jsonl,phase1/train_log.jsonl} (same files as scripts/97).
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
tl = jl(os.path.join(d, "phase1", "train_log.jsonl")) + jl(os.path.join(d, "train_log.jsonl"))
WIN = 400  # steps in the running mean of the training loss (one batch of 8 is too noisy to read)


def running_mean(xs, ys, win):
    out_x, out_y, acc = [], [], 0.0
    for i, y in enumerate(ys):
        acc += y
        if i >= win: acc -= ys[i - win]
        if i >= win - 1: out_x.append(xs[i]); out_y.append(acc / win)
    return out_x, out_y


fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True, sharey=True)
for ax, arch in zip(axes, ("conv", "attn")):
    stops = {}
    for seed in (0, 1, 2):
        spec = f"{arch}:{seed}"
        pts = [(r["step"], r["val_kl"][spec]) for r in vl if spec in r["val_kl"] and math.isfinite(r["val_kl"][spec])]
        vx, vy = [p[0] for p in pts], [p[1] for p in pts]
        stops[spec] = vx[-1]
        ax.plot(vx, vy, color=COL[arch], lw=2.4, alpha=0.9)
        ax.plot([vx[-1]], [vy[-1]], marker="X", ms=13, color=COL[arch], markeredgecolor=SURF, mew=1.5, zorder=5)
    tr = []  # training loss: mean over the seeds still running (the seeds see the same batches, so their curves coincide)
    for r in tl:
        ys = [r["kl"][k] for k, stop in stops.items() if r["step"] <= stop and r["kl"].get(k) is not None and math.isfinite(r["kl"][k])]
        if ys: tr.append((r["step"], sum(ys) / len(ys)))
    tx, ty = running_mean([p[0] for p in tr], [p[1] for p in tr], WIN)
    ax.plot(tx, ty, color=COL[arch], lw=2.4, alpha=0.38, zorder=1)
    ax.text(tx[-1] + 150, ty[-1], "training", ha="left", va="center", color=COL[arch], alpha=0.75, fontsize=17)
    ax.axhline(stock, color=MUTED, lw=1.6, ls="--")
    ax.axvline(S0, color=MUTED, lw=1.6, ls=":")
    ax.set_title(NAME[arch], loc="left", fontsize=22, color=INK, pad=12)
    ax.set_xlabel("optimiser step (8 samples each)")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylim(0.25, 1.1)
axes[0].set_ylabel("loss (KL to teacher)")
axes[0].text(10300, stock + 0.012, "no refiner", ha="right", va="bottom", color=MUTED, fontsize=17)
axes[0].text(S0 + 150, 1.06, "end of first pass", ha="left", va="top", color=MUTED, fontsize=17)
axes[0].text(6800, 0.53, "validation,\nstopped by the rule", ha="left", va="bottom", color=COL["conv"], fontsize=17)
axes[1].text(7000, 0.6, "validation", ha="left", va="bottom", color=COL["attn"], fontsize=17)
fig.tight_layout(w_pad=2.5)
fig.savefig(args.out, dpi=200)
print("wrote", args.out)
