"""Presentation figures for the refiner (F19): training loss and validation gain, CNN vs Transformer.
Reads outputs/results/refiner_run/ only (no GPU). Writes outputs/figures/refiner_{loss,val}.png."""
import json, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "outputs/results/refiner_run"
COL = {"conv": "#2a78d6", "attn": "#eb6834"}
NAME = {"conv": "CNN", "attn": "Transformer"}
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a63", "#e6e5df", "#fcfcfb"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "font.family": "DejaVu Sans"})

def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)

def smooth(y, k=9):
    y = np.asarray(y, float); out = np.empty_like(y)
    for i in range(len(y)):
        a, b = max(0, i - k // 2), min(len(y), i + k // 2 + 1); out[i] = y[a:b].mean()
    return out

# ---- figure 1: training loss
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
for ax, rung, teacher in zip(axes, (140, 280), (560, 1120)):
    L = [json.loads(l) for l in open(f"{R}/refiner/rung{rung}/train_log.jsonl")]
    x = np.array([r["samples"] for r in L])
    for arch in ("attn", "conv"):
        Y = np.array([[r["kl"][f"{arch}:{s}"] for r in L] for s in range(3)])
        for s in range(3): ax.plot(x, smooth(Y[s]), color=COL[arch], lw=0.8, alpha=0.35)
        m = smooth(Y.mean(0)); ax.plot(x, m, color=COL[arch], lw=2)
        ax.annotate(NAME[arch], (x[-1], m[-1]), xytext=(7, 6 if arch == "attn" else -6), textcoords="offset points",
                    va="bottom" if arch == "attn" else "top",
                    color=INK, fontsize=11)
        ax.plot([x[-1]], [m[-1]], "o", ms=5, color=COL[arch])
    ax.set_title(f"Budget {rung} (teacher: stock at {teacher})", loc="left", fontsize=12)
    ax.set_xlabel("Training samples seen (one pass, 3,998 samples)"); clean(ax); ax.set_xlim(0, 4700)
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("Training loss: KL to teacher")
fig.suptitle("Refiner training loss, CNN vs Transformer (3 seeds each; bold = seed mean)", x=0.01, ha="left", fontsize=13)
fig.text(0.01, 0.005, "Loss is the mean over each 40-sample logging window, then a 9-point moving average. "
         "Single epoch; no validation was run during training.", color=MUTED, fontsize=9)
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); fig.savefig("outputs/figures/refiner_loss.png", dpi=200); plt.close(fig)

# ---- figure 2: validation gain over stock (final checkpoints)
txt = open(f"{R}/summary.md").read()
cells = {}  # (rung, set) -> {arch: [(gain, lo, hi)]}
rung = dset = None
for line in txt.splitlines():
    m = re.match(r"## Refiners at the (\d+) rung", line)
    if m: rung = int(m.group(1)); continue
    m = re.match(r"### (\w+) \(n=(\d+)\); stock-\d+ ([\d.]+)", line)
    if m and rung: dset = m.group(1); cells[(rung, dset)] = {"stock": float(m.group(3)), "conv": [], "attn": []}; continue
    m = re.match(r"\| (conv|attn):(\d) \| ([\d.]+) \| ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", line)
    if m and rung and dset: cells[(rung, dset)][m.group(1)].append(tuple(float(m.group(i)) for i in (4, 5, 6)))
assert len(cells) == 4 and all(len(c["conv"]) == 3 and len(c["attn"]) == 3 for c in cells.values()), cells

fig, ax = plt.subplots(figsize=(11, 4.6))
order = [(140, "InfographicVQA"), (140, "DocVQA"), (280, "InfographicVQA"), (280, "DocVQA")]
ticks, labels = [], []
for i, key in enumerate(order):
    c = cells[key]
    for arch, off in (("conv", -0.2), ("attn", 0.2)):
        for s, (g, lo, hi) in enumerate(c[arch]):
            xx = i + off + (s - 1) * 0.09
            ax.plot([xx, xx], [lo, hi], color=COL[arch], lw=1.6, alpha=0.55, solid_capstyle="round")
            ax.plot([xx], [g], "o", ms=7, color=COL[arch], markeredgecolor=SURF, markeredgewidth=1.5)
        mean = np.mean([g for g, _, _ in c[arch]])
        ax.annotate(f"{mean:+.3f}", (i + off, max(h for _, _, h in c[arch])), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=10, color=INK)
    ticks.append(i); labels.append(f"{key[1]}\nbudget {key[0]} (stock {c['stock']:.3f})")
ax.axhline(0, color=MUTED, lw=1)
ax.set_xticks(ticks); ax.set_xticklabels(labels); ax.tick_params(axis="x", length=0)
ax.set_ylabel("ANLS gain over stock at the same budget"); clean(ax)
h = [plt.Line2D([], [], marker="o", ls="", ms=7, color=COL[a], label=NAME[a]) for a in ("conv", "attn")]
ax.legend(handles=h, frameon=False, loc="upper right", ncol=2)
fig.suptitle("Refiner on validation: CNN vs Transformer (each dot = one seed, bar = paired 95% CI; number = seed mean)",
             x=0.01, ha="left", fontsize=13)
fig.text(0.01, 0.005, "2,000 validation questions per set, final checkpoints, non-thinking, greedy. "
         "About 1.4M trainable parameters per arm; Gemma frozen.", color=MUTED, fontsize=9)
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); fig.savefig("outputs/figures/refiner_val.png", dpi=200); plt.close(fig)
print("ok")
