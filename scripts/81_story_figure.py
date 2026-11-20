"""Story figure for the slides: accuracy against measured time for stock Gemma 4 E4B, the trained refiner and the
training-free gated zoom. Reads stored results only (no GPU). Writes outputs/figures/story_accuracy_time.png.
Sources: outputs/results/paper_p1/sweep.csv (device a, full validation sets; stock = zoom rate 0 at each budget),
refiner gain from outputs/results/refiner_run/summary.md (F19: CNN, budget 280, seed mean, 2,000 questions per set,
module time 0.4 ms measured on another GPU)."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a63", "#e6e5df", "#fcfcfb"
C = {"z560": "#2a78d6", "z280": "#1baf7a", "ref": "#eb6834", "stock": "#6b6a63"}
plt.rcParams.update({"font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "figure.facecolor": SURF, "axes.facecolor": SURF, "font.family": "DejaVu Sans"})
rows = [r for r in csv.DictReader(open("outputs/results/paper_p1/sweep.csv")) if r["device"] == "a" and r["kind"] == "gated"]
REF_GAIN = {"InfographicVQA": 0.020, "DocVQA": 0.020}   # CNN refiner at budget 280, seed mean over stock (F19)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
for ax, ds in zip(axes, ("InfographicVQA", "DocVQA")):
    cur = {}
    for B in ("280", "560"):
        pts = sorted(((float(r["time_ms"]), float(r["anls"]), float(r["calib_zoom_rate"]), float(r["pct1120"])) for r in rows if r["dataset"] == ds and r["B"] == B))
        cur[B] = pts
    s280, s560 = cur["280"][0], cur["560"][0]
    assert s280[2] == 0.0 and s560[2] == 0.0
    t1120 = s560[0] / s560[3]
    full = [float(r["anls"]) for r in csv.DictReader(open("outputs/results/paper_p1/sweep.csv")) if r["device"] == "a" and r["dataset"] == ds and r["kind"] == "cascade" and r["B"] == "560" and float(r["calib_zoom_rate"]) == 1.0]
    a1120 = full[0]  # stock cascade at rate 1 = Stock-1120 answers
    stock = [(s280[0], s280[1], "280"), (s560[0], s560[1], "560"), (t1120, a1120, "1120")]
    ax.plot([p[0] for p in stock], [p[1] for p in stock], color=C["stock"], lw=2, marker="o", ms=8, markeredgecolor=SURF, markeredgewidth=1.5, zorder=3)
    for x, y, lab in stock:
        ax.annotate(f"stock {lab}", (x, y), xytext=(8, -14), textcoords="offset points", fontsize=10.5, color=INK)
    for B, key, lab in (("280", "z280", "zoom from page 280"), ("560", "z560", "zoom from page 560")):
        p = cur[B]
        ax.plot([q[0] for q in p], [q[1] for q in p], color=C[key], lw=2.2, zorder=4)
        ax.plot([p[-1][0]], [p[-1][1]], "o", ms=7, color=C[key], markeredgecolor=SURF, markeredgewidth=1.5, zorder=5)
        ax.annotate(lab, (p[-1][0], p[-1][1]), xytext=(9, 3 if B == "560" else -13), textcoords="offset points", ha="left", va="center", fontsize=10.5, color=INK)
    x, y = s280[0] + 0.4, s280[1] + REF_GAIN[ds]
    ax.annotate("", xy=(x, y), xytext=(s280[0], s280[1]), arrowprops=dict(arrowstyle="-|>", color=C["ref"], lw=2.2), zorder=6)
    ax.plot([x], [y], "o", ms=7, color=C["ref"], markeredgecolor=SURF, markeredgewidth=1.5, zorder=7)
    ax.annotate("trained CNN refiner\n+0.020 accuracy, +0.4 ms", (x, y), xytext=(95, -22), textcoords="offset points", fontsize=10.5, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkA=2, shrinkB=5))
    ax.set_title(ds + " (validation, full set)", loc="left", fontsize=12.5, pad=14)
    ax.set_xlabel("Measured time, image to first token (ms)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_xlim(40, t1120 + 32)
axes[0].set_ylabel("Accuracy (ANLS)")
h = [plt.Line2D([], [], color=C["stock"], lw=2, marker="o", label="Stock Gemma 4 E4B (budgets 280, 560, 1120)"),
     plt.Line2D([], [], color=C["ref"], lw=2.2, marker="o", label="Trained refiner (1.4M parameters)"),
     plt.Line2D([], [], color=C["z280"], lw=2.2, label="Gated zoom, page 280 (nothing trained)"),
     plt.Line2D([], [], color=C["z560"], lw=2.2, label="Gated zoom, page 560 (nothing trained)")]
fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.94), fontsize=11)
fig.suptitle("Accuracy against measured time: stock settings, the trained refiner and training-free zoom", x=0.01, ha="left", fontsize=13.5)
fig.text(0.01, 0.008, "Time on one RTX PRO 4500 Blackwell Server Edition, single requests, thinking off. Zoom curves: gate threshold swept from never to always zoom.\n"
         "Refiner gain measured on 2,000 questions per set; its 0.4 ms was measured on another GPU.", color=MUTED, fontsize=8.8)
fig.tight_layout(rect=(0, 0.06, 1, 0.84)); fig.savefig("outputs/figures/story_accuracy_time.png", dpi=200); print("ok")
