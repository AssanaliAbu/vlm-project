"""Offline summary of the mixed-token oracle test (scripts/18_mixed_token_oracle.py). No GPU.

Per dataset, on the located subset: ANLS per setting, paired differences with bootstrap CIs
against the coarse page and against all-fine tokens, the share of the coarse -> fine gap
recovered, image tokens, ViT patches, and an ESTIMATED time to first token. Also the stock
budgets from the stored full-validation predictions restricted to the same questions, the
decision-rule comparisons (notes/decisions.md, 2026-11-12) and the raw q.k AUROCs.

The TTFT column is an estimate, not a measurement: it interpolates the A40 latency table
(outputs/results/latency) separately for the vision encoder (by patch count, one term per ViT
pass) and for the LLM (by image-token count).

Usage: python scripts/19_summarize_mixed.py [--dir outputs/results/mixed_oracle]
"""
import argparse, json, os, random, statistics

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=os.path.join(os.path.dirname(__file__), "..", "outputs", "results", "mixed_oracle"))
ap.add_argument("--stored", default=os.path.join(os.path.dirname(__file__), "..", "outputs", "results", "smoke_armA", "preds.jsonl"))
args = ap.parse_args()

VIS = [(0, 0.0), (1107, 32.0), (2394, 48.0), (4770, 114.0)]      # patches -> vision ms (A40)
LLM = [(123, 71.9), (266, 76.2), (530, 113.2)]                   # image tokens -> TTFT minus vision ms


def interp(pts, x):
    if x <= pts[0][0]: return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1: return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    return y1 + (y1 - y0) * (x - x1) / (x1 - x0)


def est_ttft(r):
    s = r["setting"]
    if s == "fine_all": vis = interp(VIS, r["hi_patches"])                      # one high-res pass
    elif s == "coarse": vis = interp(VIS, r["lo_patches"])
    elif s.startswith("sparse_") or s.startswith("crop_"):                      # low-res pass + small pass
        vis = interp(VIS, r["lo_patches"]) + interp(VIS, r["hi_patches"])
    else: vis = interp(VIS, r["lo_patches"]) + interp(VIS, 4770)                # needs the full high-res pass
    return vis + interp(LLM, r["n_image_tokens"])


def boot(x, reps=2000):
    rng = random.Random(0); n = len(x)
    m = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps)]


P = {}
for r in map(json.loads, open(os.path.join(args.dir, "preds.jsonl"))):
    P[(r["ds"], r["setting"], r["qid"])] = r
stored = {}
if os.path.exists(args.stored):
    for r in map(json.loads, open(args.stored)):
        stored[(r["ds"], r["setting"], r["qid"])] = r["anls"]
meta = [json.loads(l) for l in open(os.path.join(args.dir, "meta.jsonl"))]
settings = []
for (_, s, _) in P:
    if s not in settings: settings.append(s)

lines = ["Mixed-token oracle test: located subset only (extractive answers OCR could find).", ""]
for ds in ["DocVQA", "InfographicVQA"]:
    qs = sorted({q for (d, s, q) in P if d == ds and all((ds, t, q) in P for t in settings)})
    if not qs: continue
    a = lambda s: [P[(ds, s, q)]["anls"] for q in qs]
    mean = lambda x: sum(x) / len(x)
    c, f = mean(a("coarse")), mean(a("fine_all"))
    lines += [f"## {ds} (n={len(qs)})", "",
              "| Setting | ANLS | vs coarse (paired, 95% CI) | Gap recovered | Image tokens | ViT patches | Est. TTFT ms |",
              "|---|---|---|---|---|---|---|"]
    for s in settings:
        x = a(s); d = [u - v for u, v in zip(x, a("coarse"))]; lo, hi = boot(d)
        rs = [P[(ds, s, q)] for q in qs]
        gap = "" if s in ("coarse", "fine_all") or f - c < 1e-9 else f"{(mean(x) - c) / (f - c):.0%}"
        lines.append(f"| {s} | {mean(x):.3f} | {mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] | {gap} "
                     f"| {mean([r['n_image_tokens'] for r in rs]):.0f} | {mean([r['lo_patches'] + r['hi_patches'] for r in rs]):.0f} "
                     f"| {mean([est_ttft(r) for r in rs]):.0f} |")
    for s in ["stock-140", "stock-280", "stock-560"]:
        if all((ds, s, q) in stored for q in qs):
            lines.append(f"| {s} (stored, same questions) | {mean([stored[(ds, s, q)] for q in qs]):.3f} | | | | | |")
    lines += ["", "Decision-rule comparisons (paired, 95% CI):"]
    for o in ("box", "row"):
        for x, y in [(f"append_{o}", f"append_shift_{o}"), (f"inplace_{o}", f"append_shift_{o}"),
                     (f"sparse_append_{o}", f"append_{o}"), (f"append_qk_{o}", f"append_shift_{o}"),
                     (f"crop_{o}", f"append_{o}"), (f"only_{o}", f"append_{o}"), (f"append_{o}", "fine_all")]:
            if x in settings and y in settings:
                d = [u - v for u, v in zip(a(x), a(y))]; lo, hi = boot(d)
                lines.append(f"- {x} − {y}: {mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    m = [r for r in meta if r["ds"] == ds and r["qid"] in set(qs)]
    if m:
        lines += ["", f"Cells selected (of {statistics.median([r['w'] * r['h'] for r in m]):.0f} median): "
                      f"box median {statistics.median([r['cells_box'] for r in m]):.0f}, "
                      f"row median {statistics.median([r['cells_row'] for r in m]):.0f}."]
        for k in ["auroc_qk_centered_max_vs_box", "auroc_qk_raw_max_vs_box", "auroc_qk_centered_mean_vs_box"]:
            v = [r[k] for r in m if r.get(k) is not None]
            if v:
                lines.append(f"- {k}: mean {mean(v):.3f}, median {statistics.median(v):.3f}, "
                             f"above 0.5 on {sum(u > 0.5 for u in v) / len(v):.0%} of questions (0.5 = chance)")
    lines.append("")
out = "\n".join(lines)
open(os.path.join(args.dir, "summary.md"), "w").write(out + "\n")
print(out)
