"""Summary of the full-validation attention run (scripts/22_attention_full_eval.py). CPU only; run on the pod.

Per dataset: ANLS of the blurry page answered in the same run, of the attention-selected
setting(s), and of the stored stock budgets on the same questions; paired bootstrap CIs; image
tokens, rows sharpened, and an ESTIMATED time to first token (interpolated from the A40 latency
table: vision by patch count per ViT pass, LLM by image-token count; stock budgets measured).
Stored stock runs used another GPU and the default attention kernel, so differences against
them carry that extra noise (about 0.007 ANLS between nominally identical runs).

Usage: python scripts/23_summarize_full.py --dir /workspace/results/attn_full
"""
import argparse, glob, json, os, random

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="/workspace/results/attn_full")
ap.add_argument("--stored", default=os.path.join(os.path.dirname(__file__), "..", "outputs", "results", "smoke_armA", "preds.jsonl"))
args = ap.parse_args()

VIS = [(0, 0.0), (1107, 32.0), (2394, 48.0), (4770, 114.0)]
LLM = [(123, 71.9), (266, 76.2), (530, 113.2)]
MEASURED = {"stock-140": 105.4, "stock-280": 124.9, "stock-560": 227.5}


def interp(pts, x):
    if x <= pts[0][0]: return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1: return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    return y1 + (y1 - y0) * (x - x1) / (x1 - x0)


est = lambda r: interp(VIS, r["lo_patches"]) + (interp(VIS, r["hi_patches"]) if r["hi_patches"] else 0) + interp(LLM, r["n_image_tokens"])
mean = lambda x: sum(x) / len(x)


def boot(x, reps=2000):
    rng = random.Random(0); n = len(x)
    m = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps)]


P, ours = {}, []
for f in sorted(glob.glob(os.path.join(args.dir, "preds_*.jsonl"))):
    for r in map(json.loads, open(f)):
        P[(r["ds"], r["setting"], r["qid"])] = r
        if r["setting"] not in ours: ours.append(r["setting"])
stored = {}
for r in map(json.loads, open(args.stored)):
    stored[(r["ds"], r["setting"], r["qid"])] = r
stock = ["stock-140", "stock-280", "stock-560"]
lines = ["Attention-selected sharp rows, full validation sets (no oracle). Est. TTFT is an estimate for our settings.", ""]
for ds in ["InfographicVQA", "DocVQA"]:
    qs = sorted({q for (d, s, q) in P if d == ds and all((ds, t, q) in P for t in ours)
                 and all((ds, t, q) in stored for t in stock)})
    if not qs: continue
    a = lambda s: [(P if s in ours else stored)[(ds, s, q)]["anls"] for q in qs]
    lines += [f"## {ds} (n={len(qs)})", "", "| Setting | ANLS (95% CI) | Image tokens | Rows sharpened | TTFT ms |", "|---|---|---|---|---|"]
    for s in stock + ours:
        x = a(s); lo, hi = boot(x)
        if s in ours:
            rs = [P[(ds, s, q)] for q in qs]
            extra = f"{mean([r['n_image_tokens'] for r in rs]):.0f} | {mean([len(r['rows']) for r in rs]):.1f} | {mean([est(r) for r in rs]):.0f} (est.)"
        else:
            extra = f"{mean([stored[(ds, s, q)].get('n_image_tokens', 0) for q in qs]):.0f} | – | {MEASURED[s]:.0f} (measured)"
        lines.append(f"| {s} | {mean(x):.3f} [{lo:.3f}, {hi:.3f}] | {extra} |")
    lines += ["", "Paired differences (95% CI):"]
    for s in ours:
        for ref in [o for o in ours if o.startswith("coarse") and o != s] + stock:
            d = [u - v for u, v in zip(a(s), a(ref))]; lo, hi = boot(d)
            lines.append(f"- {s} − {ref}: {mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    lines.append("")
out = "\n".join(lines)
open(os.path.join(args.dir, "summary.md"), "w").write(out + "\n")
print(out)
