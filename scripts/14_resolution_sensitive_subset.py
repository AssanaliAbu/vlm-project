"""Resolution-sensitive subset analysis on stored predictions (no GPU, no model).

VTC-Bench logic (arXiv 2510.07143): judge a token-reduction method on the questions where plain
downscaling fails. Subset = stock-140 wrong and stock-560 right (right = ANLS >= 0.5). Reports, per
dataset: how often each arm is right on that subset, win/loss counts against stock-140, and the
accuracy of an oracle that takes the better of stock-140 and the arm (an upper bound only).

Usage: python scripts/14_resolution_sensitive_subset.py [--res_dir outputs/results/smoke_armA]
           [--arms armA-6x6 armB-6x6-rerun armP-6x6]
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--res_dir", default=os.path.join(os.path.dirname(__file__), "..", "outputs", "results", "smoke_armA"))
ap.add_argument("--arms", nargs="*", default=["armA-6x6", "armB-6x6-rerun", "armP-6x6"])
args = ap.parse_args()

R = {}
for f in sorted(glob.glob(os.path.join(args.res_dir, "preds*.jsonl"))):
    for line in open(f):
        r = json.loads(line)
        R[(r["setting"], r["ds"], r["qid"])] = r["anls"]

S = ["stock-140", "stock-280", "stock-560"] + args.arms
for ds in ["InfographicVQA", "DocVQA"]:
    qs = sorted({q for (s, d, q) in R if d == ds and all((t, d, q) in R for t in S)})
    n = len(qs)
    ok = lambda s, q: R[(s, ds, q)] >= 0.5
    print(f"\n## {ds} (n={n})  accuracy (ANLS>=0.5): "
          + ", ".join(f"{s}={sum(ok(s, q) for q in qs) / n:.3f}" for s in S))
    hard = [q for q in qs if not ok("stock-140", q) and ok("stock-560", q)]
    print(f"resolution-sensitive subset (stock-140 wrong, stock-560 right): {len(hard)} ({len(hard) / n:.1%})")
    for s in ["stock-280"] + args.arms:
        print(f"   {s:16s} right on {sum(ok(s, q) for q in hard) / len(hard):.3f} of the subset")
    for s in args.arms + ["stock-280"]:
        w = sum(ok(s, q) and not ok("stock-140", q) for q in qs)
        l = sum(ok("stock-140", q) and not ok(s, q) for q in qs)
        u = sum(ok(s, q) or ok("stock-140", q) for q in qs) / n
        print(f"   vs stock-140: {s:16s} wins {w:4d}  loses {l:4d}  oracle-union accuracy {u:.3f}")
