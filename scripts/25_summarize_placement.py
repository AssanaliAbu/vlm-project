"""Summary of G2b (scripts/24_attention_placement.py). CPU only; run on the pod.

Per dataset and split: localization of the two attention read-outs, the end-to-end table with
paired bootstrap CIs, and the decision-rule comparisons (notes/decisions.md, 2026-11-12, G2b).
Claims use split "test". Est. TTFT is an estimate (A40 table; vision by patch count per ViT
pass, LLM by image-token count) and does NOT include re-reading the question in the
before-placement design (about 30 tokens) or the first pass's read-out.

Usage: python scripts/25_summarize_placement.py --dir /workspace/results/attn_placement
"""
import argparse, json, os, random, statistics

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="/workspace/results/attn_placement")
args = ap.parse_args()
VIS = [(0, 0.0), (1107, 32.0), (2394, 48.0), (4770, 114.0)]
LLM = [(123, 71.9), (266, 76.2), (530, 113.2)]


def interp(pts, x):
    if x <= pts[0][0]: return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1: return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    return y1 + (y1 - y0) * (x - x1) / (x1 - x0)


est = lambda r: interp(VIS, r["lo_patches"]) + (interp(VIS, r["hi_patches"]) if r["hi_patches"] else 0) + interp(LLM, r["n_image_tokens"])
mean = lambda x: sum(x) / len(x) if x else float("nan")


def boot(x, reps=2000):
    rng = random.Random(0); n = len(x)
    m = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps)]


P, order = {}, []
for r in map(json.loads, open(os.path.join(args.dir, "preds.jsonl"))):
    P[(r["ds"], r["setting"], r["qid"])] = r
    if r["setting"] not in order: order.append(r["setting"])
meta = {(r["ds"], r["qid"]): r for r in map(json.loads, open(os.path.join(args.dir, "meta.jsonl")))}
calib = json.load(open(os.path.join(args.dir, "calib.json")))
lines = ["G2b: sharp rows before the question; located subset; oracle rows = the answer's rows +/- 1.", "",
         f"Calibration (n={calib['n_calib']}): last question token -> {calib['qend']['chosen']} layers {calib['qend']['layers']} "
         f"{calib['qend']['auroc']}; last prompt token -> {calib['gen']['chosen']} layers {calib['gen']['layers']} {calib['gen']['auroc']}", ""]
for ds, split in [("DocVQA", "test"), ("InfographicVQA", "test"), ("pooled", "test"), ("DocVQA", "calib")]:
    keys = [k for k, m in meta.items() if m["split"] == split and (ds == "pooled" or k[0] == ds)
            and all((k[0], s, k[1]) in P for s in order)]
    if not keys: continue
    a = lambda s: [P[(d, s, q)]["anls"] for d, q in keys]
    m = [meta[k] for k in keys]
    au = lambda key: mean([r[key] for r in m if r[key] is not None])
    lines += [f"## {ds}, split {split} (n={len(keys)})", "",
              f"Row AUROC: last question token {au('auroc_qend'):.3f}, last prompt token {au('auroc_gen'):.3f} (0.5 = chance). "
              f"Share of the oracle rows inside the band: " + ", ".join(
                  f"{k} {mean([r['overlap'][k] for r in m]):.2f}" for k in m[0]["overlap"]) +
              f"; rows per page {statistics.median([r['h'] for r in m]):.0f}.", "",
              "| Setting | ANLS | vs coarse (paired, 95% CI) | Share of the oracle gain | Image tokens | Rows | Est. TTFT ms |",
              "|---|---|---|---|---|---|---|"]
    c, o = mean(a("coarse")), mean(a("before_row_oracle"))
    for s in order:
        x = a(s); d = [u - v for u, v in zip(x, a("coarse"))]; lo, hi = boot(d)
        rs = [P[(dd, s, q)] for dd, q in keys]
        share = "" if s == "coarse" or o - c < 1e-9 else f"{(mean(x) - c) / (o - c):.0%}"
        lines.append(f"| {s} | {mean(x):.3f} | {mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] | {share} "
                     f"| {mean([r['n_image_tokens'] for r in rs]):.0f} | {mean([len(r['rows']) for r in rs]):.1f} | {mean([est(r) for r in rs]):.0f} |")
    lines += ["", "Paired comparisons (95% CI):"]
    for x, y in [("before_gen_band3", "before_random_band3"), ("before_qend_band3", "before_random_band3"),
                 ("before_gen_band3", "before_qend_band3"), ("before_gen_band3", "before_row_oracle"),
                 ("before_gen_top3", "before_gen_band3"), ("before_gen_mass50", "before_gen_band3"),
                 ("before_gen_band5", "before_gen_band3"), ("repeatq_row_oracle", "before_row_oracle"),
                 ("repeatq_qend_band3", "before_qend_band3")]:
        d = [u - v for u, v in zip(a(x), a(y))]; lo, hi = boot(d)
        lines.append(f"- {x} − {y}: {mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    lines.append("")
out = "\n".join(lines)
open(os.path.join(args.dir, "summary.md"), "w").write(out + "\n")
print(out)
