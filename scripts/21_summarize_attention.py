"""Summary of the attention-selector test (scripts/20_attention_selector.py). CPU only; run on the pod.

Reports: how well row attention matches the oracle rows (per layer and for the chosen layer
set), and the end-to-end table per dataset and split with paired bootstrap CIs. Claims use
split "test" (second half of the DocVQA located questions and all InfographicVQA ones); the
calibration half chose the layers. Est. TTFT is interpolated from the A40 latency table
(vision by patch count per ViT pass, LLM by image-token count); it is not a measurement.

Usage: python scripts/21_summarize_attention.py [--dir /workspace/results/attn_selector]
"""
import argparse, json, os, random, statistics

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="/workspace/results/attn_selector")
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
meta = {}
for r in map(json.loads, open(os.path.join(args.dir, "meta.jsonl"))):
    meta[(r["ds"], r["qid"])] = r
calib = json.load(open(os.path.join(args.dir, "calib.json")))

L = calib["n_layers"]
lines = ["Attention-selector test: located subset only; the oracle rows are the answer's rows +/- 1.", "",
         f"Calibration (first half of DocVQA, n={calib['n_calib']}): row AUROC by candidate "
         f"(raw = attention at the last question token; rel = divided by the pre-question attention): "
         f"{({k: round(v, 3) for k, v in calib['candidate_auroc'].items()})}; chosen: {calib['chosen']} "
         f"= layers {calib['chosen_layers']} of {L}.", ""]
top = sorted(range(L), key=lambda l: -calib["per_layer_auroc_q_end"][l])[:8]
lines.append("Best layers on calibration (layer: raw / relative / at last prompt token): "
             + ", ".join(f"{l}: {calib['per_layer_auroc_q_end'][l]:.3f} / {calib['per_layer_auroc_rel'][l]:.3f} / "
                         f"{calib['per_layer_auroc_gen'][l]:.3f}" for l in top))
lines.append("")

groups = [("DocVQA", "test"), ("InfographicVQA", "test"), ("pooled", "test"), ("DocVQA", "calib")]
for ds, split in groups:
    keys = [k for k, m in meta.items() if m["split"] == split and (ds == "pooled" or k[0] == ds)]
    keys = [k for k in keys if all((k[0], s, k[1]) in P for s in order)]
    if not keys: continue
    a = lambda s: [P[(d, s, q)]["anls"] for d, q in keys]
    m = [meta[k] for k in keys]
    v = [r["auroc_chosen"] for r in m if r["auroc_chosen"] is not None]
    lines += [f"## {ds}, split {split} (n={len(keys)})", "",
              f"Localization: row AUROC of the chosen attention {mean(v):.3f} (median {statistics.median(v):.3f}; 0.5 = chance); "
              f"top-K recall {mean([r['recall_topK'] for r in m]):.2f}; share of the oracle rows inside the attention band "
              f"{mean([r['band3_overlap'] for r in m]):.2f} vs random band {mean([r['random_band3_overlap'] for r in m]):.2f}; "
              f"rows per page {statistics.median([r['h'] for r in m]):.0f}, oracle rows {statistics.median([len(r['oracle_rows']) for r in m]):.0f}.", "",
              "| Setting | ANLS | vs coarse (paired, 95% CI) | Share of the oracle gain | Image tokens | Rows sharpened | Est. TTFT ms |",
              "|---|---|---|---|---|---|---|"]
    c, o = mean(a("coarse")), mean(a("after_row_oracle"))
    for s in order:
        x = a(s); d = [u - w for u, w in zip(x, a("coarse"))]; lo, hi = boot(d)
        rs = [P[(dd, s, q)] for dd, q in keys]
        share = "" if s == "coarse" or o - c < 1e-9 else f"{(mean(x) - c) / (o - c):.0%}"
        lines.append(f"| {s} | {mean(x):.3f} | {mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] | {share} "
                     f"| {mean([r['n_image_tokens'] for r in rs]):.0f} | {mean([len(r['rows']) for r in rs]):.1f} | {mean([est(r) for r in rs]):.0f} |")
    lines += ["", "Paired comparisons (95% CI):"]
    for x, y in [("after_row_oracle", "before_row_oracle"), ("after_attn_band3", "after_random_band3"),
                 ("after_attn_top3", "after_random_band3"), ("after_attn_topK", "after_row_shift"),
                 ("after_attn_band3", "before_attn_band3"), ("after_attn_band3", "after_row_oracle"),
                 ("after_attn_mass50", "after_attn_band3")]:
        d = [u - w for u, w in zip(a(x), a(y))]; lo, hi = boot(d)
        lines.append(f"- {x} − {y}: {mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    lines.append("")

# per-layer AUROC on the test split, both read-out positions
tm = [m for m in meta.values() if m["split"] == "test"]
if tm:
    for k, name in (("auroc_raw_all", "raw, mean of all layers"), ("auroc_rel_all", "relative, mean of all layers")):
        v = [m[k] for m in tm if m.get(k) is not None]
        lines.append(f"Test split, row AUROC, {name}: {mean(v):.3f}")
    lines.append("Per-layer row AUROC on the test split (layer: raw at last question token / relative / last prompt token):")
    for l in range(L):
        col = lambda key: mean([m[key][l] for m in tm if m[key][l] is not None])
        lines.append(f"- {l:2d}: {col('auroc_q_end_per_layer'):.3f} / {col('auroc_rel_per_layer'):.3f} / {col('auroc_gen_per_layer'):.3f}")
out = "\n".join(lines)
open(os.path.join(args.dir, "summary.md"), "w").write(out + "\n")
print(out)
