"""Summaries for refiner run 2 (scripts/40 evaluations, scripts/42 training). CPU only.

For every evaluation folder (one per run and rung, containing preds_<set>.jsonl from scripts/40):
  * per set: each row's score, paired difference to the stock row of the same batch with a paired
    bootstrap 95% CI (2,000 resamples over questions, seed 0), wins / losses (score >= 0.5 vs < 0.5);
    POPE also F1 (yes = positive);
  * seed families (rows "LABEL/arch:seed" with no left-out source): seed means, spread
    (max - min), seed-averaged score minus stock with CI;
  * family-vs-family paired differences (seed-averaged per question) with CI;
  * InfographicVQA / DocVQA only, if the next-budget stock row exists (STOCK_NEXT/b<budget>/):
    "gap closed" = (refined - stock_R) / (stock_next - stock_R) on the same questions, for every
    family's seed average, with a bootstrap CI of the ratio (same resamples), and the rule flags of
    notes/decisions.md (2026-11-16).
Also prints module times (module_ms.json) and training throughput (train_summary_*.json).

Usage: python scripts/41_summarize_run2.py --root outputs/results/refiner_run2 [--out summary.md]
"""
import argparse, glob, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", default=None)
args = ap.parse_args()
NEXT = {140: 280, 280: 560, 560: 1120}
ORDER = ["InfographicVQA", "DocVQA", "ChartQA", "TextVQA", "OCRBench", "AI2D", "MMStar", "POPE"]
FAM = {"InfographicVQA": "trained-on (val split)", "DocVQA": "trained-on (val split)", "ChartQA": "in-family (test split)",
       "TextVQA": "in-family (val split)", "OCRBench": "unseen", "AI2D": "unseen", "MMStar": "unseen", "POPE": "unseen"}
PAIRS = [("pconv", "conv"), ("pconvL", "conv"), ("convL", "conv"), ("pconvL", "convL"), ("pconvL", "pconv"),
         ("mlp", "conv"), ("attn", "conv"), ("attn", "mlp")]
REPS = 2000
_idx_cache = {}


def idx(n):
    if n not in _idx_cache:
        _idx_cache[n] = np.random.default_rng(0).integers(0, n, size=(REPS, n))
    return _idx_cache[n]


def ci(d):
    d = np.asarray(d, float)
    m = d[idx(len(d))].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(d):
    m, lo, hi = ci(d)
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def ratio_ci(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    I = idx(len(num))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num[I].mean(1) / den[I].mean(1)
    return num.mean() / den.mean(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)


def load(path):
    return [json.loads(l) for l in open(path)]


def family(name):
    """'s8000/conv:0' -> ('s8000/conv', 0); arms with a left-out source -> None."""
    label, _, spec = name.rpartition("/")
    p = spec.split(":")
    if len(p) != 2: return None
    return (f"{label}/{p[0]}" if label else p[0]), int(p[1])


def rung_of(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    return meta["args"]["rung"], meta


out = []
for d in sorted(glob.glob(os.path.join(args.root, "*", "rung*"))):
    if not glob.glob(os.path.join(d, "preds_*.jsonl")): continue
    R, meta = rung_of(d)
    rel = os.path.relpath(d, args.root)
    out += [f"## {rel} (rung {R}; git {meta['git']}; {meta['gpu']})", ""]
    teach = {n: v.get("teacher") for n, v in meta.get("rows_info", {}).items()}
    if teach: out += ["Teacher budgets: " + ", ".join(sorted({f"{v}" for v in teach.values()})), ""]
    mp = os.path.join(d, "module_ms.json")
    if os.path.exists(mp):
        mm = json.load(open(mp))
        out += ["Module time (median ms, n): " + ", ".join(f"{n} {v['median_ms']:.2f} ({v['n']})" for n, v in mm.items()), ""]
    for pc in ("patch_check.json", "fast_check.json"):
        if os.path.exists(os.path.join(d, pc)):
            out += [f"{pc}: {json.dumps(json.load(open(os.path.join(d, pc))))}", ""]
    for ds in ORDER:
        p = os.path.join(d, f"preds_{ds}.jsonl")
        if not os.path.exists(p): continue
        recs = load(p)
        names = list(recs[0]["rows"])
        S = {n: np.array([r["rows"][n]["score"] for r in recs], float) for n in names}
        st = S["stock"]
        out += [f"### {ds} ({FAM[ds]}), n = {len(recs)}; stock-{R} {st.mean():.4f}", "",
                "| Row | score | minus stock [paired 95% CI] | wins / losses |" + (" F1 |" if ds == "POPE" else ""),
                "|---|---|---|---|" + ("---|" if ds == "POPE" else "")]
        for n in names:
            x = S[n]
            w, l = int(((x >= .5) & (st < .5)).sum()), int(((st >= .5) & (x < .5)).sum())
            f1 = ""
            if ds == "POPE":
                lab = [r["rows"][n]["label"] for r in recs]; gold = [str(r["answer"]).lower().strip() for r in recs]
                tp = sum(a == "yes" and g == "yes" for a, g in zip(lab, gold)); fp = sum(a == "yes" and g == "no" for a, g in zip(lab, gold))
                fn = sum(a == "no" and g == "yes" for a, g in zip(lab, gold))
                pr, rc = (tp / (tp + fp) if tp + fp else 0), (tp / (tp + fn) if tp + fn else 0)
                f1 = f" {2 * pr * rc / (pr + rc) if pr + rc else 0:.4f} |"
            out.append(f"| {n} | {x.mean():.4f} | {'-' if n == 'stock' else fmt(x - st)} | {'-' if n == 'stock' else f'{w} / {l}'} |{f1}")
        out.append("")
        fams = {}
        for n in names:
            f = family(n)
            if f: fams.setdefault(f[0], []).append(n)
        avg = {}
        for f, ns in fams.items():
            means = [S[n].mean() for n in ns]
            avg[f] = np.mean([S[n] for n in ns], 0)
            out.append(f"- {f} ({len(ns)} seeds): seed means {', '.join(f'{m:.4f}' for m in means)}; mean {np.mean(means):.4f} "
                       f"(spread {max(means) - min(means):.4f}); seed-averaged minus stock {fmt(avg[f] - st)}")
        for a, b in PAIRS:
            for f in fams:
                lab, _, arch = f.rpartition("/")
                if arch != a: continue
                g = f"{lab}/{b}" if lab else b
                if g in avg:
                    out.append(f"- {f} minus {g} (seed-averaged, paired): {fmt(avg[f] - avg[g])}")
        labels = sorted({f.rpartition('/')[0] for f in fams if '/' in f})
        if labels:
            for arch in sorted({f.rpartition('/')[2] for f in fams}):
                seq = [f"{lab}/{arch}" for lab in labels if f"{lab}/{arch}" in avg]
                if len(seq) > 1:
                    out.append(f"- learning curve {arch}: " + "; ".join(f"{s.split('/')[0]} {avg[s].mean():.4f} ({fmt(avg[s] - st)})" for s in seq))
        if ds in ("InfographicVQA", "DocVQA") and R in NEXT:
            nd = os.path.join(args.root, "stock_next", f"b{NEXT[R]}")
            np_ = os.path.join(nd, f"preds_{ds}.jsonl")
            if os.path.exists(np_):
                nx = {r["qid"]: r["rows"]["stock"]["score"] for r in load(np_)}
                keep = [i for i, r in enumerate(recs) if r["qid"] in nx]
                sn = np.array([nx[recs[i]["qid"]] for i in keep]); s0 = st[keep]
                out.append(f"- gap: stock-{NEXT[R]} {sn.mean():.4f} vs stock-{R} {s0.mean():.4f} on {len(keep)} common questions; "
                           f"gap {fmt(sn - s0)}")
                for f in fams:
                    m, lo, hi = ratio_ci(avg[f][keep] - s0, sn - s0)
                    out.append(f"  - gap closed by {f} (seed average): {100 * m:.1f}% [{100 * lo:.1f}%, {100 * hi:.1f}%]")
                for n in names[1:]:
                    if family(n) is None:
                        m, lo, hi = ratio_ci(S[n][keep] - s0, sn - s0)
                        out.append(f"  - gap closed by {n}: {100 * m:.1f}% [{100 * lo:.1f}%, {100 * hi:.1f}%]")
        out.append("")
for p in sorted(glob.glob(os.path.join(args.root, "*", "train_summary_*.json"))):
    s = json.load(open(p))
    out.append(f"- train {os.path.relpath(p, args.root)}: rung {s['rung']}, teacher {s['teacher_budget']}, {s['samples_used']} samples, "
               f"{s['samples_per_s']} samples/s, {s['elapsed_s']} s, peak {s.get('peak_gb')} GB, mix sha {s['data_manifest_sha256'][:12]}, "
               f"git {s['git']}; params " + ", ".join(f"{a['spec']} {a['n_params']:,}" for a in s["arms"]) + f"; checks {json.dumps(s.get('checks', {}))}")
text = "\n".join(out) + "\n"
open(args.out or os.path.join(args.root, "summary.md"), "w").write(text)
print(text)
