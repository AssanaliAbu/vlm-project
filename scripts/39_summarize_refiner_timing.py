"""Summaries for the refiner runs (scripts/36, 37) and the strict timing (scripts/38). CPU only.
Paired bootstrap: 2,000 resamples, seed 0, over questions (refiner) or pages (timing).

Usage: python scripts/39_summarize_refiner_timing.py --dir outputs/results/refiner_run
"""
import argparse, json, os, random, statistics

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
args = ap.parse_args()


def boot(x, reps=2000):
    rng, n = random.Random(0), len(x)
    m = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps)]


def fmt(d):
    lo, hi = boot(d)
    return f"{sum(d) / len(d):+.3f} [{lo:+.3f}, {hi:+.3f}]"


out = []
tp = os.path.join(args.dir, "strict_timing", "raw.jsonl")
if os.path.exists(tp):
    rows = [json.loads(l) for l in open(tp)][1:]
    st = json.load(open(os.path.join(args.dir, "strict_timing", "selftest.json")))
    out += ["## Strict timing (single requests, image to first token, ms)", "", f"GPU: {st['meta']['gpu']}; self-tests: {json.dumps(st['summary'])}", ""]
    for ds in sorted({r["ds"] for r in rows}):
        by = {}
        for r in rows:
            if r["ds"] == ds: by.setdefault(r["setting"], {})[r["qid"]] = r
        qs = sorted(set.intersection(*[set(v) for v in by.values()]))
        out += [f"### {ds} ({len(qs)} pages)", "", "| Arm | image tokens | total | 95% CI | pre | vision | llm | total without pre |", "|---|---|---|---|---|---|---|---|"]
        for s, v in by.items():
            t = [v[q]["ms"]["total"] for q in qs]; lo, hi = boot(t)
            m = lambda k: statistics.mean(v[q]["ms"][k] for q in qs)
            tok = [v[q]["tokens"] for q in qs if v[q]["tokens"]]
            out.append(f"| {s} | {statistics.mean(tok):.0f} | {m('total'):.1f} | [{lo:.1f}, {hi:.1f}] | {m('pre'):.1f} | {m('vision'):.1f} | {m('llm'):.1f} | {m('total') - m('pre'):.1f} |"
                       if tok else f"| {s} | - | {m('total'):.1f} | [{lo:.1f}, {hi:.1f}] | {m('pre'):.1f} | {m('vision'):.1f} | {m('llm'):.1f} | {m('total') - m('pre'):.1f} |")
        for a in [s for s in by if s.startswith("ours")]:
            for b in [s for s in by if s.startswith("stock") and "/" not in s]:
                out.append(f"- {a} minus {b}: {fmt([by[a][q]['ms']['total'] - by[b][q]['ms']['total'] for q in qs])} ms")
        out.append("")

for rung in (140, 280):
    pp = os.path.join(args.dir, "refiner", f"rung{rung}", "preds.jsonl")
    if not os.path.exists(pp): continue
    rows = [json.loads(l) for l in open(pp)]
    names = [n for n in rows[0]["rows"] if n != "stock"]
    out += [f"## Refiners at the {rung} rung (teacher: stock-{4 * rung}); ANLS, paired against the stock tokens in the same batch", ""]
    mp = os.path.join(args.dir, "refiner", f"rung{rung}", "module_ms.json")
    if os.path.exists(mp):
        mm = json.load(open(mp))
        out += ["Module time (median ms): " + ", ".join(f"{n} {v['median_ms']:.2f}" for n, v in mm.items()), ""]
    for ds in ("InfographicVQA", "DocVQA"):
        R = [r["rows"] for r in rows if r["ds"] == ds]
        if not R: continue
        stock = [r["stock"]["anls"] for r in R]
        out += [f"### {ds} (n={len(R)}); stock-{rung} {sum(stock) / len(stock):.3f}", "", "| Arm | ANLS | minus stock (paired 95% CI) | wins / losses |", "|---|---|---|---|"]
        for n in names:
            x = [r[n]["anls"] for r in R]
            w = sum(a >= 0.5 > b for a, b in zip(x, stock)); l = sum(b >= 0.5 > a for a, b in zip(x, stock))
            out.append(f"| {n} | {sum(x) / len(x):.3f} | {fmt([a - b for a, b in zip(x, stock)])} | {w} / {l} |")
        out.append("")
        for arch in ("mlp", "conv", "attn"):
            seeds = [n for n in names if n.split(":")[0] == arch and len(n.split(":")) == 2]
            if not seeds: continue
            means = [sum(r[n]["anls"] for r in R) / len(R) for n in seeds]
            avg = [sum(r[n]["anls"] for n in seeds) / len(seeds) for r in R]
            out.append(f"- {arch}: seed means {', '.join(f'{m:.3f}' for m in means)}; mean over seeds {sum(means) / len(means):.3f}"
                       f" (spread {max(means) - min(means):.3f}); seed-averaged score minus stock {fmt([a - b for a, b in zip(avg, stock)])}")
        seedavg = {arch: [sum(r[n]["anls"] for n in names if n.split(':')[0] == arch and len(n.split(':')) == 2) / 3 for r in R] for arch in ("mlp", "conv", "attn")}
        for a, b in (("conv", "mlp"), ("attn", "mlp"), ("attn", "conv")):
            out.append(f"- {a} minus {b} (seed-averaged, paired): {fmt([x - y for x, y in zip(seedavg[a], seedavg[b])])}")
        out.append("")
text = "\n".join(out) + "\n"
open(os.path.join(args.dir, "summary.md"), "w").write(text)
print(text)
