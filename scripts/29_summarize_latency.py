"""Summary of scripts/28_latency_two_pass.py. CPU only; run on the pod.

Per batch size and dataset: median time per item of every setting, the compute proxies, and the
comparison the decision rule asks for (notes/decisions.md, "Latency gate", 2026-11-13): our time
against the stock mixture of Stock-280 and Stock-560 that reaches our accuracy (a random mixture
of two budgets gets the linear interpolation of their accuracies at the same mix of their times).
Accuracies are the full-validation ANLS of F10 (outputs/results/attn_full/summary.md), not
re-measured here. Times of a batch are divided by the batch size.

Usage: python scripts/29_summarize_latency.py [--dir /workspace/results/latency_two_pass]
"""
import argparse, json, os, random, statistics

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="/workspace/results/latency_two_pass")
args = ap.parse_args()

ACC = {"DocVQA": {"stock-140": 0.653, "stock-280": 0.783, "stock-560": 0.851, "ours": 0.814},
       "InfographicVQA": {"stock-140": 0.351, "stock-280": 0.467, "stock-560": 0.561, "ours": 0.488}}
FAMILIES = [("generate", ["ours/naive"]), ("fast", ["ours/fast", "ours/fast-kv"])]

lines = open(os.path.join(args.dir, "raw.jsonl")).read().splitlines()
meta = json.loads(lines[0])["meta"]
recs = [json.loads(x) for x in lines[1:]]
st = json.load(open(os.path.join(args.dir, "selftest.json")))["summary"]
valid = st["valid"]
is_valid = lambda s: valid["stock/" + s.split("/")[1]] if s.startswith("stock") else valid[s]

mean = lambda x: sum(x) / len(x)
med = statistics.median


def boot(x, reps=2000):
    rng = random.Random(0); n = len(x)
    m = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps)]


def iqr(x):
    q = statistics.quantiles(x, n=4)
    return q[0], q[2]


out = [f"Latency of the two-pass attention selector vs the stock budgets. GPU {meta['gpu']}, torch {meta['torch']}, "
       f"git {meta['git']}; {meta['args']['n']} items per dataset, {meta['args']['reps']} repetitions per item (median), "
       f"{meta['args']['warmup']} warm-up items. Time = pixel tensors to first token, per item (batch time / batch size); "
       f"CPU preprocessing excluded. Read-out at layer {meta['read_layer']}; layers {meta['first_shared_layer']}..{meta['layers'] - 1} share keys/values.", "",
       "Self-tests (share of items passing; n = %d): %s" % (st["n"], json.dumps({k: v for k, v in st.items() if k not in ("valid", "n")})),
       "Settings valid for timing: " + json.dumps(valid), ""]

verdicts = {}
for B in sorted({r["B"] for r in recs}):
    for ds in ACC:
        rs = [r for r in recs if r["B"] == B and r["ds"] == ds]
        if not rs: continue
        by = {}
        for r in rs: by.setdefault(r["setting"], {})[r["qid"]] = r
        qids = sorted(set.intersection(*[set(v) for v in by.values()]))
        t = lambda s, k="total": [by[s][q]["ms"][k] / B for q in qids]
        out += [f"## Batch {B}, {ds} (n={len(qids)})", "",
                "| Setting | ANLS (F10) | Image tokens | ViT patches | LLM position-layers | Vision ms | LLM ms | Total ms, median [IQR] | Mean ms | x stock-280 (same path) | Self-test |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in by:
            fam = "generate" if s.endswith(("generate", "naive")) else "fast"
            ref = mean(t(f"stock-280/{fam}"))
            acc = ACC[ds]["ours"] if s.startswith("ours") else ACC[ds][s.split("/")[0]]
            lo, hi = iqr(t(s))
            col = lambda k: med([by[s][q][k] for q in qids])
            out.append(f"| {s} | {acc:.3f} | {col('image_tokens'):.0f} | {col('vit_patches'):.0f} | {col('llm_position_layers'):.0f} "
                       f"| {med(t(s, 'vision')):.1f} | {med(t(s, 'llm')):.1f} | {med(t(s)):.1f} [{lo:.1f}, {hi:.1f}] | {mean(t(s)):.1f} "
                       f"| {mean(t(s)) / ref:.2f} | {'ok' if is_valid(s) else 'FAILED'} |")
        s0 = "ours/fast-kv" if "ours/fast-kv" in by else "ours/fast"
        out += ["", f"Stages of {s0} (median ms per item): " + ", ".join(
            f"{name} {med(t(s0, k)):.1f}" for k, name in (("vis1", "blurry-page ViT"), ("llm1", "pass 1 + read-out"),
                                                          ("vis2", "sharp rows ViT"), ("llm2", "pass 2")))]
        a = ACC[ds]
        frac = (a["ours"] - a["stock-280"]) / (a["stock-560"] - a["stock-280"])
        out += ["", f"Equal-accuracy stock mixture: {1 - frac:.0%} Stock-280 + {frac:.0%} Stock-560 reaches ANLS {a['ours']:.3f}. "
                    "Paired difference of the mean time per item, ours − mixture (95% CI, 2000 bootstrap resamples, seed 0):"]
        for fam, ours in FAMILIES:
            t280, t560 = t(f"stock-280/{fam}"), t(f"stock-560/{fam}")
            mix = [(1 - frac) * x + frac * y for x, y in zip(t280, t560)]
            for s in ours:
                if s not in by: continue
                d = [x - y for x, y in zip(t(s), mix)]
                lo, hi = boot(d)
                win = hi < 0 and is_valid(s) and is_valid(f"stock-280/{fam}")
                verdicts.setdefault((B, fam, s), {})[ds] = win
                out.append(f"- {s} vs {fam} mixture: {mean(t(s)):.1f} vs {mean(mix):.1f} ms, difference {mean(d):+.1f} [{lo:+.1f}, {hi:+.1f}] "
                           f"({mean(t(s)) / mean(mix) - 1:+.0%}); vs Stock-280 {mean(t(s)) / mean(t280) - 1:+.0%}, vs Stock-560 "
                           f"{mean(t(s)) / mean(t560) - 1:+.0%} -> {'FASTER' if win else 'not faster'}"
                           + ("" if is_valid(s) else " (self-test failed: not counted)"))
        out.append("")

wins = {k: v for k, v in verdicts.items() if len(v) == len(ACC) and all(v.values())}
go = any(fam == "fast" for _, fam, _ in wins)
strong = any(fam == "generate" and B == 1 for B, fam, _ in wins)
out += ["## Decision (rule in notes/decisions.md, Latency gate)", "",
        "Settings faster than the equal-accuracy stock mixture on BOTH datasets: "
        + (", ".join(f"batch {B} {s}" for B, _, s in sorted(wins)) or "none"),
        f"Result: {'STRONG GO' if strong else 'GO' if go else 'NO-GO'}"]
text = "\n".join(out)
open(os.path.join(args.dir, "summary.md"), "w").write(text + "\n")
print(text)
