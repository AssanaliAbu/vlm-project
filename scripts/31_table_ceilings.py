"""Ceilings and training-free baselines from the selector action tables (scripts/30). CPU only;
run on the pod. Nothing is trained here.

Per validation table (one row per question: the blurry-page answer and the answer with each
candidate band of sharp rows), and with the stored stock answers for the same questions:
  1. accuracy of fixed policies: blurry page; attention band (F10's selector); a random band
     (exact mean over the candidates); the top band (position prior); the best band (oracle
     "where"); best of page and bands (oracle "where" + "whether"); the band with the highest
     gold log-probability; a spatially consistent ceiling (a band only counts if a neighbouring
     candidate does at least as well, which removes isolated lucky answers);
  2. how often the attention band helps, hurts or changes nothing against the blurry page;
  3. training-free gate signals: AUROC of first-token probability, margin and entropy for "the
     attention band beats the page" and for "the page is wrong"; agreement between the two answers;
  4. gate frontiers: sharpen a share f of the questions (ranked at random, by confidence, or by an
     oracle), accuracy against f, and the margin over the stock ladder at equal time, using the
     per-item times of the latency gate (F12; fast path; CPU preprocessing NOT included, batches of
     identical items: see the audit note in notes/STATE.md). Time(f) = t(Stock-140) + f * (t(two
     passes) - t(Stock-140)); the gate itself is assumed free.
Intervals: bootstrap over questions (1,000 resamples, seed 0); questions on the same page are
not independent, so they are too tight.

Usage: python scripts/31_table_ceilings.py --tables DIR --stock outputs/results/smoke_armA/preds.jsonl --out DIR
"""
import argparse, json, os, random

ap = argparse.ArgumentParser()
ap.add_argument("--tables", required=True, help="folder with val_docvqa/ and val_infovqa/ (table.jsonl inside)")
ap.add_argument("--stock", required=True, help="per-question stock predictions (settings stock-140/280/560)")
ap.add_argument("--out", required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# mean ms per item from outputs/results/latency_two_pass/summary.md: (Stock-140, Stock-280, Stock-560, ours)
TIMES = {"DocVQA": {"batch 1 (fast path)": (97.4, 115.4, 188.3, 175.9), "batch 8 (fast path, cache reuse)": (36.0, 72.5, 168.2, 66.7)},
         "InfographicVQA": {"batch 1 (fast path)": (89.6, 111.5, 186.5, 164.5), "batch 8 (fast path, cache reuse)": (35.0, 72.4, 167.5, 54.4)}}
norm = lambda s: " ".join(s.strip().lower().split())
mean = lambda x: sum(x) / len(x) if x else float("nan")


def boot(x, reps=1000):
    rng = random.Random(0); n = len(x)
    m = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps)]


def auroc(score, y):
    pos = [s for s, t in zip(score, y) if t]; neg = [s for s, t in zip(score, y) if not t]
    if not pos or not neg: return float("nan")
    order = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i = 0.0, 0
    while i < len(order):                      # average ranks for ties
        j = i
        while j < len(order) and order[j][0] == order[i][0]: j += 1
        r = (i + j + 1) / 2
        rank_sum += r * sum(t for _, t in order[i:j]); i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def stock_line(t, T, S):
    """Accuracy of the stock mixture at mean time t (piecewise linear through the three budgets)."""
    pts = sorted(zip(T, S))
    if t <= pts[0][0]: return pts[0][1]
    for (t0, a0), (t1, a1) in zip(pts, pts[1:]):
        if t <= t1: return a0 + (a1 - a0) * (t - t0) / (t1 - t0)
    return pts[-1][1]


stock = {}
for r in map(json.loads, open(args.stock)):
    if r["setting"].startswith("stock-"):
        stock[(r["ds"], r["qid"], r["setting"])] = r["anls"]

out, J = [], {}
for name, ds in (("val_docvqa", "DocVQA"), ("val_infovqa", "InfographicVQA")):
    path = os.path.join(args.tables, name, "table.jsonl")
    if not os.path.exists(path): continue
    rows = [json.loads(l) for l in open(path)]
    Q = []
    for r in rows:
        c = r["coarse"]["anls"]
        b = sorted(r["bands"], key=lambda x: x["start"])
        q = {"c": c, "n": len(b), "p1": r["conf"]["p1"], "margin": r["conf"]["margin"], "ent": r["conf"]["entropy"],
             "s140": stock.get((ds, r["qid"], "stock-140")), "s280": stock.get((ds, r["qid"], "stock-280")),
             "s560": stock.get((ds, r["qid"], "stock-560"))}
        if b:
            an = [x["anls"] for x in b]
            att = next(x for x in b if x["start"] == r["attn_start"])
            coh = [min(an[i], max(an[j] for j in (i - 1, i + 1) if 0 <= j < len(b) and abs(b[j]["start"] - b[i]["start"]) <= r["rows"]))
                   if any(0 <= j < len(b) and abs(b[j]["start"] - b[i]["start"]) <= r["rows"] for j in (i - 1, i + 1)) else 0.0
                   for i in range(len(b))]
            lps = [x["lp"] if x["lp"] is not None else -1e9 for x in b]
            q.update(a=att["anls"], best=max(an), rnd=mean(an), top=an[0], coh=max(coh), lpbest=an[lps.index(max(lps))],
                     agree=norm(att["pred"]) == norm(r["coarse"]["pred"]), rel=r["attn_start"] / max(1, r["grid"][1] - r["rows"]),
                     n_right=sum(x >= 0.5 for x in an))
        else:
            q.update(a=c, best=c, rnd=c, top=c, coh=c, lpbest=c, agree=True, rel=0.0, n_right=0)
        Q.append(q)
    n = len(Q)
    col = lambda k: [q[k] for q in Q]
    have = [q for q in Q if q["s280"] is not None and q["s560"] is not None and q["s140"] is not None]
    S = [mean([q[k] for q in have]) for k in ("s140", "s280", "s560")]
    out += [f"## {ds} (n={n}; stock answers for {len(have)} of them; {mean(col('n')):.1f} candidate bands per question)", "",
            "| Policy | ANLS [95% CI] | vs blurry page | vs Stock-280 (paired) | vs Stock-560 (paired) |", "|---|---|---|---|---|"]
    pol = [("blurry page (140 tokens)", "c"), ("stock-140 (stored run)", "s140"), ("stock-280 (stored run)", "s280"), ("stock-560 (stored run)", "s560"),
           ("random band (mean over candidates)", "rnd"), ("top band (position prior)", "top"), ("attention band (training-free, F10)", "a"),
           ("band with the highest gold log-probability", "lpbest"), ("best band, spatially consistent", "coh"),
           ("best band (oracle where, always sharpen)", "best")]
    Jd = {"n": n, "policies": {}}
    for label, k in pol:
        x = [q[k] for q in (have if k.startswith("s") else Q)]
        lo, hi = boot(x)
        cells = [f"{mean(x):.3f} [{lo:.3f}, {hi:.3f}]"]
        cells.append("" if k.startswith("s") or k == "c" else f"{mean([q[k] - q['c'] for q in Q]):+.3f}")
        for sk in ("s280", "s560"):
            if k.startswith("s"): cells.append(""); continue
            d = [q[k] - q[sk] for q in have]; lo, hi = boot(d)
            cells.append(f"{mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
        Jd["policies"][k] = mean(x)
    x = [max(q["best"], q["c"]) for q in Q]; x2 = [max(q["a"], q["c"]) for q in Q]; x3 = [max(q["coh"], q["c"]) for q in Q]
    out += [f"| best of page and best band (oracle where + whether) | {mean(x):.3f} | {mean(x) - mean(col('c')):+.3f} | | |",
            f"| best of page and consistent best band | {mean(x3):.3f} | {mean(x3) - mean(col('c')):+.3f} | | |",
            f"| best of page and attention band (oracle whether only) | {mean(x2):.3f} | {mean(x2) - mean(col('c')):+.3f} | | |", ""]
    Jd["policies"].update(best_or_page=mean(x), coh_or_page=mean(x3), attn_or_page=mean(x2))
    helps = mean([q["a"] > q["c"] for q in Q]); hurts = mean([q["a"] < q["c"] for q in Q])
    wrong = [q for q in Q if q["c"] < 0.5]
    out += [f"Attention band against the blurry page: helps on {helps:.1%} of questions, hurts on {hurts:.1%}, no change on {1 - helps - hurts:.1%}. "
            f"Page already right (ANLS ≥ 0.5) on {1 - len(wrong) / n:.1%}; of the {len(wrong)} it gets wrong, the attention band fixes "
            f"{mean([q['a'] >= 0.5 for q in wrong]):.1%}, some band fixes {mean([q['best'] >= 0.5 for q in wrong]):.1%}, "
            f"a spatially consistent band fixes {mean([q['coh'] >= 0.5 for q in wrong]):.1%}; "
            f"among questions some band fixes, the median number of right bands is "
            f"{sorted([q['n_right'] for q in wrong if q['best'] >= 0.5])[len([q for q in wrong if q['best'] >= 0.5]) // 2] if any(q['best'] >= 0.5 for q in wrong) else 0} "
            f"of {mean(col('n')):.1f}.",
            f"Position: the attention band starts in the top fifth of the page on {mean([q['rel'] <= 0.2 for q in Q]):.1%} of questions.",
            f"Agreement: the page answer and the attention-band answer agree on {mean(col('agree')):.1%} of questions; "
            f"ANLS of the attention-band answer when they agree {mean([q['a'] for q in Q if q['agree']]):.3f}, when they differ "
            f"{mean([q['a'] for q in Q if not q['agree']]):.3f} (page answer there: {mean([q['c'] for q in Q if not q['agree']]):.3f}).", "",
            "Training-free gate signals (AUROC; 0.5 = chance):", "", "| Signal | sharpening helps (band > page) | page is wrong (ANLS < 0.5) |", "|---|---|---|"]
    y1, y2 = [q["a"] > q["c"] for q in Q], [q["c"] < 0.5 for q in Q]
    Jd["auroc"] = {}
    for label, sc in (("low first-token probability", [-q["p1"] for q in Q]), ("low margin", [-q["margin"] for q in Q]),
                      ("high entropy", col("ent")), ("answers disagree (needs the second pass)", [0.0 if q["agree"] else 1.0 for q in Q])):
        u, v = auroc(sc, y1), auroc(sc, y2)
        out.append(f"| {label} | {u:.3f} | {v:.3f} |"); Jd["auroc"][label] = [u, v]
    out.append("")
    # gate frontiers
    rng = random.Random(0)
    ranks = {"random": [rng.random() for _ in Q], "confidence (low first-token probability first)": [-q["p1"] for q in Q],
             "entropy (high first)": col("ent"), "oracle gate, attention band": [q["a"] - q["c"] for q in Q]}
    Jd["frontier"] = {}
    for regime, (t140, t280, t560, tours) in TIMES[ds].items():
        T = (t140, t280, t560)
        out += [f"Gate frontier, {regime}: time per item Stock-140 {t140}, Stock-280 {t280}, Stock-560 {t560}, two passes {tours} ms. "
                f"Stock line through {S[0]:.3f} / {S[1]:.3f} / {S[2]:.3f}.", "",
                "| Gate | best margin over the stock line (ANLS) | at share sharpened | ANLS there | time there (ms) | margin when always sharpening |", "|---|---|---|---|---|---|"]
        for gname, sc in ranks.items():
            order = sorted(range(n), key=lambda i: -sc[i])
            best = None
            for step in range(0, 21):
                f = step / 20; k = round(f * n); chosen = set(order[:k])
                if gname.startswith("oracle"): chosen = {i for i in chosen if Q[i]["a"] > Q[i]["c"]}
                acc = mean([Q[i]["a"] if i in chosen else Q[i]["c"] for i in range(n)])
                t = t140 + len(chosen) / n * (tours - t140)
                m = acc - stock_line(t, T, S)
                if best is None or m > best[0]: best = (m, len(chosen) / n, acc, t)
                if step == 20: full = m
            out.append(f"| {gname} | {best[0]:+.3f} | {best[1]:.0%} | {best[2]:.3f} | {best[3]:.0f} | {full:+.3f} |")
            Jd["frontier"][f"{regime} | {gname}"] = {"margin": best[0], "share": best[1], "anls": best[2], "ms": best[3], "always": full}
        # ceilings in time terms: perfect where + perfect whether
        ch = [i for i in range(n) if Q[i]["best"] > Q[i]["c"]]
        acc = mean([max(q["best"], q["c"]) for q in Q]); t = t140 + len(ch) / n * (tours - t140)
        ch2 = [i for i in range(n) if Q[i]["coh"] > Q[i]["c"]]
        acc2 = mean([max(q["coh"], q["c"]) for q in Q]); t2 = t140 + len(ch2) / n * (tours - t140)
        out += [f"| oracle gate + best band (ceiling) | {acc - stock_line(t, T, S):+.3f} | {len(ch) / n:.0%} | {acc:.3f} | {t:.0f} | |",
                f"| oracle gate + consistent best band | {acc2 - stock_line(t2, T, S):+.3f} | {len(ch2) / n:.0%} | {acc2:.3f} | {t2:.0f} | |", ""]
    J[ds] = Jd
text = "\n".join(["Ceilings and training-free baselines from the action tables. Oracle rows use the gold answers and are upper bounds; "
                  "\"best band\" is a maximum over about ten tries and is inflated by lucky answers (see the spatially consistent row). "
                  "Times come from the latency gate and exclude CPU preprocessing.", ""] + out)
open(os.path.join(args.out, "summary.md"), "w").write(text + "\n")
json.dump(J, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
print(text)
