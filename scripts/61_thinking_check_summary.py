"""Summary of the P0 thinking-mode reference check (scripts/60; rule in notes/decisions.md, 2026-11-17
16:00 UTC and 16:15 UTC). Standard library only.

Stage 1: the 500 + 500 subset (InfographicVQA j % 5 == 0, first 500; DocVQA j % 10 == 0, first 500).
Stage 2 (if rows exist): thinking rows on every InfographicVQA validation question; non-thinking full-set
rows from paper P1's eval file (stock{B}_skip, read-only), else the subset's own n rows.
  python scripts/61_thinking_check_summary.py --dir outputs/results/paper_p0_thinking [--p1 FILE]
"""
import argparse, json, os, random

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--preds", default=None, help="default DIR/eval/preds.jsonl")
ap.add_argument("--stored", default="outputs/results/prefill_zoom_v2/test/preds.jsonl")
ap.add_argument("--p1", default="outputs/results/paper_p1/eval/preds.jsonl")
ap.add_argument("--info-total", type=int, default=2801)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
REPORT = {280: 54.8, 1120: 70.0}
SUBSET_N = {"InfographicVQA": 500, "DocVQA": 500}
STRIDE = {"InfographicVQA": 5, "DocVQA": 10}
BUDGETS = (280, 1120)

rows, metas = [], []
for line in open(args.preds or os.path.join(args.dir, "eval/preds.jsonl")):
    r = json.loads(line)
    if "mode" in r and "j" in r:
        rows.append(r)
    else:
        metas.append(r)
R = {}
for r in rows:
    R[(r["ds"], r["j"], r["budget"], r["mode"])] = r          # later duplicates (none expected) win
dups = len(rows) - len(R)


def subset_js(ds):
    js = sorted({j for (d, j, _, _) in R if d == ds and j % STRIDE[ds] == 0})
    return js[:SUBSET_N[ds]]


def mean(v):
    return sum(v) / len(v) if v else None


def boot_ci(a, b, n=args.boot, seed=0):
    """paired bootstrap of mean(a) - mean(b); a, b aligned lists."""
    d = [x - y for x, y in zip(a, b)]
    if not d: return None
    rng, N = random.Random(seed), len(d)
    ms = sorted(sum(d[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return {"diff": sum(d) / N, "lo": ms[int(0.025 * n)], "hi": ms[int(0.975 * n) - 1], "n": N}


def verdict(t, nn):
    """t, nn: {B: ANLS x 100}. Rule of 2026-11-17 16:00 UTC (InfographicVQA)."""
    if any(t.get(B) is None or nn.get(B) is None for B in BUDGETS):
        return "INCOMPLETE", {}
    d = {B: {"t": t[B], "n": nn[B], "report": REPORT[B], "abs_dev": abs(t[B] - REPORT[B]),
             "gap": REPORT[B] - nn[B], "closed": t[B] - nn[B],
             "closed_frac": (t[B] - nn[B]) / (REPORT[B] - nn[B]) if REPORT[B] != nn[B] else None} for B in BUDGETS}
    if all(d[B]["abs_dev"] <= 3.5 for B in BUDGETS):
        return "REPRODUCED", d
    if all(d[B]["closed"] >= 0.5 * d[B]["gap"] for B in BUDGETS):
        return "PARTLY", d
    return "NOT REPRODUCED", d


def stats(sel):
    if not sel: return None
    return {"n": len(sel), "anls": mean([r["anls"] for r in sel]), "anls_x100": 100 * mean([r["anls"] for r in sel]),
            "unfinished": sum(not r["finished_thinking"] for r in sel), "hit_cap": sum(r["hit_cap"] for r in sel),
            "think_opened": sum(r["think_opened"] for r in sel),
            "mean_gen_tokens": mean([r["n_gen"] for r in sel]), "mean_think_tokens": mean([r["think_tokens"] for r in sel]),
            "mean_answer_tokens": mean([r["answer_tokens"] for r in sel]), "mean_s_per_q": mean([r["time_s"] for r in sel]),
            "mean_batch_steps": mean([r["batch_steps"] for r in sel]),
            "empty_answer_finished": sum(r["finished_thinking"] and not r["answer"] for r in sel),
            "long_answer_gt8_words": sum(len(r["answer"].split()) > 8 for r in sel),
            "anls_if_parsed_x100": 100 * mean([r["anls_if_parsed"] for r in sel])}


out = {"dups": dups, "rows": len(R), "report": REPORT, "meta": metas[0].get("meta") if metas else None}
# ------------------------------------------------------------------ stage 1
st1 = {"cells": {}, "paired": {}, "repro": {}}
stored = {}
if os.path.exists(args.stored):
    stored = {(r["ds"], r["qid"]): r for r in map(json.loads, open(args.stored)) if "qid" in r}
for ds in ("InfographicVQA", "DocVQA"):
    js = subset_js(ds)
    for B in BUDGETS:
        for m in ("n", "t"):
            st = stats([R[(ds, j, B, m)] for j in js if (ds, j, B, m) in R])
            if st: st1["cells"][f"{ds}/{m}{B}"] = st
        pj = [j for j in js if (ds, j, B, "n") in R and (ds, j, B, "t") in R]
        if pj:
            st1["paired"][f"{ds}/{B}"] = boot_ci([R[(ds, j, B, "t")]["anls"] for j in pj], [R[(ds, j, B, "n")]["anls"] for j in pj])
        nj = [j for j in js if (ds, j, B, "n") in R]
        if nj and stored:
            ours = [R[(ds, j, B, "n")] for j in nj]
            ref = [stored.get((ds, r["qid"]), {}).get("rows", {}).get(f"stock{B}_gen") for r in ours]
            pairs = [(o, s) for o, s in zip(ours, ref) if s is not None]
            st1["repro"][f"{ds}/{B}"] = {"n": len(pairs), "pred_eq": sum(o["answer"] == s["pred"] for o, s in pairs),
                                        "ours_x100": 100 * mean([o["anls"] for o, _ in pairs]),
                                        "stored_x100": 100 * mean([s["anls"] for _, s in pairs]),
                                        "diffs": [{"qid": o["qid"], "ours": o["answer"], "stored": s["pred"]}
                                                  for o, s in pairs if o["answer"] != s["pred"]][:30]}
c = st1["cells"]
v1, d1 = verdict({B: c.get(f"InfographicVQA/t{B}", {}).get("anls_x100") for B in BUDGETS},
                 {B: c.get(f"InfographicVQA/n{B}", {}).get("anls_x100") for B in BUDGETS})
st1["verdict"], st1["verdict_detail"] = v1, d1
out["stage1"] = st1

# ------------------------------------------------------------------ stage 2
info_t = {B: {j: R[("InfographicVQA", j, B, "t")] for (d, j, b, m) in R if d == "InfographicVQA" and b == B and m == "t"} for B in BUDGETS}
st2 = None
if any(len(info_t[B]) > SUBSET_N["InfographicVQA"] for B in BUDGETS):
    st2 = {"cells": {}, "paired": {}}
    p1 = {}
    if os.path.exists(args.p1):
        for line in open(args.p1):
            r = json.loads(line)
            if r.get("ds") == "InfographicVQA" and "j" in r and "rows" in r:
                p1[r["j"]] = r
    p1_complete = {B: sum(f"stock{B}_skip" in r["rows"] for r in p1.values()) for B in BUDGETS}
    st2["p1_rows"] = p1_complete
    st2["p1_complete"] = all(p1_complete[B] >= args.info_total for B in BUDGETS)
    for B in BUDGETS:
        st2["cells"][f"InfographicVQA/t{B}"] = stats(list(info_t[B].values()))
        st2["cells"][f"InfographicVQA/t{B}"]["complete"] = len(info_t[B]) >= args.info_total
        pj = sorted(j for j in info_t[B] if j in p1 and f"stock{B}_skip" in p1[j]["rows"])
        if pj:
            a = [info_t[B][j]["anls"] for j in pj]; b = [p1[j]["rows"][f"stock{B}_skip"]["anls"] for j in pj]
            st2["paired"][f"InfographicVQA/{B}_vs_p1skip"] = boot_ci(a, b)
            st2["cells"][f"InfographicVQA/p1skip{B}"] = {"n": len(pj), "anls_x100": 100 * mean(b)}
            qid_ok = sum(p1[j]["qid"] == info_t[B][j]["qid"] for j in pj)
            st2["cells"][f"InfographicVQA/p1skip{B}"]["qid_match"] = qid_ok
        # consistency of P1's skip rows with our n rows on the subset
        js = subset_js("InfographicVQA")
        sj = [j for j in js if ("InfographicVQA", j, B, "n") in R and j in p1 and f"stock{B}_skip" in p1[j]["rows"]]
        st2[f"subset_n_vs_p1skip_{B}"] = {"n": len(sj), "pred_eq": sum(R[("InfographicVQA", j, B, "n")]["answer"] == p1[j]["rows"][f"stock{B}_skip"]["pred"] for j in sj)}
    tfull = {B: st2["cells"][f"InfographicVQA/t{B}"]["anls_x100"] for B in BUDGETS}
    if st2["p1_complete"]:
        nref = {B: st2["cells"][f"InfographicVQA/p1skip{B}"]["anls_x100"] for B in BUDGETS}
        st2["n_reference"] = "P1 stock{B}_skip, full set"
    else:
        nref = {B: c.get(f"InfographicVQA/n{B}", {}).get("anls_x100") for B in BUDGETS}
        st2["n_reference"] = "P1 file incomplete: our 500-subset non-thinking rows"
    st2["verdict"], st2["verdict_detail"] = verdict(tfull, nref)
    st2["complete"] = all(len(info_t[B]) >= args.info_total for B in BUDGETS)
out["stage2"] = st2

# ------------------------------------------------------------------ appendix: raw thinking outputs
app = {}
for ds in ("InfographicVQA", "DocVQA"):
    js = subset_js(ds)
    sel = [R[(ds, j, B, "t")] for B in BUDGETS for j in js[:5] if (ds, j, B, "t") in R]
    app[ds] = [{k: r[k] for k in ("qid", "j", "budget", "question", "answers", "answer", "anls", "finished_thinking", "n_gen", "raw")} for r in sel]
out["appendix"] = app
json.dump(out, open(os.path.join(args.dir, "summary.json"), "w"), indent=1)


# ------------------------------------------------------------------ markdown
def f(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


L = ["# P0 thinking-mode reference check: summary", "",
     "Rule: notes/decisions.md 2026-11-17 16:00 UTC (stage 2: 16:15 UTC). Stock E4B, greedy `generate`, ANLS x 100.",
     f"Stage 1 verdict (InfographicVQA, 500 subset): **{v1}**" + (f"; stage 2 verdict (full set): **{st2['verdict']}**" if st2 else ""), "",
     "## Stage 1: mode x budget x dataset", "",
     "| Dataset | Budget | Report (thinking) | Non-thinking (ours) | Thinking (ours) | Thinking - non-thinking [95% CI] | n | Unfinished (t) | Hit cap (t) | Tokens/q n / t (think + answer) | s/q n / t |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for ds in ("InfographicVQA", "DocVQA"):
    for B in BUDGETS:
        n_, t_, p_ = c.get(f"{ds}/n{B}"), c.get(f"{ds}/t{B}"), st1["paired"].get(f"{ds}/{B}")
        rep = f(REPORT[B]) if ds == "InfographicVQA" else "-"
        ci = f"{100 * p_['diff']:+.1f} [{100 * p_['lo']:+.1f}, {100 * p_['hi']:+.1f}]" if p_ else "-"
        tok = (f"{f(n_['mean_gen_tokens'])} / " if n_ else "- / ") + (f"{f(t_['mean_gen_tokens'], 0)} ({f(t_['mean_think_tokens'], 0)} + {f(t_['mean_answer_tokens'], 0)})" if t_ else "-")
        sq = (f"{f(n_['mean_s_per_q'], 3)} / " if n_ else "- / ") + (f(t_["mean_s_per_q"], 2) if t_ else "-")
        L.append(f"| {ds} | {B} | {rep} | {f(n_ and n_['anls_x100'])} | {f(t_ and t_['anls_x100'])} | {ci} | "
                 f"{(n_ or {}).get('n', '-')} / {(t_ or {}).get('n', '-')} | {(t_ or {}).get('unfinished', '-')} | {(t_ or {}).get('hit_cap', '-')} | {tok} | {sq} |")
L += ["", "Time per question = batch wall time / batch size (batched greedy generate, left padding).", "",
      "Verdict detail (InfographicVQA): " + json.dumps({str(k): {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in d1.items()}), "",
      "## Reproduction of the stored non-thinking rows (`stock{B}_gen`, prefill_zoom_v2 test file)", "",
      "| Set / budget | n | identical answers | ours | stored |", "|---|---|---|---|---|"]
for k, v in st1["repro"].items():
    L.append(f"| {k} | {v['n']} | {v['pred_eq']} | {f(v['ours_x100'], 2)} | {f(v['stored_x100'], 2)} |")
L += ["", "## Diagnostics of the thinking rows (parsing)", "", "| Cell | think channel opened | empty answer though finished | answer > 8 words | ANLS if unfinished rows were scored on their parsed content |", "|---|---|---|---|---|"]
for k, v in c.items():
    if "/t" in k:
        L.append(f"| {k} | {v['think_opened']} / {v['n']} | {v['empty_answer_finished']} | {v['long_answer_gt8_words']} | {f(v['anls_if_parsed_x100'])} |")
if st2:
    L += ["", "## Stage 2: thinking on the full InfographicVQA validation set", "",
          f"Non-thinking reference: {st2['n_reference']} (P1 rows found: {st2['p1_rows']}).", "",
          "| Budget | Report | Thinking (full) | n | complete | Unfinished | P1 stock_skip (paired rows) | Thinking - P1 skip [95% CI] | s/q (t) |", "|---|---|---|---|---|---|---|---|---|"]
    for B in BUDGETS:
        t_, p_, q_ = st2["cells"][f"InfographicVQA/t{B}"], st2["cells"].get(f"InfographicVQA/p1skip{B}"), st2["paired"].get(f"InfographicVQA/{B}_vs_p1skip")
        ci = f"{100 * q_['diff']:+.1f} [{100 * q_['lo']:+.1f}, {100 * q_['hi']:+.1f}]" if q_ else "-"
        L.append(f"| {B} | {f(REPORT[B])} | {f(t_['anls_x100'])} | {t_['n']} | {t_['complete']} | {t_['unfinished']} | "
                 f"{f(p_ and p_['anls_x100'])} ({(p_ or {}).get('n', '-')}) | {ci} | {f(t_['mean_s_per_q'], 2)} |")
    L += ["", "Stage 2 verdict detail: " + json.dumps({str(k): {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in st2["verdict_detail"].items()}),
          "", "Subset consistency, our n rows vs P1 skip rows (identical answers): " + json.dumps({B: st2[f"subset_n_vs_p1skip_{B}"] for B in BUDGETS})]
L += ["", "## Appendix: raw thinking outputs (first 5 subset questions per budget and dataset)", ""]
for ds, lst in app.items():
    L.append(f"### {ds}")
    for r in lst:
        L += ["", f"**{ds} j={r['j']} qid={r['qid']} budget={r['budget']}**: {r['question']!r}; gold {r['answers']}; parsed answer {r['answer']!r}; "
              f"ANLS {r['anls']:.2f}; finished {r['finished_thinking']}; {r['n_gen']} tokens", "", "```text", r["raw"], "```"]
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(L) + "\n")
print(f"stage 1 verdict: {v1}" + (f"; stage 2 verdict: {st2['verdict']} (complete {st2['complete']})" if st2 else ""))
print("\n".join(L[:30]))
