"""Paper P7 "look and think" summary (scripts/82; rule in notes/decisions.md, entry "2026-11-18: budget rule changed by
the user; P7 'look and think' rule written before any row"). CPU only, numpy.

Rows: P7 `zt_p1120`, `zt_p560`, `t560` (DIR/eval/preds.jsonl) next to stored P0 `t280`, `t1120` and P1 `stock{280,560,1120}_skip`,
`mt_p280`, `mt_p560`; InfographicVQA validation, 2,801 questions keyed by stream index j.
Binding CIs: paired cluster bootstrap over the 500 images (P1's image_keys.json; P1's Boot class, 2,000 resamples, seed 0);
question-level bootstrap as secondary. Rule applied mechanically:
  ACCURACY WIN  zt_p1120 - t1120 > 0 with the image-cluster CI excluding 0;
  MATCH         not a win, and the image-cluster CI lower bound of zt_p560 - t1120 is above -0.010;
  NO            neither.
Usage: python scripts/83_paper_p7_summary.py --dir outputs/results/paper_p7_lookthink
"""
import argparse, hashlib, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--p1", default="outputs/results/paper_p1/eval/preds.jsonl")
ap.add_argument("--p0", default="outputs/results/paper_p0_thinking/eval/preds.jsonl")
ap.add_argument("--keys", default="outputs/results/paper_p1/image_keys.json")
ap.add_argument("--thresholds", default="outputs/results/paper_p1/thresholds.json")
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
DS, N = "InfographicVQA", 2801
P7ROWS = ["zt_p1120", "zt_p560", "t560"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def jl(p):
    return [json.loads(l) for l in open(p)]


# ---- load
P7 = {}
dups = 0
for r in jl(os.path.join(args.dir, "eval", "preds.jsonl")):
    if "row" not in r: continue
    k = (r["row"], r["j"])
    dups += k in P7
    P7[k] = r
ROWS7 = [w for w in P7ROWS if sum(1 for k in P7 if k[0] == w) == N]
partial = {w: sum(1 for k in P7 if k[0] == w) for w in P7ROWS if w not in ROWS7}
P1 = {r["j"]: r for r in jl(args.p1) if r.get("ds") == DS and "j" in r}
P0 = {(r["budget"], r["j"]): r for r in jl(args.p0) if r.get("ds") == DS and r.get("mode") == "t"}
KEYS = {r["j"]: r for r in json.load(open(args.keys))["sets"][DS]["rows"]}
TH = json.load(open(args.thresholds))["T"]["560"]
js = np.arange(N)
for j in js:
    assert P1[j]["qid"] == KEYS[j]["qid"] == P0[(1120, j)]["qid"] == P0[(280, j)]["qid"]
    for w in ROWS7:
        assert P7[(w, j)]["qid"] == P1[j]["qid"], f"qid mismatch {w} j={j}"

A, REC = {}, {}
for w in ROWS7:
    REC[w] = [P7[(w, j)] for j in js]
    A[w] = np.array([r["anls"] for r in REC[w]], float)
for B in (280, 1120):
    REC[f"t{B}"] = [P0[(B, j)] for j in js]
    A[f"t{B}"] = np.array([r["anls"] for r in REC[f"t{B}"]], float)
for nm in ("stock280_skip", "stock560_skip", "stock1120_skip", "mt_p280", "mt_p560"):
    A[nm] = np.array([P1[j]["rows"][nm]["anls"] for j in js], float)
H560 = np.array([P1[j]["rows"]["stock560_skip"]["entropy"] for j in js])
NNEW_MT = np.array([P1[j]["rows"]["mt_p560"]["n_new"] for j in js], float)
IMG = np.array([KEYS[j]["key"] for j in js])


class Boot:
    """scripts/59 Boot verbatim: scheme q = questions with replacement; scheme c = images (clusters) with replacement."""

    def __init__(self, scheme, n, clusters=None, seed=0):
        g = np.random.default_rng(seed)
        self.scheme, self.n = scheme, n
        if scheme == "q":
            self.idx = g.integers(0, n, (args.boot, n))
        else:
            _, self.cid = np.unique(np.asarray(clusters), return_inverse=True)
            self.nc = int(self.cid.max()) + 1
            self.cnt = np.bincount(self.cid, minlength=self.nc).astype(float)
            self.idx = g.integers(0, self.nc, (args.boot, self.nc))
            self.den = self.cnt[self.idx].sum(1)

    def means(self, v):
        v = np.asarray(v, float)
        if self.scheme == "q":
            return v[self.idx].mean(1)
        return np.bincount(self.cid, weights=v, minlength=self.nc)[self.idx].sum(1) / self.den


def ci_of(point, samples):
    return [float(point), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def fmt(t):
    return "–" if t is None else f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


BOOT = {"c": Boot("c", N, IMG), "q": Boot("q", N)}
res = {"n": N, "rows_complete": ROWS7, "rows_partial": partial, "duplicate_keys": dups, "images": int(len(set(IMG))),
       "inputs": {"p7": sha(os.path.join(args.dir, "eval", "preds.jsonl")), "p1": sha(args.p1), "p0": sha(args.p0),
                  "image_keys": sha(args.keys), "thresholds": sha(args.thresholds)},
       "acc": {}, "cmp": {}, "verdict": None}
ORDER = ["zt_p1120", "zt_p560", "t560", "t280", "t1120", "stock280_skip", "stock560_skip", "stock1120_skip", "mt_p280", "mt_p560"]
for nm in ORDER:
    if nm in A:
        res["acc"][nm] = {"anls": float(A[nm].mean()), **{s: ci_of(A[nm].mean(), b.means(A[nm])) for s, b in BOOT.items()}}

CMPS = [("zt_p1120", "t1120"), ("zt_p560", "t1120"), ("zt_p560", "t560"), ("t560", "t280"), ("t1120", "t560"), ("zt_p1120", "mt_p560")]
for a, b in CMPS:
    if a in A and b in A:
        d = A[a] - A[b]
        res["cmp"][f"{a} - {b}"] = {s: ci_of(d.mean(), bt.means(d)) for s, bt in BOOT.items()}

# ---- the rule, mechanically (binding scheme c)
win_c = res["cmp"].get("zt_p1120 - t1120", {}).get("c")
match_c = res["cmp"].get("zt_p560 - t1120", {}).get("c")
WIN = bool(win_c is not None and win_c[0] > 0 and win_c[1] > 0)
MATCH = bool(not WIN and match_c is not None and match_c[1] > -0.010)
res["verdict"] = "ACCURACY WIN" if WIN else ("MATCH" if MATCH else "NO")
res["verdict_inputs"] = {"zt_p1120 - t1120 (c)": win_c, "zt_p560 - t1120 (c)": match_c,
                         "missing": [w for w in ("zt_p1120", "zt_p560") if w not in A]}
# the same read on the question-level CI (secondary, not binding)
wq = res["cmp"].get("zt_p1120 - t1120", {}).get("q"); mq = res["cmp"].get("zt_p560 - t1120", {}).get("q")
WQ = bool(wq is not None and wq[0] > 0 and wq[1] > 0)
res["verdict_question_level"] = "ACCURACY WIN" if WQ else ("MATCH" if (mq is not None and mq[1] > -0.010) else "NO")

# ---- flips t1120 -> zt rows (right = ANLS >= 0.5)
res["flips"] = {}
for w in ("zt_p1120", "zt_p560"):
    if w in A:
        r0, r1 = A["t1120"] >= 0.5, A[w] >= 0.5
        res["flips"][f"t1120 -> {w}"] = {"right_to_wrong": int((r0 & ~r1).sum()), "wrong_to_right": int((~r0 & r1).sum()),
                                         "both_right": int((r0 & r1).sum()), "both_wrong": int((~r0 & ~r1).sum())}

# ---- tokens, channels, long answers, unfinished, time
res["gen"] = {}
for w in ROWS7 + ["t280", "t1120"]:
    rs = REC[w]
    res["gen"][w] = {"mean_n_gen": float(np.mean([r["n_gen"] for r in rs])),
                     "mean_think_tokens": float(np.mean([r["think_tokens"] for r in rs])),
                     "mean_answer_tokens": float(np.mean([r["answer_tokens"] for r in rs])),
                     "no_thought_channel": int(sum(not r["think_opened"] for r in rs)),
                     "answers_over_8_words": int(sum(len(r["answer"].split()) > 8 for r in rs)),
                     "empty_answers": int(sum(r["answer"] == "" for r in rs)),
                     "unfinished": int(sum(not r["finished_thinking"] for r in rs)),
                     "hit_cap": int(sum(bool(r["hit_cap"]) for r in rs)),
                     "s_per_q_amortised": float(np.mean([r["time_s"] for r in rs])),
                     "mean_batch_size": float(np.mean([r["batch_size"] for r in rs])),
                     "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rs]))}
res["p7_meta"] = [{k: m.get(k) for k in ("git", "gpu", "torch", "transformers")} for m in
                  (r.get("meta") or r.get("meta_resume") for r in jl(os.path.join(args.dir, "eval", "preds.jsonl"))) if m]

# ---- gated ladders from stored rows: non-thinking mt_p560 if entropy560 <= T else the zt row
res["ladders"] = {}
for w in ("zt_p560", "zt_p1120"):
    if w not in A: continue
    ng = np.array([r["n_gen"] for r in REC[w]], float)
    for g in ("g25", "g50", "g75"):
        fire = H560 > TH[g]
        a = np.where(fire, A[w], A["mt_p560"])
        d = a - A["t1120"]
        res["ladders"][f"{g}_{w}"] = {"T": TH[g], "anls": float(a.mean()), "think_rate": float(fire.mean()),
                                      "mean_generated_tokens": float(np.where(fire, ng, NNEW_MT).mean()),
                                      "minus_t1120": {s: ci_of(d.mean(), bt.means(d)) for s, bt in BOOT.items()}}
# ---- oracles
orc = np.maximum(A["mt_p560"], A["t1120"])
res["oracles"] = {"max(mt_p560, t1120)": float(orc.mean()), **{w: float(A[w].mean()) for w in ("zt_p560", "zt_p1120") if w in A}}

# ---- gates and raw samples
st_p = os.path.join(args.dir, "selftest", "selftest_summary.json")
res["selftest"] = json.load(open(st_p)) if os.path.exists(st_p) else None
sm_p = os.path.join(args.dir, "smoke", "preds.jsonl")
inspect, raw = {}, []
if os.path.exists(sm_p):
    S = [r for r in jl(sm_p) if "row" in r]
    for w in ("zt_p1120", "zt_p560"):
        s20 = sorted((r for r in S if r["row"] == w), key=lambda r: r["j"])[:20]
        inspect[w] = {"n": len(s20), "thought_channel": sum(r["think_opened"] for r in s20),
                      "answer_nonempty": sum(r["answer"] != "" for r in s20), "unfinished": sum(not r["finished_thinking"] for r in s20)}
        raw += [{"row": w, "j": r["j"], "question": r["question"], "answers": r["answers"], "answer": r["answer"], "anls": r["anls"],
                 "n_gen": r["n_gen"], "raw": r["raw"]} for r in s20[:5]]
res["smoke_inspection"] = inspect
json.dump(res, open(os.path.join(args.dir, "summary.json"), "w"), indent=1)

# ---- markdown
L = ["# Paper P7 \"look and think\": zoom with thinking mode on (InfographicVQA validation)", "",
     "Rule: `notes/decisions.md`, entry \"2026-11-18: budget rule changed by the user; P7 'look and think' rule written before any row\". "
     "Thinking mode is ON for the three P7 rows by the user's decision for this run only. Greedy, 2,048 new-token cap, unfinished rows count as wrong. "
     f"n = {N} questions, {res['images']} images. Binding CI: paired image-cluster bootstrap ({args.boot} resamples); (q) = question-level, secondary.", "",
     f"**Verdict (mechanical, image-cluster CI): {res['verdict']}** (question-level read: {res['verdict_question_level']})", ""]
if partial:
    L += [f"Incomplete P7 rows (left out): {partial}", ""]
L += ["## Accuracy", "", "| Row | Source | ANLS × 100 | ANLS | 95% CI (c) | 95% CI (q) |", "|---|---|---|---|---|---|"]
SRC = {"zt_p1120": "P7", "zt_p560": "P7", "t560": "P7", "t280": "P0", "t1120": "P0"}
for nm in ORDER:
    if nm not in res["acc"]: continue
    a = res["acc"][nm]
    L.append(f"| {nm} | {SRC.get(nm, 'P1')} | {100 * a['anls']:.1f} | {a['anls']:.4f} | [{a['c'][1]:.3f}, {a['c'][2]:.3f}] | [{a['q'][1]:.3f}, {a['q'][2]:.3f}] |")
L += ["", "## Pre-written comparisons", "", "| Comparison | Δ ANLS [95% CI], image clusters (binding) | Δ [95% CI], questions |", "|---|---|---|"]
for k, v in res["cmp"].items():
    L.append(f"| {k} | {fmt(v['c'])} | {fmt(v['q'])} |")
L += ["", "## Flips (right = ANLS ≥ 0.5)", "", "| Pair | right → wrong | wrong → right | both right | both wrong |", "|---|---|---|---|---|"]
for k, v in res["flips"].items():
    L.append(f"| {k} | {v['right_to_wrong']} | {v['wrong_to_right']} | {v['both_right']} | {v['both_wrong']} |")
L += ["", "## Generation statistics", "",
      "| Row | gen tokens / q | think tokens / q | answer tokens / q | no thought channel | > 8 words | empty | unfinished | cap hit | s / q (amortised) | mean batch | prompt tokens |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for w, g in res["gen"].items():
    L.append(f"| {w} | {g['mean_n_gen']:.0f} | {g['mean_think_tokens']:.0f} | {g['mean_answer_tokens']:.1f} | {g['no_thought_channel']} | {g['answers_over_8_words']} | "
             f"{g['empty_answers']} | {g['unfinished']} | {g['hit_cap']} | {g['s_per_q_amortised']:.2f} | {g['mean_batch_size']:.1f} | {g['mean_prompt_tokens']:.0f} |")
L += ["", "P7 rows ran in batches sorted by P0's stored thinking length; P0's rows ran in stream order. Seconds per question are amortised over "
      "the batch and are not comparable across the two orderings; no batch-1 latency was taken.", "",
      "## Gated ladders (stored rows; non-thinking `mt_p560` if P1's 560 first-look entropy ≤ T, else the zt row)", "",
      "| Point | T | ANLS | think rate | mean generated tokens | − t1120 (c) | − t1120 (q) |", "|---|---|---|---|---|---|---|"]
for k, v in res["ladders"].items():
    L.append(f"| {k} | {v['T']:.4f} | {v['anls']:.4f} | {100 * v['think_rate']:.1f}% | {v['mean_generated_tokens']:.0f} | {fmt(v['minus_t1120']['c'])} | {fmt(v['minus_t1120']['q'])} |")
L += ["", "## Best-of-two oracle", "", "| | ANLS |", "|---|---|"] + [f"| {k} | {v:.4f} |" for k, v in res["oracles"].items()]
L += ["", "## Gates", "", "```", json.dumps(res["selftest"], indent=1), "```", "", "Smoke inspection (first 20 smoke questions per zt row):", "", "```",
      json.dumps(inspect, indent=1), "```", "", "## Inputs (sha256)", "", "```", json.dumps(res["inputs"], indent=1), "```", "",
      "## Appendix: 10 raw zt outputs (smoke, first 5 questions per zt row)", ""]
for r in raw:
    txt = r["raw"] if len(r["raw"]) <= 2500 else r["raw"][:2500] + " […truncated]"
    L += [f"**{r['row']} j={r['j']}** Q: {r['question']} | gold {r['answers']} | parsed `{r['answer']}` | ANLS {r['anls']:.2f} | {r['n_gen']} tokens", "", "```", txt, "```", ""]
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(L))
print(f"VERDICT {res['verdict']} | " + "; ".join(f"{k}: {fmt(v['c'])}" for k, v in res["cmp"].items()))
