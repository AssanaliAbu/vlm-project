"""Paper P6 summary and submission files (scripts/76; rule in notes/decisions.md, the P6 entries of 2026-11-18). CPU only.
  --stage sample    the seeded uniform timing sample of TEST questions -> DIR/timing_sample.json
                    (np.random.default_rng(20261118); per set in order InfographicVQA, DocVQA: rng.permutation(N)[:300])
  --stage final     DIR/eval/raw.jsonl (+ DIR/ids/test_ids.json, DIR/timing_a/raw.jsonl if present) ->
                    DIR/eval/preds.jsonl (one line per question, set and row), DIR/submit/{docvqa,infovqa}_{row}.json
                    (RRC format: JSON array of {"questionId": int, "answer": str}, every test question), each file
                    validated (valid JSON, root array, count and id set equal to the test set, ids int, answers str),
                    DIR/summary.md / summary.json (zoom rates, tokens, times measured or composed, answer sanity, row
                    agreement, empty server-score column)
  --stage validate  re-validate the submit files only (prints sha256)
Gated rows: answer = mt_p560 answer iff entropy560 > T else the stock560_skip answer; T from P1's thresholds.json (B = 560).
Usage: python scripts/77_paper_p6_summary.py --stage final --dir outputs/results/paper_p6_test
"""
import argparse, hashlib, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["sample", "final", "validate"])
ap.add_argument("--dir", required=True)
ap.add_argument("--thresholds", default="outputs/results/paper_p1/thresholds.json")
ap.add_argument("--thresholds-sha", default="90b2d899a97f6327c2f88c53c2c14a2e91927b7e6fb73aa776dce36ff6e46521")
ap.add_argument("--p1-timing", default="outputs/results/paper_p1/timing_a/raw.jsonl")
ap.add_argument("--example", default="notes/samples/docvqa_task1_example.json")
args = ap.parse_args()
SETS = ["InfographicVQA", "DocVQA"]
NTEST = {"InfographicVQA": 3288, "DocVQA": 5188}
FILE = {"InfographicVQA": "infovqa", "DocVQA": "docvqa"}
SEED_SAMPLE = 20261118
ROWS_ALL = ["stock280_skip", "stock560_skip", "stock1120_skip", "g25_p560", "g50_p560", "g75_p560", "g100_p560"]
GATED = ["g25_p560", "g50_p560", "g75_p560"]
P1_CARD = "NVIDIA RTX PRO 4500 Blackwell Server Edition"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load(p, key):
    return [r for r in map(json.loads, open(p)) if key in r] if os.path.exists(p) else []


# ======================================================================================= sample
if args.stage == "sample":
    rng = np.random.default_rng(SEED_SAMPLE)
    out = {"seed": SEED_SAMPLE, "procedure": "np.random.default_rng(seed); per set in order InfographicVQA, DocVQA: "
           "rng.permutation(N)[:300] (stream indices j of the full TEST split, lmms-lab/DocVQA rev 539088ef)",
           "N": NTEST, "j": {d: [int(v) for v in rng.permutation(NTEST[d])[:300]] for d in SETS}}
    p = os.path.join(args.dir, "timing_sample.json")
    os.makedirs(args.dir, exist_ok=True)
    json.dump(out, open(p, "w"), indent=0)
    print(p, sha(p))
    raise SystemExit(0)

IDSF = os.path.join(args.dir, "ids", "test_ids.json")
IDS = json.load(open(IDSF))["sets"]
QIDS = {d: [int(r["qid"]) for r in IDS[d]] for d in SETS}
assert all(len(QIDS[d]) == NTEST[d] == len(set(QIDS[d])) for d in SETS)
EX_IDS = {int(r["questionId"]) for r in json.load(open(args.example))}
assert set(QIDS["DocVQA"]) == EX_IDS, "DocVQA test ids differ from the RRC example file"
SUB = os.path.join(args.dir, "submit")


def validate(path, d):
    raw = open(path, "rb").read()
    obj = json.loads(raw.decode("utf-8"))
    chk = {"json": True, "root_array": isinstance(obj, list)}
    chk["count"] = len(obj) if chk["root_array"] else None
    chk["count_ok"] = chk["count"] == NTEST[d]
    chk["entries_two_keys"] = chk["root_array"] and all(isinstance(e, dict) and set(e) == {"questionId", "answer"} for e in obj)
    chk["ids_int"] = chk["entries_two_keys"] and all(type(e["questionId"]) is int for e in obj)
    chk["answers_str"] = chk["entries_two_keys"] and all(isinstance(e["answer"], str) for e in obj)
    chk["ids_equal_test_set"] = chk["ids_int"] and len({e["questionId"] for e in obj}) == len(obj) and {e["questionId"] for e in obj} == set(QIDS[d])
    if d == "DocVQA":
        chk["ids_equal_example_file"] = chk["ids_int"] and {e["questionId"] for e in obj} == EX_IDS
    chk["empty_answers"] = sum(e["answer"] == "" for e in obj) if chk["answers_str"] else None
    chk["ok"] = all(v for k, v in chk.items() if k not in ("count", "empty_answers"))
    chk["sha256"] = hashlib.sha256(raw).hexdigest()
    chk["bytes"] = len(raw)
    return chk


if args.stage == "validate":
    for d in SETS:
        for nm in ROWS_ALL:
            p = os.path.join(SUB, f"{FILE[d]}_{nm}.json")
            if os.path.exists(p):
                c = validate(p, d)
                print(f"{'OK  ' if c['ok'] else 'FAIL'} {c['sha256']} {os.path.abspath(p)} n={c['count']} empty={c['empty_answers']}")
    raise SystemExit(0)

# ======================================================================================= final
TH = json.load(open(args.thresholds))
assert sha(args.thresholds) == args.thresholds_sha
T560 = {g: float(v) for g, v in TH["T"]["560"].items()}
assert {g: round(v, 4) for g, v in T560.items()} == {"g25": 0.5930, "g50": 0.0897, "g75": 0.0047}
RAWF = os.path.join(args.dir, "eval", "raw.jsonl")
R = {(r["ds"], r["j"]): r for r in load(RAWF, "j")}
metas = [json.loads(l)["meta"] for l in open(RAWF) if l.startswith('{"meta"')]
has280 = all("stock280_skip" in r["rows"] for r in R.values())
ROWS = ROWS_ALL if has280 else [r for r in ROWS_ALL if r != "stock280_skip"]
res = {"thresholds_sha256": sha(args.thresholds), "T560": T560, "ids_sha256": sha(IDSF),
       "eval_meta": [{k: m.get(k) for k in ("git", "gpu", "torch", "transformers", "torch_threads", "dataset")} for m in metas],
       "rows": ROWS, "sets": {}, "submit": {}, "timing": {}}
ids_rep = os.path.join(args.dir, "ids", "ids_report.json")
res["ids_report"] = json.load(open(ids_rep)) if os.path.exists(ids_rep) else None
sm = os.path.join(args.dir, "smoke", "smoke_summary.json")
res["smoke"] = {k: v for k, v in json.load(open(sm)).items()} if os.path.exists(sm) else None


def answer_of(r, nm):
    """(answer, zoom flag, n_new) of a row; gated rows from the stored entropy and P1's B = 560 thresholds."""
    ro = r["rows"]
    if nm == "g100_p560":
        return ro["mt_p560"]["pred"], True, ro["mt_p560"]["n_new"]
    if nm in GATED:
        z = r["entropy560"] > T560[nm.split("_")[0]]
        assert z == r["gate560"][nm.split("_")[0]], "stored gate decision differs from the recomputed one"
        v = ro["mt_p560"] if z else ro["stock560_skip"]
        return v["pred"], bool(z), v["n_new"]
    return ro[nm]["pred"], None, ro[nm]["n_new"]


os.makedirs(SUB, exist_ok=True)
flat = open(os.path.join(args.dir, "eval", "preds.jsonl"), "w")
A, Z, NN, TOK = {}, {}, {}, {}
for d in SETS:
    rows = [R[(d, j)] for j in range(NTEST[d]) if (d, j) in R]
    assert len(rows) == NTEST[d], f"{d}: {len(rows)} eval rows, expected {NTEST[d]}"
    assert [int(r["qid"]) for r in rows] == QIDS[d], f"{d}: eval qids differ from the ids file (order)"
    for nm in ROWS:
        out = []
        for r in rows:
            a, z, nn = answer_of(r, nm)
            assert isinstance(a, str)
            out.append({"questionId": int(r["qid"]), "answer": a})
            A.setdefault((d, nm), []).append(a); Z.setdefault((d, nm), []).append(z); NN.setdefault((d, nm), []).append(nn)
            ro = r["rows"]
            if nm.startswith("stock"):
                tk = ro[nm]["page_tokens"]
            else:
                tk = ro["mt_p560"]["tokens"] if z else ro["stock560_skip"]["page_tokens"]
            TOK.setdefault((d, nm), []).append(tk)
            flat.write(json.dumps({"qid": r["qid"], "set": d, "j": r["j"], "row": nm, "answer": a, "entropy560": r["entropy560"],
                                   "zoom": z, "gate560": r["gate560"], "band_start": ro["stock560_skip"]["band_start"],
                                   "band_rows": ro["stock560_skip"]["band_rows"], "n_new": nn, "tokens": tk}) + "\n")
        p = os.path.join(SUB, f"{FILE[d]}_{nm}.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        res["submit"][f"{FILE[d]}_{nm}"] = {"path": os.path.abspath(p), **validate(p, d)}
flat.close()

# ---- per set: zoom rates, tokens, answer sanity, agreement
for d in SETS:
    S = {"n": NTEST[d], "zoom_rate": {}, "tokens_mean": {}, "sanity": {}, "differs_from": {}}
    for nm in ROWS:
        a = A[(d, nm)]
        z = Z[(d, nm)]
        if z[0] is not None:
            S["zoom_rate"][nm] = float(np.mean(z))
        S["tokens_mean"][nm] = float(np.mean(TOK[(d, nm)]))
        S["sanity"][nm] = {"empty": sum(x.strip() == "" for x in a), "over_8_words": sum(len(x.split()) > 8 for x in a),
                           "hit_32_tokens": sum(n >= 32 for n in NN[(d, nm)]), "mean_words": float(np.mean([len(x.split()) for x in a]))}
        S["differs_from"][nm] = {ref: float(np.mean([x != y for x, y in zip(a, A[(d, ref)])]))
                                 for ref in ("stock560_skip", "stock1120_skip", "g100_p560") if ref != nm}
    res["sets"][d] = S


# ---- times: measured on test (device a = P1's card type) or composed from P1's device-a rows at the test zoom rate
def timing_means(path):
    rows = load(path, "setting")
    m = [json.loads(l)["meta"] for l in open(path) if l.startswith('{"meta"')] if os.path.exists(path) else []
    T = {}
    for t in rows:
        T.setdefault((t["ds"], t["j"]), {})[t["setting"]] = t
    return T, m


def bracket(t, t280, t560, t1120):
    if t280 is not None and t <= t560:
        w = (t - t280) / (t560 - t280)
        return ("clamped: Stock-280", None) if w <= 0 else ("Stock-280 / Stock-560", float(w))
    w = (t - t560) / (t1120 - t560)
    return ("clamped: Stock-560", None) if w <= 0 else (("clamped: Stock-1120", None) if w >= 1 else ("Stock-560 / Stock-1120", float(w)))


P1T, P1M = timing_means(args.p1_timing)
assert P1M and P1M[0]["gpu"] == P1_CARD
TT, TM = timing_means(os.path.join(args.dir, "timing_a", "raw.jsonl"))
measured = bool(TT) and TM[0]["gpu"] == P1_CARD
res["timing"]["source"] = ("measured on the test sample, device a (" + TM[0]["gpu"] + ")") if measured else \
    "composed from P1's device-a validation row times (RTX PRO 4500 Blackwell Server Edition) at the realised test zoom rate"
for d in SETS:
    e = {}
    base = ["stock280", "stock560", "stock1120", "mt_p560"]
    p1keys = [k for k, v in P1T.items() if k[0] == d and all(s in v for s in base)]
    p1 = {s: float(np.mean([P1T[k][s]["ms"]["total"] for k in p1keys])) for s in base}
    e["p1_device_a_ms"] = {**p1, "timed": len(p1keys)}
    pos = {r["j"]: r for r in (R[(d, j)] for j in range(NTEST[d]))}
    if measured:
        tb = [s for s in base if s != "stock280" or has280]
        keys = sorted(k for k, v in TT.items() if k[0] == d and all(s in v for s in tb))
        ms = {s: np.array([TT[k][s]["ms"]["total"] for k in keys]) for s in tb}
        e["test_ms"] = {s: float(v.mean()) for s, v in ms.items()}
        e["test_timed"] = len(keys)
        e["test_stage_ms"] = {s: {sg: float(np.mean([TT[k][s]["ms"][sg] for k in keys])) for sg in TT[keys[0]][s]["ms"]} for s in tb}
        fire = {g: np.array([pos[k[1]]["gate560"][g.split("_")[0]] for k in keys]) for g in GATED}
        e["test_composed_per_question_ms"] = {g: float(np.where(fire[g], ms["mt_p560"], ms["stock560"]).mean()) for g in GATED}
        e["zoom_rate_timed"] = {g: float(fire[g].mean()) for g in GATED}
        if keys and all("g50r_p560" in TT[k] for k in keys):
            v = np.array([TT[k]["g50r_p560"]["ms"]["total"] for k in keys])
            comp = np.where(fire["g50_p560"], ms["mt_p560"], ms["stock560"])
            real_z = np.array([TT[k]["g50r_p560"]["zoom"] for k in keys], bool)
            e["g50_real"] = {"real_ms": float(v.mean()), "composed_ms": float(comp.mean()), "ratio": float(v.mean() / comp.mean()),
                             "within_3pct": bool(abs(v.mean() / comp.mean() - 1) <= 0.03), "gate_agree_with_eval": int((real_z == fire["g50_p560"]).sum()), "n": len(keys)}
        ref = e["test_ms"]
    else:
        ref = p1
    t280 = ref.get("stock280")
    row_t = {"stock280_skip": t280, "stock560_skip": ref["stock560"], "stock1120_skip": ref["stock1120"], "g100_p560": ref["mt_p560"]}
    for g in GATED:
        zr = res["sets"][d]["zoom_rate"][g]
        row_t[g] = float((1 - zr) * ref["stock560"] + zr * ref["mt_p560"])
    e["row_ms"] = {nm: row_t[nm] for nm in ROWS}
    e["row_ms_rule"] = "stock / g100: mean row time; g25-g75: (1 - test zoom rate) x Stock-560 + test zoom rate x mt_p560"
    e["pct1120"] = {nm: float(row_t[nm] / ref["stock1120"]) for nm in ROWS}
    e["stock_line"] = {}
    for nm in ROWS:
        if nm.startswith("stock"): continue
        b, w = bracket(row_t[nm], t280 if t280 is not None else p1["stock280"], ref["stock560"], ref["stock1120"])
        e["stock_line"][nm] = {"bracket": b, "weight_of_upper": w}
    res["timing"][d] = e

# ---- markdown
srcs = sorted({m["gpu"] for m in metas})
L = ["# Paper P6: hidden-test submission files (DocVQA Task 1, InfographicVQA Task 3): summary", "",
     f"Eval code {sorted({m['git'] for m in metas})}, GPU {srcs}; dataset lmms-lab/DocVQA rev 539088ef, split test; "
     f"thresholds `{args.thresholds}` sha256 `{res['thresholds_sha256']}`, B = 560, zoom iff entropy > T: {T560}.",
     f"Rows: {', '.join(ROWS)}. Non-thinking, greedy, 32 new tokens. Scores come from the RRC server only (no gold answers on test, no CIs).",
     f"Time source: **{res['timing']['source']}**.", ""]
if res["ids_report"]:
    ir = res["ids_report"]["sets"]
    L += ["## Test id checks (before any test row)", "",
          f"- DocVQA test: {ir['DocVQA']['questions']} questions, {ir['DocVQA']['distinct_qids']} distinct ids, id set equal to the RRC Task 1 example file: "
          f"**{ir['DocVQA'].get('equal_to_example_id_set')}**; images {ir['DocVQA']['images_md5']} (md5 of stored bytes), {ir['DocVQA']['images_key']} (ucsf doc|page).",
          f"- InfographicVQA test: {ir['InfographicVQA']['questions']} questions, {ir['InfographicVQA']['distinct_qids']} distinct ids; images "
          f"{ir['InfographicVQA']['images_md5']} (md5 of stored bytes), {ir['InfographicVQA']['images_key']} (image_url).", ""]
if res["smoke"]:
    s = res["smoke"]
    L += ["## Smoke gate (first 50 + 50 validation questions against P1's stored rows)", "",
          f"GPU {s['gpu']}; criterion: {s['criterion']}; exact: {s['exact']}; passed: **{s['passed']}**.", "",
          "| set | row | answers equal | first token equal | entropy equal (max abs diff) | band equal |", "|---|---|---|---|---|---|"]
    for d, e in s["per_set"].items():
        for nm, c in e.items():
            if not isinstance(c, dict) or "pred_eq" not in c: continue
            L.append(f"| {d} | {nm} | {c['pred_eq']} / {e['n']} | {c['first_tok_eq']} / {e['n']} | "
                     f"{str(c['entropy_eq']) + ' / ' + str(e['n']) + ' (' + format(c['entropy_absdiff_max'], '.2e') + ')' if 'entropy_eq' in c else '–'} | "
                     f"{str(c['band_eq']) + ' / ' + str(e['n']) if 'band_eq' in c else '–'} |")
        L.append(f"| {d} | gate560 decisions equal | " + ", ".join(f"{g} {v} / {e['n']}" for g, v in e["gate560_eq"].items()) + " | | | |")
    L.append("")
for d in SETS:
    S, e = res["sets"][d], res["timing"][d]
    L += [f"## {d} test (n = {S['n']})", "",
          "| Row | zoom rate | mean tokens | time ms | % Stock-1120 | stock line for this row (weight of upper) | empty | > 8 words | 32-token cap | ≠ Stock-560 | ≠ Stock-1120 | server score |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for nm in ROWS:
        sl = e["stock_line"].get(nm)
        sls = "–" if sl is None else (sl["bracket"] + ("" if sl["weight_of_upper"] is None else f", w {sl['weight_of_upper']:.3f}"))
        zr = S["zoom_rate"].get(nm)
        df = S["differs_from"][nm]
        L.append(f"| {nm} | {'–' if zr is None else f'{zr:.3f}'} | {S['tokens_mean'][nm]:.0f} | {e['row_ms'][nm]:.1f} | {100 * e['pct1120'][nm]:.1f}% | {sls} | "
                 f"{S['sanity'][nm]['empty']} | {S['sanity'][nm]['over_8_words']} | {S['sanity'][nm]['hit_32_tokens']} | "
                 f"{'–' if nm == 'stock560_skip' else format(100 * df['stock560_skip'], '.1f') + '%'} | {'–' if nm == 'stock1120_skip' else format(100 * df['stock1120_skip'], '.1f') + '%'} |  |")
    L += ["", f"Time rule: {e['row_ms_rule']}. P1 device-a validation means (ms, {e['p1_device_a_ms']['timed']} questions): "
          + ", ".join(f"{k} {v:.1f}" for k, v in e["p1_device_a_ms"].items() if k != "timed") + "."]
    if "test_ms" in e:
        L += [f"Measured on {e['test_timed']} test questions (ms): " + ", ".join(f"{k} {v:.1f}" for k, v in e["test_ms"].items())
              + "; per-question composition with the eval gate decisions on the timed questions: " + ", ".join(f"{k} {v:.1f}" for k, v in e["test_composed_per_question_ms"].items())
              + "; zoom rate on the timed questions: " + ", ".join(f"{k} {v:.3f}" for k, v in e["zoom_rate_timed"].items()) + "."]
        if "g50_real" in e:
            L.append("Real execution of g50_p560: " + json.dumps(e["g50_real"]))
        L.append("Stages (ms): " + json.dumps({s: {k: round(v, 1) for k, v in x.items()} for s, x in e["test_stage_ms"].items()}))
    L += ["", "Stock line for a gated row once server scores exist: (1 − w) × score(lower stock row) + w × score(upper stock row), w as in the table.", ""]
L += ["## Submission files", "", "| file | n | ids = test set | answers str | empty answers | sha256 | ok |", "|---|---|---|---|---|---|---|"]
for k, c in res["submit"].items():
    L.append(f"| `submit/{k}.json` | {c['count']} | {c['ids_equal_test_set']} | {c['answers_str']} | {c['empty_answers']} | `{c['sha256']}` | {'OK' if c['ok'] else '**FAIL**'} |")
L.append("")
assert all(c["ok"] for c in res["submit"].values()), "a submission file failed validation"
json.dump(res, open(os.path.join(args.dir, "summary.json"), "w"), indent=1, default=float)
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
