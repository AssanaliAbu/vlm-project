"""Prefill zoom v2 summary (scripts/56; rule in notes/decisions.md, "Prefill zoom v2", fixed before
results). CPU only.
  --stage choose  calibration: always-zoom ANLS of c1 / c2 / c3, mean of the four cell means
                  (2 datasets x 2 budgets), ties at 3 decimals to the cheapest -> DIR/choice.json, choice.md
  --stage final   test + timing_<dev>: accuracy, stock-skip check, band equality, timing tables,
                  stock line, verdicts -> DIR/summary.md, summary.json
Usage: python scripts/57_prefill_zoom_v2_summary.py --stage final --dir outputs/results/prefill_zoom_v2
"""
import argparse, glob, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["choose", "final"])
ap.add_argument("--dir", required=True)
ap.add_argument("--gate", default="outputs/results/gated_zoom/gate.json")
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
SETS = ["InfographicVQA", "DocVQA"]
PAGES = [280, 560]
VARIANTS = ["c1", "c2", "c3"]
rng = np.random.default_rng(0)


def load(p):
    return [r for r in map(json.loads, open(p)) if "qid" in r or "setting" in r] if os.path.exists(p) else []


def boot(a, idx):
    a = np.asarray(a, float)
    m = a[idx].mean(1)
    return (float(a.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def boot_ratio(num, den, idx):
    num, den = np.asarray(num, float), np.asarray(den, float)
    r = num[idx].sum(1) / den[idx].sum(1)
    return (float(num.sum() / den.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)))


def ci(t, pct=False):
    if t is None: return "–"
    if pct: return f"{100 * t[0]:.1f}% [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


# ======================================================================================= choose
if args.stage == "choose":
    R = load(os.path.join(args.dir, "calib", "preds.jsonl"))
    cells = {v: {f"{d}/{B}": float(np.mean([r["rows"][f"mt_{v}_p{B}"]["anls"] for r in R if r["ds"] == d])) for d in SETS for B in PAGES} for v in VARIANTS}
    score = {v: float(np.mean(list(c.values()))) for v, c in cells.items()}
    best = max(VARIANTS, key=lambda v: (round(score[v], 3), -VARIANTS.index(v)))
    stock = {f"{d}/{B}": float(np.mean([r["rows"][f"stock{B}_skip"]["anls"] for r in R if r["ds"] == d])) for d in SETS for B in PAGES}
    out = {"n": {d: sum(r["ds"] == d for r in R) for d in SETS}, "cells": cells, "score": score, "choice": best, "stock_skip_calib": stock}
    json.dump(out, open(os.path.join(args.dir, "choice.json"), "w"), indent=1)
    L = ["# Prefill zoom v2: continuation choice on the calibration split", "", f"Questions: {out['n']}. Always-zoom ANLS:", "",
         "| Variant | " + " | ".join(cells["c1"]) + " | mean of cells |", "|---" * 6 + "|"]
    for v in VARIANTS:
        L.append(f"| {v} | " + " | ".join(f"{x:.3f}" for x in cells[v].values()) + f" | {score[v]:.4f} |")
    L.append("| stock (skip, first look) | " + " | ".join(f"{x:.3f}" for x in stock.values()) + f" | {np.mean(list(stock.values())):.4f} |")
    L += ["", f"**Chosen: {best}** (highest mean of cell means, ties at 3 decimals to the cheapest c1 < c2 < c3)."]
    open(os.path.join(args.dir, "choice.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    raise SystemExit(0)

# ======================================================================================= final
G = json.load(open(args.gate))
TH = {int(B): v for B, v in G["T"].items()}
CH = json.load(open(os.path.join(args.dir, "choice.json")))
R = load(os.path.join(args.dir, "test", "preds.jsonl"))
OPS = [f"mt_p{B}" for B in PAGES] + [f"mtg_p{B}_T{t}" for B in PAGES for t in ("a", "b")]
res = {"choice": CH, "thresholds": G["T"], "selftest": {}, "sets": {}, "timing": {}, "verdicts": {}}
for p in sorted(glob.glob(os.path.join(args.dir, "selftest*", "selftest_summary.json"))):
    res["selftest"][os.path.basename(os.path.dirname(p))] = json.load(open(p))

# ---- accuracy (per item), gated rows built from the first-look signal
ACC, ZR = {}, {}
for d in SETS:
    rr = [r for r in R if r["ds"] == d]
    n = len(rr)
    idx = rng.integers(0, n, (args.boot, n))
    A = {nm: np.array([r["rows"][nm]["anls"] for r in rr], float) for nm in rr[0]["rows"]}
    for B in PAGES:
        c = np.array([r["rows"][f"stock{B}_skip"]["neg_entropy"] for r in rr])
        for t in ("a", "b"):
            zm = c < TH[B][t]
            A[f"mtg_p{B}_T{t}"] = np.where(zm, A[f"mt_p{B}"], A[f"stock{B}_skip"])
            ZR[(d, f"mtg_p{B}_T{t}")] = float(zm.mean())
        ZR[(d, f"mt_p{B}")] = 1.0
    ACC[d] = (A, idx)
    S = {"n": n, "rows": {k: float(v.mean()) for k, v in A.items()}, "diff": {}, "checks": {}}
    for N in (280, 560, 1120):
        S["diff"][f"stock{N}_skip - stock{N}_gen"] = boot(A[f"stock{N}_skip"] - A[f"stock{N}_gen"], idx)
        S["checks"][f"stock{N}_skip pred == gen pred"] = [sum(r["rows"][f"stock{N}_skip"]["pred_eq_gen"] for r in rr), n]
    for B in PAGES:
        S["checks"][f"stock{B}_skip first token == generate first token"] = [sum(r["rows"][f"stock{B}_skip"]["first_eq_gen"] for r in rr), n]
        S["checks"][f"band (step 1) == stored ts_p{B} band"] = [sum(r["rows"][f"stock{B}_skip"]["band_eq_twopass_stored"] for r in rr), n]
    for op in OPS:
        B = int(op.split("_p")[1][:3])
        S["diff"][f"{op} - stock1120_skip"] = boot(A[op] - A["stock1120_skip"], idx)
        S["diff"][f"{op} - stock560_skip"] = boot(A[op] - A["stock560_skip"], idx)
        if op.startswith("mtg"):
            r_ = ZR[(d, op)]
            S["diff"][f"{op} - random gate (rate {r_:.3f})"] = boot(A[op] - (A[f"stock{B}_skip"] + r_ * (A[f"mt_p{B}"] - A[f"stock{B}_skip"])), idx)
    for B in PAGES:
        S["diff"][f"mt_p{B} - ts_p{B}_f25_a{B}"] = boot(A[f"mt_p{B}"] - A[f"ts_p{B}_f25_a{B}"], idx)
        S["diff"][f"mt_p{B} - ap_p{B}_skip"] = boot(A[f"mt_p{B}"] - A[f"ap_p{B}_skip"], idx)
    S["zoom_rate_500"] = {op: ZR[(d, op)] for op in OPS}
    res["sets"][d] = S

# ---- timing per device
for tdir in sorted(glob.glob(os.path.join(args.dir, "timing_*"))):
    dev = os.path.basename(tdir).split("_", 1)[1]
    rows = load(os.path.join(tdir, "raw.jsonl"))
    if not rows: continue
    meta = json.loads(open(os.path.join(tdir, "raw.jsonl")).readline())["meta"]
    tim = {"gpu": meta["gpu"], "git": meta["git"], "sets": {}}
    for d in SETS:
        T = {}
        for t in rows:
            if t["ds"] == d: T.setdefault(t["setting"], {})[t["qid"]] = t
        keys = sorted(T["stock1120"])
        idx = rng.integers(0, len(keys), (args.boot, len(keys)))
        tt = {}
        for nm, v in T.items():
            tot = [v[k]["ms"]["total"] for k in keys]
            e = {"pages": len(keys), "total": float(np.mean(tot)),
                 "pct1120": boot_ratio(tot, [T["stock1120"][k]["ms"]["total"] for k in keys], idx),
                 "pct560": boot_ratio(tot, [T["stock560"][k]["ms"]["total"] for k in keys], idx)}
            for st in ("pre", "vision", "llm", "decode1", "band_pre", "band_vision", "llm2"):
                if st in v[keys[0]]["ms"]: e[st] = float(np.mean([v[k]["ms"][st] for k in keys]))
            if "zoom" in v[keys[0]]: e["zoom_rate_timed"] = float(np.mean([v[k]["zoom"] for k in keys]))
            pt = [v[k]["prompt_tokens"] for k in keys if "prompt_tokens" in v[k]]
            if pt: e["prompt_tokens"] = float(np.mean(pt))
            tt[nm] = e
        # re-weighted time of gated rows = first-look part of mt + rate(500) x zoom part of mt
        for B in PAGES:
            m = T[f"mt_p{B}"]
            fl = float(np.mean([m[k]["ms"]["pre"] + m[k]["ms"]["vision"] + m[k]["ms"]["llm"] for k in keys]))
            zp = float(np.mean([m[k]["ms"]["total"] for k in keys])) - fl
            for t in ("a", "b"):
                nm = f"mtg_p{B}_T{t}"
                tt[nm]["total_reweighted"] = fl + ZR[(d, nm)] * zp
                tt[nm]["pct1120_reweighted"] = tt[nm]["total_reweighted"] / tt["stock1120"]["total"]
        chk = {f"mt_p{B} band == ts_p{B} band (timed pages)": [sum(T[f"mt_p{B}"][k]["band_start"] == T[f"ts_p{B}_f25_a{B}"][k]["band_start"] for k in keys), len(keys)]
               for B in PAGES}
        tim["sets"][d] = {"settings": tt, "checks": chk}
    x, y, per = [], [], {}
    for N in (280, 560, 1120):
        pts = [(t["prompt_tokens"], t["ms"]["llm"]) for t in rows if t["setting"] == f"stock{N}"]
        per[str(N)] = {"prompt_tokens": float(np.mean([p[0] for p in pts])), "llm_ms": float(np.mean([p[1] for p in pts]))}
        x += [p[0] for p in pts]; y += [p[1] for p in pts]
    sl, ic = np.polyfit(np.array(x, float), np.array(y, float), 1)
    tim["llm_vs_tokens_skip_stock"] = {"per_budget": per, "slope_ms_per_1000": float(sl * 1000), "intercept_ms": float(ic)}
    res["timing"][dev] = tim

# ---- stock line and rule
for dev, tim in res["timing"].items():
    V = {"points": {}}
    for op in OPS:
        per = {}
        for d in SETS:
            A, idx = ACC[d]
            tt = tim["sets"][d]["settings"]
            t, t280, t560, t1120 = tt[op]["total"], tt["stock280"]["total"], tt["stock560"]["total"], tt["stock1120"]["total"]

            def stock_line(t):
                if t <= t280:
                    return A["stock280_skip"], "clamped to Stock-280"
                if t <= t560:
                    w = (t - t280) / (t560 - t280); return (1 - w) * A["stock280_skip"] + w * A["stock560_skip"], f"280-560, w560 {w:.2f}"
                if t <= t1120:
                    w = (t - t560) / (t1120 - t560); return (1 - w) * A["stock560_skip"] + w * A["stock1120_skip"], f"560-1120, w1120 {w:.2f}"
                return A["stock1120_skip"], "clamped to Stock-1120"
            line, desc = stock_line(t)
            dl = boot(A[op] - line, idx)
            # reported only: the same test at the time re-weighted to the 500-question zoom rate
            d_rw = boot(A[op] - stock_line(tt[op]["total_reweighted"])[0], idx) if "total_reweighted" in tt[op] else None
            per[d] = {"anls": float(A[op].mean()), "stockline": float(np.mean(line)), "line": desc, "d_stockline": dl,
                      "time_ms": t, "pct1120": tt[op]["pct1120"], "pct560": tt[op]["pct560"],
                      "zoom_rate_timed": tt[op].get("zoom_rate_timed"), "zoom_rate_500": ZR[(d, op)],
                      "pct1120_reweighted": tt[op].get("pct1120_reweighted"), "d_stockline_reweighted": d_rw}
        passes = all(per[d]["d_stockline"][0] > 0 for d in SETS) and any(per[d]["d_stockline"][1] > 0 for d in SETS)
        tm = float(np.mean([per[d]["time_ms"] for d in SETS])) / float(np.mean([tim["sets"][d]["settings"]["stock1120"]["total"] for d in SETS]))
        rw = [per[d]["d_stockline_reweighted"] for d in SETS]
        pass_rw = None if None in rw else (all(x[0] > 0 for x in rw) and any(x[1] > 0 for x in rw))
        V["points"][op] = {"per_set": per, "pass": passes, "time_frac_1120": tm, "pass_at_reweighted_time_reported_only": pass_rw}
    res["verdicts"][dev] = V
devs = list(res["verdicts"])
both = [op for op in OPS if all(res["verdicts"][dv]["points"][op]["pass"] for dv in devs)]
win = any(all(abs(res["verdicts"][dv]["points"][p]["time_frac_1120"] - res["verdicts"][dv]["points"][q]["time_frac_1120"]) >= 0.10 for dv in devs)
          for i, p in enumerate(both) for q in both[i + 1:])
one_dev_two = any(sum(res["verdicts"][dv]["points"][op]["pass"] for op in OPS) >= 2 for dv in devs)
res["overall"] = {"devices": devs, "pass_on_all_devices": both,
                  "verdict": "WIN" if win else ("PARTIAL" if (both or one_dev_two) else "NO")}

# ---- markdown
L = ["# Prefill zoom v2 (multi-turn zoom): summary", "",
     f"Continuation chosen on calibration: **{CH['choice']}** (cell means: " + "; ".join(f"{v} {s:.4f}" for v, s in CH["score"].items()) + "; see `choice.md`).",
     f"Gate: F25's −entropy, thresholds {G['T']}. Accuracy: 500 + 500 test questions, paired bootstrap {args.boot} resamples. "
     "Time: PIL image -> first token of the final answer, batch 1, mean over pages of the median of 3. Stock rows = skip path.", "",
     f"## Verdict (rule fixed before results): **{res['overall']['verdict']}**", "",
     f"Points passing on all devices ({', '.join(devs)}): {both or 'none'}.", ""]
for dev, V in res["verdicts"].items():
    L += [f"### Device {dev} ({res['timing'][dev]['gpu']})", "",
          "| Point | set | ANLS | stock line (bracket) | − stock line | time % Stock-1120 | re-weighted % | − stock line at re-weighted time (reported only) | zoom rate timed / 500 | PASS (PASS at re-weighted time) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for op, e in V["points"].items():
        for d, p in e["per_set"].items():
            rw = f"{100 * p['pct1120_reweighted']:.1f}%" if p["pct1120_reweighted"] else "–"
            zr = f"{p['zoom_rate_timed']:.2f} / {p['zoom_rate_500']:.2f}" if p["zoom_rate_timed"] is not None else "–"
            prw = e["pass_at_reweighted_time_reported_only"]
            L.append(f"| {op} | {d} | {p['anls']:.3f} | {p['stockline']:.3f} ({p['line']}) | {ci(p['d_stockline'])} | {ci(p['pct1120'], True)} | {rw} | "
                     f"{ci(p['d_stockline_reweighted'])} | {zr} | {'**PASS**' if e['pass'] else 'no'} ({'–' if prw is None else 'pass' if prw else 'no'}) |")
    L.append("")
L += ["## Accuracy (test)", ""]
for d, S in res["sets"].items():
    L += [f"### {d} (n = {S['n']})", "", "Rows: " + "; ".join(f"{k} {v:.3f}" for k, v in S["rows"].items()), "",
          "| Difference | ANLS [95% CI] |", "|---|---|"] + [f"| {k} | {ci(v)} |" for k, v in S["diff"].items()]
    L += ["", "Checks: " + "; ".join(f"{k} {v}" for k, v in S["checks"].items()), "",
          "Zoom rate on the 500 questions: " + "; ".join(f"{k} {v:.3f}" for k, v in S["zoom_rate_500"].items()), ""]
for dev, tim in res["timing"].items():
    L += [f"## Timing, device {dev}: {tim['gpu']} (code {tim['git']})", ""]
    for d, t in tim["sets"].items():
        L += [f"{d} (ms):", "", "| Setting | pre | vision | llm | decode1 | band pre | band vision | llm2 | total | % Stock-560 | % Stock-1120 | zoom rate timed |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for nm, e in t["settings"].items():
            g = lambda s: f"{e[s]:.1f}" if s in e else "–"
            L.append(f"| {nm} | {g('pre')} | {g('vision')} | {g('llm')} | {g('decode1')} | {g('band_pre')} | {g('band_vision')} | {g('llm2')} | {e['total']:.1f} | "
                     f"{ci(e['pct560'], True)} | {ci(e['pct1120'], True)} | {e['zoom_rate_timed'] if 'zoom_rate_timed' in e else '–'} |")
        L += ["", "Checks: " + "; ".join(f"{k} {v}" for k, v in t["checks"].items()), ""]
    lv = tim["llm_vs_tokens_skip_stock"]
    L += ["LLM stage vs prompt tokens (skip stock rows): " + "; ".join(f"Stock-{N}: {p['prompt_tokens']:.0f} tokens, {p['llm_ms']:.1f} ms" for N, p in lv["per_budget"].items())
          + f"; slope {lv['slope_ms_per_1000']:.1f} ms per 1000 tokens, intercept {lv['intercept_ms']:.1f} ms", ""]
L += ["## Self-tests", ""] + [f"- {k}: " + json.dumps({a: b for a, b in v.items() if not a.startswith("example")}) for k, v in res["selftest"].items()]
json.dump(res, open(os.path.join(args.dir, "summary.json"), "w"), indent=1)
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
