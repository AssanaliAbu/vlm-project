"""Gate choice and summary for the confidence-gated self-zoom (scripts/52; rule and gate procedure in
notes/decisions.md, "Confidence-gated self-zoom", fixed before results). CPU only.
  --stage gate   calibration split only: the gate signal (highest pooled AUROC for "first-look
                 ANLS < 0.5"; ties to max probability) and, per page budget B, thresholds T_a / T_b
                 whose calibration zoom rate gives an estimated mean time of 75% / 85% of
                 Stock-1120 (estimated time = t_firstlook(B) + rate * t_zoom_extra(B), per-stage
                 times from the twoscale2 timing file as the prior). Writes DIR/gate.json, gate.md.
  --stage final  test split + timing: policy accuracy with paired bootstrap CIs, measured time,
                 rule verdict. Writes DIR/summary.md, summary.json.
Usage: python scripts/53_gated_zoom_summary.py --stage gate --dir DIR --prior-timing T2/timing/raw.jsonl
"""
import argparse, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["gate", "final"])
ap.add_argument("--dir", required=True)
ap.add_argument("--prior-timing", default="outputs/results/fovea_gates/twoscale2/timing/raw.jsonl")
ap.add_argument("--stored", default="outputs/results/fovea_gates/twoscale2/eval/preds.jsonl")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--pages", type=int, nargs="+", default=[280, 560])
args = ap.parse_args()
SETS = ["InfographicVQA", "DocVQA"]
SIGS = ["maxp", "margin", "neg_entropy"]
TARGET = {"a": 0.75, "b": 0.85}
BIG = 1e30


def load(path):
    return [r for r in map(json.loads, open(path)) if "qid" in r]


def auroc(conf, fail):
    """AUROC of -confidence for the positive class `fail` (ties count 1/2)."""
    s, y = -np.asarray(conf, float), np.asarray(fail, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):          # average ranks for ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]: j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv)); r[order] = ranks
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def conf_of(row, sig):
    return row[sig]


def threshold_for_rate(c, rate):
    c = np.sort(np.asarray(c, float)); n = len(c); m = int(round(rate * n))
    if m <= 0: return -BIG
    if m >= n: return BIG
    return float((c[m - 1] + c[m]) / 2)


def fmt_ci(t, pct=False):
    if pct:
        return f"{100 * t[0]:.1f}% [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


# ======================================================================================= gate
if args.stage == "gate":
    R = load(os.path.join(args.dir, "calib", "preds.jsonl"))
    out = {"n_calib": {d: sum(r["ds"] == d for r in R) for d in SETS}}
    au = {}
    for sig in SIGS:
        conf, fail = [], []
        for B in args.pages:
            for r in R:
                conf.append(r["rows"][f"stock{B}"][sig]); fail.append(r["rows"][f"stock{B}"]["anls"] < 0.5)
        au[sig] = {"pooled": auroc(conf, fail)}
        for B in args.pages:
            for d in SETS:
                rr = [r for r in R if r["ds"] == d]
                au[sig][f"{d}/{B}"] = auroc([r["rows"][f"stock{B}"][sig] for r in rr], [r["rows"][f"stock{B}"]["anls"] < 0.5 for r in rr])
    best = max(SIGS, key=lambda s: (round(au[s]["pooled"], 3), s == "maxp"))
    out["auroc_calib"], out["signal"] = au, best
    # prior per-stage times (twoscale2, same GPU type, crop-first path), pooled over both sets' pages
    T = {}
    for t in [x for x in map(json.loads, open(args.prior_timing)) if "setting" in x]:
        T.setdefault(t["setting"], {})[(t["ds"], t["qid"])] = t["ms"]
    keys = sorted(T["stock1120"])
    t1120 = float(np.mean([T["stock1120"][k]["total"] for k in keys]))
    prior, thr = {"t_stock1120": t1120}, {}
    for B in args.pages:
        o = T[f"ts_p{B}_f25_o"]; s = T[f"stock{B}"]
        t_fl = float(np.mean([s[k]["total"] for k in keys]))
        band_pre = float(np.mean([o[k]["pre_band"] + o[k]["pre_text"] for k in keys]))
        band_vis = float(np.mean([o[k]["vision"] - s[k]["vision"] for k in keys]))
        llm2 = float(np.mean([o[k]["llm"] for k in keys]))
        zx = band_pre + band_vis + llm2
        prior[str(B)] = {"t_firstlook": t_fl, "band_pre": band_pre, "band_vision": band_vis, "llm2": llm2, "t_zoom_extra": zx}
        thr[str(B)] = {}
        c = [r["rows"][f"stock{B}"][best] for r in R]
        for tag, frac in TARGET.items():
            raw = (frac * t1120 - t_fl) / zx
            rate = min(1.0, max(0.0, raw))
            Tv = threshold_for_rate(c, rate)
            zr = {d: float(np.mean([r["rows"][f"stock{B}"][best] < Tv for r in R if r["ds"] == d])) for d in SETS}
            acc = {d: float(np.mean([r["rows"][f"ts_p{B}_f25_a{B}"]["anls"] if r["rows"][f"stock{B}"][best] < Tv else r["rows"][f"stock{B}"]["anls"]
                                     for r in R if r["ds"] == d])) for d in SETS}
            thr[str(B)][tag] = Tv
            prior[str(B)][f"rate_{tag}"] = {"target_frac": frac, "raw": raw, "used": rate, "calib_zoom_rate": zr, "calib_policy_anls": acc,
                                            "est_time_ms": t_fl + rate * zx, "est_pct": (t_fl + rate * zx) / t1120}
    out.update({"T": thr, "prior": prior, "prior_pages": len(keys)})
    out["calib_anls"] = {d: {nm: float(np.mean([r["rows"][nm]["anls"] for r in R if r["ds"] == d])) for nm in R[0]["rows"]} for d in SETS}
    json.dump(out, open(os.path.join(args.dir, "gate.json"), "w"), indent=1)
    L = ["# Gated zoom: gate choice on the calibration split", "",
         f"Calibration questions: {out['n_calib']}. Failure = first-look ANLS < 0.5. AUROC of low confidence for failure:", "",
         "| Signal | pooled | " + " | ".join(f"{d}/{B}" for B in args.pages for d in SETS) + " |", "|---" * (2 + 2 * len(args.pages)) + "|"]
    for sig in SIGS:
        L.append(f"| {sig} | {au[sig]['pooled']:.3f} | " + " | ".join(f"{au[sig][f'{d}/{B}']:.3f}" for B in args.pages for d in SETS) + " |")
    L += ["", f"**Chosen signal: {best}** (zoom iff signal < T).", "",
          f"Prior times (twoscale2 timing, {len(keys)} pages, both sets pooled): Stock-1120 {t1120:.1f} ms.", ""]
    for B in args.pages:
        p = prior[str(B)]
        L.append(f"- B = {B}: t_firstlook {p['t_firstlook']:.1f} ms; t_zoom_extra {p['t_zoom_extra']:.1f} ms (band pre {p['band_pre']:.1f}, band vision {p['band_vision']:.1f}, LLM {p['llm2']:.1f})")
        for tag in TARGET:
            q = p[f"rate_{tag}"]
            L.append(f"  - T_{tag} = {thr[str(B)][tag]:.6g}: target {100 * q['target_frac']:.0f}% → zoom rate {q['raw']:.3f} (used {q['used']:.3f}); "
                     f"calib zoom rate {', '.join(f'{d} {v:.3f}' for d, v in q['calib_zoom_rate'].items())}; calib policy ANLS "
                     f"{', '.join(f'{d} {v:.3f}' for d, v in q['calib_policy_anls'].items())}")
    L += ["", "Calibration ANLS per row:", ""]
    for d in SETS:
        L.append(f"- {d}: " + "; ".join(f"{k} {v:.3f}" for k, v in out["calib_anls"][d].items()))
    open(os.path.join(args.dir, "gate.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    raise SystemExit(0)


# ======================================================================================= final
G = json.load(open(os.path.join(args.dir, "gate.json")))
SIG, TH = G["signal"], G["T"]
R = load(os.path.join(args.dir, "test", "preds.jsonl"))
C = load(os.path.join(args.dir, "calib", "preds.jsonl"))
STORED = {(r["ds"], r["qid"]): r for r in load(args.stored)}
tp = os.path.join(args.dir, "timing", "raw.jsonl")
TR_ALL = [x for x in map(json.loads, open(tp)) if "setting" in x] if os.path.exists(tp) else []
TR = [x for x in TR_ALL if "ms" in x]
TR_ERR = [x for x in TR_ALL if "error" in x]
rng = np.random.default_rng(0)
res = {"signal": SIG, "T": TH, "sets": {}}


def boot(a, idx):
    a = np.asarray(a, float)
    m = a[idx].mean(1)
    return (float(a.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def boot_ratio(num, den, idx):
    num, den = np.asarray(num, float), np.asarray(den, float)
    r = num[idx].sum(1) / den[idx].sum(1)
    return (float(num.sum() / den.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)))


# ---- timing per set
tim = {}
for d in SETS:
    T = {}
    for t in TR:
        if t["ds"] == d: T.setdefault(t["setting"], {})[t["qid"]] = t
    keys = sorted(T.get("stock1120", {}))
    idx = rng.integers(0, len(keys), (args.boot, len(keys))) if keys else None
    tt = {}
    for nm, v in T.items():
        ks = [k for k in keys if k in v]
        if len(ks) != len(keys): continue
        tot = [v[k]["ms"]["total"] for k in keys]
        e = {"pages": len(keys), "total": float(np.mean(tot)),
             "pct": boot_ratio(tot, [T["stock1120"][k]["ms"]["total"] for k in keys], idx)}
        for st in ("pre", "vision", "llm", "band_pre", "band_vision", "llm2"):
            if st in v[keys[0]]["ms"]: e[st] = float(np.mean([v[k]["ms"][st] for k in keys]))
        if "zoom" in v[keys[0]]: e["zoom_rate"] = float(np.mean([v[k]["zoom"] for k in keys]))
        e["first_token_stable"] = sum(len(set(v[k].get("first_tokens_reps", [0]))) == 1 for k in keys)
        tt[nm] = e
    # first-token agreement checks
    chk = {}
    for B in args.pages:
        if f"fl{B}_plain" in T and f"stock{B}" in T:
            chk[f"fl{B}_plain_vs_stock{B}"] = sum(T[f"fl{B}_plain"][k]["first_token"] == T[f"stock{B}"][k]["first_token"] for k in keys)
        if f"pol{B}_never" in T:
            chk[f"pol{B}_never_vs_fl{B}_plain"] = sum(T[f"pol{B}_never"][k]["first_token"] == T[f"fl{B}_plain"][k]["first_token"] for k in keys)
        for tag in ("always", "a", "b"):
            a_, b_ = T.get(f"pol{B}_{tag}_kv"), T.get(f"pol{B}_{tag}")
            if a_ and b_:
                z = [k for k in keys if b_[k]["zoom"] and a_[k]["zoom"]]
                chk[f"pol{B}_{tag}_kv_vs_nokv_zoomed"] = [sum(a_[k]["first_token"] == b_[k]["first_token"] for k in z), len(z)]
    tim[d] = {"settings": tt, "checks": chk, "pages": len(keys)}
res["timing"] = tim
res["timing_errors"] = {f"{x['ds']}/{x['setting']}": sum(1 for y in TR_ERR if (y["ds"], y["setting"]) == (x["ds"], x["setting"])) for x in TR_ERR}

# ---- accuracy per set
L = ["# Confidence-gated self-zoom: summary", "",
     f"Gate signal **{SIG}** (zoom iff signal < T), thresholds from calibration: " +
     "; ".join(f"B={B}: T_a {TH[str(B)]['a']:.6g}, T_b {TH[str(B)]['b']:.6g}" for B in args.pages), "",
     f"Paired bootstrap over questions ({args.boot} resamples, 95% CI); time = PIL image -> first token of the final answer, "
     "mean over pages of the median of reps; % of Stock-1120 with a page bootstrap CI.", ""]
verdicts = {}
for d in SETS:
    rr = [r for r in R if r["ds"] == d]
    n = len(rr)
    idx = rng.integers(0, n, (args.boot, n))
    A = lambda nm: np.array([r["rows"][nm]["anls"] for r in rr], float)
    s1120, s560 = A("stock1120"), A("stock560")
    S = {"n": n, "rows": {nm: float(A(nm).mean()) for nm in rr[0]["rows"]}, "ops": {}, "auroc_test": {}, "curve": {}, "diff_stored": {}}
    tt = tim.get(d, {}).get("settings", {})
    for B in args.pages:
        p, z = A(f"stock{B}"), A(f"ts_p{B}_f25_a{B}")
        c = np.array([r["rows"][f"stock{B}"][SIG] for r in rr])
        for sig in SIGS:
            S["auroc_test"][f"{sig}/{B}"] = auroc([r["rows"][f"stock{B}"][sig] for r in rr], [r["rows"][f"stock{B}"]["anls"] < 0.5 for r in rr])
        # accuracy vs zoom rate on test (reported only; thresholds = test quantiles)
        cs = np.sort(c)
        S["curve"][str(B)] = []
        for rate in np.linspace(0, 1, 11):
            Tv = threshold_for_rate(cs, rate)
            S["curve"][str(B)].append((float(rate), float(np.where(c < Tv, z, p).mean())))
        for tag in ("a", "b"):
            Tv = TH[str(B)][tag]
            zm = c < Tv
            pol = np.where(zm, z, p)
            rate = float(zm.mean())
            rnd = p + rate * (z - p)
            e = {"zoom_rate": rate, "anls": float(pol.mean()),
                 "d_1120": boot(pol - s1120, idx), "d_560": boot(pol - s560, idx), "d_firstlook": boot(pol - p, idx),
                 "d_alwayszoom": boot(pol - z, idx), "d_random": boot(pol - rnd, idx)}
            tp_ = tt.get(f"pol{B}_{tag}")
            if tp_ and "stock560" in tt and "stock1120" in tt:
                t560, t1120 = tt["stock560"]["total"], tt["stock1120"]["total"]
                w_raw = (tp_["total"] - t560) / (t1120 - t560)
                w = min(1.0, max(0.0, w_raw))
                e["stockline_w1120"], e["stockline_w_raw"] = w, w_raw
                e["d_stockline"] = boot(pol - ((1 - w) * s560 + w * s1120), idx)
                e["time_pct"] = tp_["pct"]
                e["time_zoom_rate_timed_pages"] = tp_.get("zoom_rate")
            S["ops"][f"{B}_{tag}"] = e
        S["d_alwayszoom_1120"] = S.get("d_alwayszoom_1120", {}); S["d_alwayszoom_1120"][str(B)] = boot(z - s1120, idx)
        S["d_firstlook_1120"] = S.get("d_firstlook_1120", {}); S["d_firstlook_1120"][str(B)] = boot(p - s1120, idx)
        if f"ts_p{B}_2b_a{B}" in rr[0]["rows"]:
            S.setdefault("two_band", {})[str(B)] = {"anls": float(A(f"ts_p{B}_2b_a{B}").mean()),
                                                    "d_oneband": boot(A(f"ts_p{B}_2b_a{B}") - z, idx),
                                                    "d_1120": boot(A(f"ts_p{B}_2b_a{B}") - s1120, idx)}
        S.setdefault("fast_vs_gen_first_token_equal", {})[str(B)] = sum(r["rows"][f"stock{B}"]["fast_first_tok"] == r["rows"][f"stock{B}"]["gen_first_tok"] for r in rr)
    for nm in [f"stock{B}" for B in args.pages] + [f"ts_p{B}_f25_a{B}" for B in args.pages]:
        st = [STORED[(d, r["qid"])]["rows"][nm] for r in rr]
        e = {"pred_differs": sum(r["rows"][nm]["pred"] != s["pred"] for r, s in zip(rr, st)),
             "d_anls_vs_stored": float(np.mean([r["rows"][nm]["anls"] - s["anls"] for r, s in zip(rr, st)]))}
        if "band_start" in st[0]:
            e["band_start_differs"] = sum(r["rows"][nm]["band_start"] != s["band_start"] for r, s in zip(rr, st))
        S["diff_stored"][nm] = e
    res["sets"][d] = S
# calibration AUROCs (as in gate.json)
res["auroc_calib"] = G["auroc_calib"]
pooled_test = {}
for sig in SIGS:
    conf, fail = [], []
    for B in args.pages:
        for r in R:
            conf.append(r["rows"][f"stock{B}"][sig]); fail.append(r["rows"][f"stock{B}"]["anls"] < 0.5)
    pooled_test[sig] = auroc(conf, fail)
res["auroc_test_pooled"] = pooled_test

# ---- rule (notes/decisions.md, fixed before results)
for B in args.pages:
    for tag in ("a", "b"):
        k = f"{B}_{tag}"
        per = {}
        for d in SETS:
            e = res["sets"][d]["ops"][k]
            acc = e["d_1120"][0] >= 0 and e["d_1120"][1] > -0.02
            tm = "time_pct" in e and e["time_pct"][0] <= 0.85
            rnd = e["d_random"][1] > 0
            sl = "d_stockline" in e and e["d_stockline"][0] > 0
            sl_ci = "d_stockline" in e and e["d_stockline"][1] > 0
            per[d] = {"acc": acc, "time": tm, "random_ci": rnd, "stockline": sl, "stockline_ci": sl_ci}
        win = all(per[d]["acc"] and per[d]["time"] for d in SETS) and any(per[d]["random_ci"] for d in SETS)
        one = sum(per[d]["acc"] and per[d]["time"] and per[d]["random_ci"] for d in SETS) == 1
        sline = all(per[d]["stockline"] for d in SETS) and any(per[d]["stockline_ci"] for d in SETS)
        v = "WIN" if win else ("PARTIAL" if (one or sline) else "NO")
        verdicts[k] = {"verdict": v, "per_set": per, "partial_by_one_set": one, "partial_by_stockline": sline}
res["verdicts"] = verdicts

# ---- tables
L += ["## Verdicts (rule fixed before results)", ""]
for k, v in verdicts.items():
    L.append(f"- page {k.split('_')[0]}, T_{k.split('_')[1]}: **{v['verdict']}** — " + "; ".join(
        f"{d}: acc {'y' if p['acc'] else 'n'}, time {'y' if p['time'] else 'n'}, beats random (CI) {'y' if p['random_ci'] else 'n'}, "
        f"above stock line {'y' if p['stockline'] else 'n'} (CI {'y' if p['stockline_ci'] else 'n'})" for d, p in v["per_set"].items()))
L.append("")
for d in SETS:
    S = res["sets"][d]
    L += [f"## {d} (n = {S['n']})", "", "Rows: " + "; ".join(f"{k} {v:.3f}" for k, v in S["rows"].items()), "",
          "| Op. point | zoom rate | ANLS | − Stock-1120 | − Stock-560 | − always first look | − always zoom | − random gate (same rate) | − stock line (w1120) | time % of Stock-1120 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in S["ops"].items():
        sl = f"{fmt_ci(e['d_stockline'])} ({e['stockline_w1120']:.2f}; raw {e['stockline_w_raw']:.2f})" if "d_stockline" in e else "–"
        L.append(f"| p{k.split('_')[0]} T_{k.split('_')[1]} | {e['zoom_rate']:.3f} | {e['anls']:.3f} | {fmt_ci(e['d_1120'])} | {fmt_ci(e['d_560'])} | "
                 f"{fmt_ci(e['d_firstlook'])} | {fmt_ci(e['d_alwayszoom'])} | {fmt_ci(e['d_random'])} | {sl} | "
                 f"{fmt_ci(e['time_pct'], True) if 'time_pct' in e else '–'} |")
    L += ["", "Always zoom − Stock-1120: " + "; ".join(f"p{B} {fmt_ci(v)}" for B, v in S["d_alwayszoom_1120"].items()) +
          ". Always first look − Stock-1120: " + "; ".join(f"p{B} {fmt_ci(v)}" for B, v in S["d_firstlook_1120"].items()), ""]
    L.append("AUROC on test (low confidence → first-look ANLS < 0.5): " + "; ".join(f"{k} {v:.3f}" for k, v in S["auroc_test"].items()))
    L.append("")
    for B, cv in S["curve"].items():
        L.append(f"Accuracy vs zoom rate, page {B} ({SIG}, test-quantile thresholds, reported only): " + ", ".join(f"{r:.1f}: {a:.3f}" for r, a in cv))
    L.append("")
    if "two_band" in S:
        L.append("Two-band rows (accuracy only): " + "; ".join(f"p{B} {v['anls']:.3f}, − one band {fmt_ci(v['d_oneband'])}, − Stock-1120 {fmt_ci(v['d_1120'])}" for B, v in S["two_band"].items()))
        L.append("")
    L.append("Differences to the stored twoscale2 rows: " + "; ".join(f"{nm}: {e['pred_differs']} preds differ, ΔANLS {e['d_anls_vs_stored']:+.4f}" +
                                                                      (f", band start differs {e['band_start_differs']}" if "band_start_differs" in e else "") for nm, e in S["diff_stored"].items()))
    L.append("Fast-pass argmax == generated first token: " + "; ".join(f"p{B} {v}/{S['n']}" for B, v in S["fast_vs_gen_first_token_equal"].items()))
    L.append("")
    t = tim.get(d)
    if t and t["settings"]:
        L += [f"Measured time, {d} ({t['pages']} pages; ms, mean over pages of the median):", "",
              "| Setting | zoom rate (timed pages) | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-1120 [CI] |", "|---|---|---|---|---|---|---|---|---|---|"]
        for nm, e in t["settings"].items():
            g = lambda s: f"{e[s]:.1f}" if s in e else "–"
            zr = f"{e['zoom_rate']:.3f}" if "zoom_rate" in e else "–"
            L.append(f"| {nm} | {zr} | {g('pre')} | {g('vision')} | {g('llm')} | {g('band_pre')} | "
                     f"{g('band_vision')} | {g('llm2')} | {e['total']:.1f} | {fmt_ci(e['pct'], True)} |")
        L += ["", "First-token checks: " + "; ".join(f"{k} {v}" for k, v in t["checks"].items()), ""]
L += ["## AUROC (low confidence → first-look ANLS < 0.5)", "",
      "Calibration: " + "; ".join(f"{s} pooled {v['pooled']:.3f}" for s, v in res["auroc_calib"].items()),
      "Test: " + "; ".join(f"{s} pooled {v:.3f}" for s, v in pooled_test.items()), ""]
json.dump(res, open(os.path.join(args.dir, "summary.json"), "w"), indent=1)
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
