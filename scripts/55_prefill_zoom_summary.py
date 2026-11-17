"""Summary of the single-prefill self-zoom (scripts/54; rule in notes/decisions.md, "Single-prefill
self-zoom", fixed before results). CPU only.
Reads DIR/eval/preds.jsonl, DIR/selftest*/selftest_summary.json, DIR/timing_<dev>/raw.jsonl.
Writes DIR/summary.md and DIR/summary.json.
Usage: python scripts/55_prefill_zoom_summary.py --dir outputs/results/prefill_zoom
"""
import argparse, glob, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
SETS = ["InfographicVQA", "DocVQA"]
PAGES = [280, 560]
FAM = {"ap": "ap_p{B}", "ap_skip": "ap_p{B}_skip", "ap_nocache": "ap_p{B}_nocache", "ts": "ts_p{B}_f25_a{B}"}
RULE_FAMS = ["ap", "ap_skip", "ts"]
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


res = {"selftest": {}, "sets": {}, "timing": {}, "llm_vs_tokens": {}, "verdicts": {}}
for p in sorted(glob.glob(os.path.join(args.dir, "selftest*", "selftest_summary.json"))):
    res["selftest"][os.path.basename(os.path.dirname(p))] = json.load(open(p))

# ---------------------------------------------------------------- accuracy
R = load(os.path.join(args.dir, "eval", "preds.jsonl"))
for d in SETS:
    rr = [r for r in R if r["ds"] == d]
    n = len(rr)
    if not n: continue
    idx = rng.integers(0, n, (args.boot, n))
    A = lambda nm: np.array([r["rows"][nm]["anls"] for r in rr], float)
    S = {"n": n, "rows": {nm: float(A(nm).mean()) for nm in rr[0]["rows"]}, "diff": {}, "agree": {}}
    for f, pat in FAM.items():
        for B in PAGES:
            nm = pat.format(B=B)
            S["diff"][f"{nm} - stock560"] = boot(A(nm) - A("stock560"), idx)
            S["diff"][f"{nm} - stock1120"] = boot(A(nm) - A("stock1120"), idx)
            S["diff"][f"{nm} - stock{B}"] = boot(A(nm) - A(f"stock{B}"), idx)
            if f != "ts":
                S["diff"][f"{nm} - ts_p{B}_f25_a{B}"] = boot(A(nm) - A(f"ts_p{B}_f25_a{B}"), idx)
            if f in ("ap_skip", "ap_nocache"):
                S["diff"][f"{nm} - ap_p{B}"] = boot(A(nm) - A(f"ap_p{B}"), idx)
    for B in PAGES:
        a, s, c = (lambda k: [r["rows"][k] for r in rr])(f"ap_p{B}"), [r["rows"][f"ap_p{B}_skip"] for r in rr], [r["rows"][f"ap_p{B}_nocache"] for r in rr]
        S["agree"][str(B)] = {
            "ap_band_eq_twopass": float(np.mean([x["band_eq_twopass"] for x in a])),
            "ap_band_abs_shift_mean": float(np.mean([abs(x["band_start"] - r["rows"][f"ts_p{B}_f25_a{B}"]["band_start"]) for x, r in zip(a, rr)])),
            "skip_band_eq_ap": float(np.mean([x["band_eq_ap"] for x in s])),
            "skip_band_eq_twopass": float(np.mean([x["band_eq_twopass"] for x in s])),
            "skip_first_eq_ap": [sum(x["first_eq_ap"] for x in s), n],
            "nocache_first_eq_ap": [sum(x["first_eq_ap"] for x in c), n],
            "nocache_pred_eq_ap": [sum(x["pred_eq_ap"] for x in c), n],
            "skip_pred_eq_ap": [sum(x["pred"] == y["pred"] for x, y in zip(s, a)), n],
            "prefix_backoff": sum(x["prefix_backoff"] > 0 for x in a),
            "d_logit_nocache_median": float(np.median([x["d_logit_vs_ap"] for x in c])),
            "d_logit_skip_median": float(np.median([x["d_logit_vs_ap"] for x in s])),
            "mean_tokens_ap": float(np.mean([x["tokens"] for x in a])),
            # ANLS of ap split by whether its band equals the two-pass band
            "anls_ap_when_band_eq": float(np.mean([x["anls"] for x in a if x["band_eq_twopass"]] or [np.nan])),
            "anls_ts_when_band_eq": float(np.mean([r["rows"][f"ts_p{B}_f25_a{B}"]["anls"] for x, r in zip(a, rr) if x["band_eq_twopass"]] or [np.nan])),
            "anls_ap_when_band_ne": float(np.mean([x["anls"] for x in a if not x["band_eq_twopass"]] or [np.nan])),
            "anls_ts_when_band_ne": float(np.mean([r["rows"][f"ts_p{B}_f25_a{B}"]["anls"] for x, r in zip(a, rr) if not x["band_eq_twopass"]] or [np.nan])),
        }
    res["sets"][d] = S

# ---------------------------------------------------------------- timing per device
for tdir in sorted(glob.glob(os.path.join(args.dir, "timing_*"))):
    dev = os.path.basename(tdir).split("_", 1)[1]
    rows = load(os.path.join(tdir, "raw.jsonl"))
    if not rows: continue
    meta = json.loads(open(os.path.join(tdir, "raw.jsonl")).readline()).get("meta", {})
    tim = {"gpu": meta.get("gpu"), "git": meta.get("git"), "sets": {}}
    for d in SETS:
        T = {}
        for t in rows:
            if t["ds"] == d: T.setdefault(t["setting"], {})[t["qid"]] = t
        keys = sorted(T.get("stock1120", {}))
        if not keys: continue
        idx = rng.integers(0, len(keys), (args.boot, len(keys)))
        tt = {}
        for nm, v in T.items():
            if any(k not in v for k in keys): continue
            tot = [v[k]["ms"]["total"] for k in keys]
            e = {"pages": len(keys), "total": float(np.mean(tot)),
                 "pct1120": boot_ratio(tot, [T["stock1120"][k]["ms"]["total"] for k in keys], idx),
                 "pct560": boot_ratio(tot, [T["stock560"][k]["ms"]["total"] for k in keys], idx)}
            for st in ("pre", "vision", "llm", "band_pre", "band_vision", "llm2"):
                if st in v[keys[0]]["ms"]: e[st] = float(np.mean([v[k]["ms"][st] for k in keys]))
            if "prompt_tokens" in v[keys[0]]: e["prompt_tokens"] = float(np.mean([v[k]["prompt_tokens"] for k in keys]))
            e["first_token_stable"] = sum(len(set(v[k]["first_tokens_reps"])) == 1 for k in keys)
            tt[nm] = e
        chk = {}
        for B in PAGES:
            def eq(a, b):
                return [sum(T[a][k]["first_token"] == T[b][k]["first_token"] for k in keys), len(keys)] if a in T and b in T else None
            chk[f"ap_p{B}_nocache_vs_ap_p{B}"] = eq(f"ap_p{B}_nocache", f"ap_p{B}")
            chk[f"ap_p{B}_skip_vs_ap_p{B}"] = eq(f"ap_p{B}_skip", f"ap_p{B}")
            chk[f"ts_p{B}_s29_vs_ts_p{B}"] = eq(f"ts_p{B}_f25_a{B}_s29", f"ts_p{B}_f25_a{B}")
            chk[f"ap_p{B}_band_eq_ts_p{B}"] = ([sum(T[f"ap_p{B}"][k]["band_start"] == T[f"ts_p{B}_f25_a{B}"][k]["band_start"] for k in keys), len(keys)]
                                               if f"ap_p{B}" in T else None)
        for N in (280, 560, 1120):
            chk[f"stock{N}_plain_vs_fast"] = eq(f"stock{N}_plain", f"stock{N}")
        tim["sets"][d] = {"settings": tt, "checks": chk, "pages": len(keys)}
    # LLM ms vs prompt tokens, stock budgets, pooled over both sets
    lvt = {}
    for kind in ("", "_plain"):
        x, y, per = [], [], {}
        for N in (280, 560, 1120):
            pts = [(t["prompt_tokens"], t["ms"]["llm"]) for t in rows if t["setting"] == f"stock{N}{kind}"]
            if not pts: continue
            per[str(N)] = {"prompt_tokens": float(np.mean([p[0] for p in pts])), "llm_ms": float(np.mean([p[1] for p in pts])), "pages": len(pts)}
            x += [p[0] for p in pts]; y += [p[1] for p in pts]
        if len(x) > 2:
            sl, ic = np.polyfit(np.array(x, float), np.array(y, float), 1)
            lvt["fast" if not kind else "plain"] = {"per_budget": per, "slope_ms_per_1000_tokens": float(sl * 1000), "intercept_ms": float(ic),
                                                    "ratio_1120_over_280": per["1120"]["llm_ms"] / per["280"]["llm_ms"] if "1120" in per and "280" in per else None}
    res["timing"][dev] = tim
    res["llm_vs_tokens"][dev] = lvt

# ---------------------------------------------------------------- rule
acc = res["sets"]
for dev, tim in res["timing"].items():
    V = {}
    for f in RULE_FAMS:
        pat = FAM[f]
        v = {"ordering": {}, "low": {}, "high": {}}
        if f != "ts":
            for B in PAGES:
                pts = {d: acc[d]["diff"][f"{pat.format(B=B)} - ts_p{B}_f25_a{B}"][0] for d in SETS}
                v["ordering"][str(B)] = {"per_set": pts, "ok": all(x >= -0.01 for x in pts.values())}
        lo, hi = pat.format(B=280), pat.format(B=560)
        lowp = {}
        for d in SETS:
            dd = acc[d]["diff"][f"{lo} - stock560"]
            tm = tim["sets"].get(d, {}).get("settings", {}).get(lo)
            lowp[d] = {"d": dd, "time_pct560": tm["pct560"] if tm else None,
                       "acc_point": dd[0] >= 0, "ci_excl0": dd[1] > 0, "time": bool(tm) and tm["pct560"][0] <= 1.05}
        v["low"] = {"per_set": lowp, "pass": all(lowp[d]["acc_point"] and lowp[d]["time"] for d in SETS) and any(lowp[d]["ci_excl0"] for d in SETS)}
        hip = {}
        for d in SETS:
            dd = acc[d]["diff"][f"{hi} - stock1120"]
            tm = tim["sets"].get(d, {}).get("settings", {}).get(hi)
            hip[d] = {"d": dd, "time_pct1120": tm["pct1120"] if tm else None,
                      "acc": dd[0] >= 0 and dd[1] > -0.02, "time": bool(tm) and tm["pct1120"][0] <= 0.85}
        v["high"] = {"per_set": hip, "pass": all(hip[d]["acc"] and hip[d]["time"] for d in SETS)}
        np_ = int(v["low"]["pass"]) + int(v["high"]["pass"])
        v["verdict"] = "WIN" if np_ == 2 else ("PARTIAL" if np_ == 1 else "NO")
        V[f] = v
    res["verdicts"][dev] = V

# ---------------------------------------------------------------- markdown
L = ["# Single-prefill self-zoom: summary", "",
     "Rule fixed before results (`notes/decisions.md`, \"Single-prefill self-zoom\"). Accuracy: 500 + 500 test questions "
     "(paired with `outputs/results/gated_zoom/test/`; stock and two-pass rows copied from there), ANLS, paired bootstrap "
     f"{args.boot} resamples, 95% CI. Time: PIL image -> first answer token, batch 1, mean over pages of the median of reps; "
     "% of a stock budget with a page-bootstrap CI.", "", "## Verdicts", ""]
for dev, V in res["verdicts"].items():
    L.append(f"Device {dev} ({res['timing'][dev]['gpu']}):")
    for f, v in V.items():
        o = "; ".join(f"p{B} {'OK' if x['ok'] else 'WORSE'} (" + ", ".join(f"{d} {p:+.3f}" for d, p in x["per_set"].items()) + ")" for B, x in v["ordering"].items())
        lo = "; ".join(f"{d}: Δ560 {ci(p['d'])}, time {ci(p['time_pct560'], True)} of Stock-560" for d, p in v["low"]["per_set"].items())
        hi = "; ".join(f"{d}: Δ1120 {ci(p['d'])}, time {ci(p['time_pct1120'], True)} of Stock-1120" for d, p in v["high"]["per_set"].items())
        L.append(f"- **{f}: {v['verdict']}** — ordering check: {o or 'n/a'}; low point {'PASS' if v['low']['pass'] else 'fail'} ({lo}); "
                 f"high point {'PASS' if v['high']['pass'] else 'fail'} ({hi})")
    L.append("")
L += ["## Self-tests", ""]
for k, v in res["selftest"].items():
    L.append(f"- {k}: " + ", ".join(f"{a} {b}" for a, b in v.items()))
L.append("")
for d, S in res["sets"].items():
    L += [f"## {d} (n = {S['n']})", "", "Rows: " + "; ".join(f"{k} {v:.3f}" for k, v in S["rows"].items()), "",
          "| Difference | ANLS [95% CI] |", "|---|---|"]
    for k, v in S["diff"].items():
        L.append(f"| {k} | {ci(v)} |")
    L += ["", "Agreement (per page budget):", ""]
    for B, a in S["agree"].items():
        L.append(f"- p{B}: " + "; ".join(f"{k} {v if not isinstance(v, float) else round(v, 4)}" for k, v in a.items()))
    L.append("")
for dev, tim in res["timing"].items():
    L += [f"## Timing, device {dev}: {tim['gpu']} (code {tim['git']})", ""]
    for d, t in tim["sets"].items():
        L += [f"{d} ({t['pages']} pages; ms):", "",
              "| Setting | prompt tokens | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-560 | % of Stock-1120 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for nm, e in t["settings"].items():
            g = lambda s: f"{e[s]:.1f}" if s in e else "–"
            L.append(f"| {nm} | {g('prompt_tokens')} | {g('pre')} | {g('vision')} | {g('llm')} | {g('band_pre')} | {g('band_vision')} | {g('llm2')} | "
                     f"{e['total']:.1f} | {ci(e['pct560'], True)} | {ci(e['pct1120'], True)} |")
        L += ["", "First-token / band checks: " + "; ".join(f"{k} {v}" for k, v in t["checks"].items()), ""]
    lv = res["llm_vs_tokens"].get(dev, {})
    for kind, e in lv.items():
        L.append(f"LLM stage vs prompt tokens ({kind} stock path): " + "; ".join(f"Stock-{N}: {p['prompt_tokens']:.0f} tokens, {p['llm_ms']:.1f} ms"
                                                                              for N, p in e["per_budget"].items()) +
                 f"; slope {e['slope_ms_per_1000_tokens']:.1f} ms per 1000 tokens, intercept {e['intercept_ms']:.1f} ms, 1120/280 ratio {e['ratio_1120_over_280']:.2f}")
    L.append("")
json.dump(res, open(os.path.join(args.dir, "summary.json"), "w"), indent=1)
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
