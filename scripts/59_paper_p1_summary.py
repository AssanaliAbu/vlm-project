"""Paper P1 + P2 summary (scripts/58; rule and procedure in notes/decisions.md, "P1 + P2 full-scale gated
zoom", fixed before results). CPU only.
  --stage sample      the seeded uniform timing sample (300 + 300 test questions) -> DIR/timing_sample.json
  --stage thresholds  calibration rows -> DIR/thresholds.json: per budget B, the entropy quantiles of the
                      skip-stock first look pooled over the 2 x 1,000 calibration questions that give zoom
                      rates 25 / 50 / 75 % (zoom iff entropy > T; T = np.quantile(H, 1 - r), linear), plus the
                      fine sweep (zoom rates 0.00 .. 0.98 step 0.02); no accuracy is used
  --stage final       eval rows + timing_<dev> rows -> summary.md, summary.json, sweep.csv, sweep.json
Usage: python scripts/59_paper_p1_summary.py --stage final --dir outputs/results/paper_p1
"""
import argparse, csv, glob, hashlib, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["sample", "thresholds", "final"])
ap.add_argument("--dir", required=True)
ap.add_argument("--gate", default="outputs/results/gated_zoom/gate.json", help="F25 thresholds (extra rows only)")
ap.add_argument("--f27", default="outputs/results/prefill_zoom_v2/test/preds.jsonl")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--draws", type=int, default=200)
args = ap.parse_args()
SETS = ["InfographicVQA", "DocVQA"]
NVAL = {"InfographicVQA": 2801, "DocVQA": 5349}
STRIDE = {"InfographicVQA": 5, "DocVQA": 10}
PAGES = [280, 560]
RATES = [25, 50, 75]
SEED_SAMPLE = 20261117


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ======================================================================================= sample
if args.stage == "sample":
    rng = np.random.default_rng(SEED_SAMPLE)
    out = {"seed": SEED_SAMPLE, "procedure": "np.random.default_rng(seed); per set in order InfographicVQA, DocVQA: "
           "rng.permutation(N)[:300] (stream indices j of the full validation set; the first 150 = a uniform sub-sample)",
           "N": NVAL, "j": {d: [int(v) for v in rng.permutation(NVAL[d])[:300]] for d in SETS}}
    p = os.path.join(args.dir, "timing_sample.json")
    os.makedirs(args.dir, exist_ok=True)
    json.dump(out, open(p, "w"), indent=0)
    print(p, sha(p))
    raise SystemExit(0)


def load(p, key):
    return [r for r in map(json.loads, open(p)) if key in r] if os.path.exists(p) else []


# ======================================================================================= thresholds
if args.stage == "thresholds":
    p = os.path.join(args.dir, "calib", "rows.jsonl")
    R = load(p, "src")
    R = list({(r["src"], r["k"]): r for r in R}.values())
    n = {s: sum(r["src"] == s for r in R) for s in ("infographic_vqa", "docvqa")}
    out = {"procedure": "per budget B: H = first-token entropy of the skip-stock first look on the pooled calibration questions; "
                        "T_r = np.quantile(H, 1 - r) (linear interpolation); gate fires (zoom) iff entropy > T_r",
           "calib_rows_sha256": sha(p), "n": n, "T": {}, "calib_zoom_rate": {}, "sweep": {}}
    for B in PAGES:
        H = np.array([r["rows"][f"stock{B}_skip"]["entropy"] for r in R])
        out["T"][str(B)] = {f"g{r}": float(np.quantile(H, 1 - r / 100)) for r in RATES}
        out["calib_zoom_rate"][str(B)] = {g: {"pooled": float((H > T).mean()),
                                              **{s: float((np.array([x["rows"][f"stock{B}_skip"]["entropy"] for x in R if x["src"] == s]) > T).mean())
                                                 for s in n}} for g, T in out["T"][str(B)].items()}
        out["sweep"][str(B)] = [[round(r, 2), float(np.quantile(H, 1 - r))] for r in np.arange(0, 0.99, 0.02)]
    q = os.path.join(args.dir, "thresholds.json")
    json.dump(out, open(q, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n", "T", "calib_zoom_rate")}, indent=1))
    print("thresholds.json sha256", sha(q))
    raise SystemExit(0)

# ======================================================================================= final
rng = np.random.default_rng(0)
THF = os.path.join(args.dir, "thresholds.json")
TH = json.load(open(THF))
G25 = json.load(open(args.gate))
F25T = {int(B): {t: -v for t, v in d.items()} for B, d in G25["T"].items()}        # entropy thresholds (gate.json is on -entropy)
R = load(os.path.join(args.dir, "eval", "preds.jsonl"), "j")
R = {(r["ds"], r["j"]): r for r in R}
res = {"thresholds_sha256": sha(THF), "thresholds": TH["T"], "calib_zoom_rate": TH["calib_zoom_rate"], "f25_entropy_thresholds": F25T,
       "eval_rows": {d: sum(k[0] == d for k in R) for d in SETS}, "selftest": {}, "dedup": None, "acc": {}, "timing": {}, "rule": {}}
for p in sorted(glob.glob(os.path.join(args.dir, "selftest_*", "selftest_summary.json"))):
    res["selftest"][os.path.basename(os.path.dirname(p))] = {k: v for k, v in json.load(open(p)).items() if not k.startswith("example")}
if os.path.exists(os.path.join(args.dir, "calib", "dedup_report.json")):
    res["dedup"] = json.load(open(os.path.join(args.dir, "calib", "dedup_report.json")))
meta_eval = [json.loads(l)["meta"] for l in open(os.path.join(args.dir, "eval", "preds.jsonl")) if l.startswith('{"meta"')]
res["eval_meta"] = [{k: m[k] for k in ("git", "gpu", "torch", "transformers", "torch_threads")} for m in meta_eval]

OPS = [f"g{r}_p{B}" for B in PAGES for r in RATES + [100]]
EXTRA = [f"f25T{t}_p{B}" for B in PAGES for t in ("a", "b")]


def thr(op):
    nm, B = op.split("_p"); B = int(B)
    if nm == "g100": return B, -np.inf
    if nm.startswith("f25"): return B, F25T[B][nm[-1]]
    return B, TH["T"][str(B)][nm]


def subset_mask(d, js, which):
    js = np.asarray(js)
    if which == "full": return np.ones(len(js), bool)
    r = js % STRIDE[d]
    if which == "U": return (r != 0) & (r != 1)
    s_js = sorted(j for j in range(NVAL[d]) if j % STRIDE[d] == 0)[:500]           # the old 500 test questions (F25-F28)
    return np.isin(js, s_js)


def boot_idx(n):
    return rng.integers(0, n, (args.boot, n))


def ci_of(point, samples):
    return [float(point), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def ci(t, pct=False):
    if t is None: return "–"
    if pct: return f"{100 * t[0]:.1f}% [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


# ---- accuracy vectors per dataset (full set), gate decisions per question
D = {}
for d in SETS:
    rows = sorted((r for k, r in R.items() if k[0] == d), key=lambda r: r["j"])
    js = np.array([r["j"] for r in rows])
    A = {nm: np.array([r["rows"][nm]["anls"] for r in rows], float) for nm in ("stock280_skip", "stock560_skip", "stock1120_skip", "mt_p280", "mt_p560")}
    H = {B: np.array([r["rows"][f"stock{B}_skip"]["entropy"] for r in rows]) for B in PAGES + [1120]}
    FIRE, CAS = {}, {}
    for op in OPS + EXTRA:
        B, T = thr(op)
        FIRE[op] = H[B] > T
        A[op] = np.where(FIRE[op], A[f"mt_p{B}"], A[f"stock{B}_skip"])
        CAS[op] = np.where(FIRE[op], A["stock1120_skip"], A[f"stock{B}_skip"])
    D[d] = {"rows": rows, "js": js, "jpos": {int(j): i for i, j in enumerate(js)}, "A": A, "H": H, "FIRE": FIRE, "CAS": CAS}


def random_gate(a_zoom, a_stock, rate, n):
    """Per-question mean ANLS over --draws random gates that zoom round(rate * n) questions."""
    k = int(round(rate * n))
    acc = np.zeros(n)
    g = np.random.default_rng(1)
    for _ in range(args.draws):
        z = np.zeros(n, bool); z[g.choice(n, k, replace=False)] = True
        acc += np.where(z, a_zoom, a_stock)
    return acc / args.draws


# ---- accuracy tables per subset
for which in ("full", "U", "S"):
    res["acc"][which] = {}
    for d in SETS:
        m = subset_mask(d, D[d]["js"], which)
        n = int(m.sum())
        A = {k: v[m] for k, v in D[d]["A"].items()}
        idx = boot_idx(n)
        S = {"n": n, "rows": {k: float(v.mean()) for k, v in A.items()}, "zoom_rate": {}, "diff": {}}
        for op in OPS + EXTRA:
            B, _ = thr(op)
            fire = D[d]["FIRE"][op][m]
            S["zoom_rate"][op] = float(fire.mean())
            cas = D[d]["CAS"][op][m]
            S["diff"][f"{op} - stock cascade"] = ci_of((A[op] - cas).mean(), (A[op] - cas)[idx].mean(1))
            if not op.startswith("g100"):
                rg = random_gate(A[f"mt_p{B}"], A[f"stock{B}_skip"], fire.mean(), n)
                S["diff"][f"{op} - random gate"] = ci_of((A[op] - rg).mean(), (A[op] - rg)[idx].mean(1))
            for ref in ("stock1120_skip", f"stock{B}_skip"):
                S["diff"][f"{op} - {ref}"] = ci_of((A[op] - A[ref]).mean(), (A[op] - A[ref])[idx].mean(1))
            S["rows"][f"cascade_{op}"] = float(cas.mean())
        S["_idx"] = idx
        S["_A"] = A
        S["_m"] = m
        res["acc"][which][d] = S

# ---- S reproduction vs F27
f27 = {(r["ds"], r["qid"]): r for r in load(args.f27, "qid")}
rep = {}
for d in SETS:
    m = subset_mask(d, D[d]["js"], "S")
    rows = [r for r, mm in zip(D[d]["rows"], m) if mm]
    keys = [(d, r["qid"]) for r in rows]
    e = {"n_S": len(rows), "n_matched_F27": sum(k in f27 for k in keys)}
    for nm in ("stock280_skip", "stock560_skip", "stock1120_skip", "mt_p280", "mt_p560"):
        both = [(r, f27[(d, r["qid"])]) for r in rows if (d, r["qid"]) in f27]
        e[nm] = {"pred_equal": sum(a["rows"][nm]["pred"] == b["rows"][nm]["pred"] for a, b in both), "n": len(both),
                 "anls_P1": float(np.mean([a["rows"][nm]["anls"] for a, b in both])), "anls_F27": float(np.mean([b["rows"][nm]["anls"] for a, b in both]))}
    for B in PAGES:
        both = [(r, f27[(d, r["qid"])]) for r in rows if (d, r["qid"]) in f27]
        e[f"entropy{B}_maxabsdiff"] = float(max(abs(a["rows"][f"stock{B}_skip"]["entropy"] + b["rows"][f"stock{B}_skip"]["neg_entropy"]) for a, b in both))
        for t in ("a", "b"):
            op = f"f25T{t}_p{B}"
            T = F25T[B][t]
            p1 = np.mean([a["rows"][f"mt_p{B}"]["anls"] if a["rows"][f"stock{B}_skip"]["entropy"] > T else a["rows"][f"stock{B}_skip"]["anls"] for a, b in both])
            f2 = np.mean([b["rows"][f"mt_p{B}"]["anls"] if b["rows"][f"stock{B}_skip"]["neg_entropy"] < -T else b["rows"][f"stock{B}_skip"]["anls"] for a, b in both])
            e[f"mtg_p{B}_T{t}"] = {"anls_P1": float(p1), "anls_F27": float(f2)}
    rep[d] = e
res["reproduction_S_vs_F27"] = rep


# ---- timing per device
def stock_line(t, t280, t560, t1120, m280, m560, m1120):
    """Mixture of the two neighbouring skip-stock budgets at time t (scripts/57), clamped at both ends; vectorised."""
    w1 = np.clip((t - t280) / (t560 - t280), 0, 1)
    w2 = np.clip((t - t560) / (t1120 - t560), 0, 1)
    return np.where(t <= t560, (1 - w1) * m280 + w1 * m560, (1 - w2) * m560 + w2 * m1120)


SWEEP = []
for tdir in sorted(glob.glob(os.path.join(args.dir, "timing_*"))):
    dev = os.path.basename(tdir).split("_", 1)[1]
    p = os.path.join(tdir, "raw.jsonl")
    rows = load(p, "setting")
    if not rows: continue
    metas = [json.loads(l)["meta"] for l in open(p) if l.startswith('{"meta"')]
    tim = {"gpu": metas[0]["gpu"], "git": sorted({m["git"] for m in metas}), "threads": metas[0]["torch_threads"],
           "thresholds_sha256": sorted({m.get("thresholds_sha256") for m in metas}, key=str), "sets": {}, "points": {}}
    T = {}
    for t in rows:
        T.setdefault((t["ds"], t["j"]), {})[t["setting"]] = t
    BASE = ["stock280", "stock560", "stock1120", "mt_p280", "mt_p560"]
    for which in ("full", "U"):
        for d in SETS:
            keys = sorted(k for k, v in T.items() if k[0] == d and all(s in v for s in BASE) and k[1] in D[d]["jpos"])
            keys = [k for k in keys if subset_mask(d, [k[1]], which)[0]]
            if not keys: continue
            pos = np.array([D[d]["jpos"][k[1]] for k in keys])
            ms = {s: np.array([T[k][s]["ms"]["total"] for k in keys]) for s in BASE}
            m = len(keys)
            tidx = rng.integers(0, m, (args.boot, m))
            tb = {s: v[tidx].mean(1) for s, v in ms.items()}
            st = {"timed": m, "settings": {}}
            for s in BASE + [x for x in ("g50r_p280", "g50r_p560") if all(x in T[k] for k in keys)]:
                v = np.array([T[k][s]["ms"]["total"] for k in keys])
                e = {"total": float(v.mean()), "pct1120": ci_of(v.mean() / ms["stock1120"].mean(), v[tidx].mean(1) / tb["stock1120"])}
                for sg in ("pre", "vision", "llm", "band_pre", "band_vision", "llm2"):
                    if sg in T[keys[0]][s]["ms"]: e[sg] = float(np.mean([T[k][s]["ms"][sg] for k in keys]))
                pt = [T[k][s]["prompt_tokens"] for k in keys if "prompt_tokens" in T[k][s]]
                if pt: e["prompt_tokens"] = float(np.mean(pt))
                if s.startswith("g50r"):
                    B = int(s[-3:])
                    fire = D[d]["FIRE"][f"g50_p{B}"][pos]
                    comp = np.where(fire, ms[f"mt_p{B}"], ms[f"stock{B}"])
                    real_z = np.array([T[k][s]["zoom"] for k in keys], bool)
                    e["real_check"] = {"composed_ms": float(comp.mean()), "real_ms": float(v.mean()), "ratio_real_over_composed": float(v.mean() / comp.mean()),
                                       "within_3pct": bool(abs(v.mean() / comp.mean() - 1) <= 0.03),
                                       "gate_agree_with_stored": int((real_z == fire).sum()), "n": m}
                st["settings"][s] = e
            # composed times of every operating point / cascade on the timed questions
            pts = {}
            for op in OPS + EXTRA:
                B, _ = thr(op)
                fire = D[d]["FIRE"][op][pos]
                t_op = np.where(fire, ms[f"mt_p{B}"], ms[f"stock{B}"])
                t_cas = ms[f"stock{B}"] + fire * ms["stock1120"]
                pts[op] = {"t": t_op, "t_cas": t_cas, "zoom_rate_timed": float(fire.mean())}
            # rule test: point - stock line (time uncertainty in the weight: joint bootstrap of timed and accuracy questions)
            S = res["acc"][which][d]
            A, idx = S["_A"], S["_idx"]
            M = {s: A[s][idx].mean(1) for s in ("stock280_skip", "stock560_skip", "stock1120_skip")}
            t280, t560, t1120 = (ms[s].mean() for s in ("stock280", "stock560", "stock1120"))
            for op in OPS + EXTRA:
                B, _ = thr(op)
                t_op, t_opb = pts[op]["t"].mean(), pts[op]["t"][tidx].mean(1)
                lp = stock_line(t_op, t280, t560, t1120, *(A[s].mean() for s in ("stock280_skip", "stock560_skip", "stock1120_skip")))
                Mop = A[op][idx].mean(1)
                lb = stock_line(t_opb, tb["stock280"], tb["stock560"], tb["stock1120"], M["stock280_skip"], M["stock560_skip"], M["stock1120_skip"])
                lb_fixed = stock_line(t_op, t280, t560, t1120, M["stock280_skip"], M["stock560_skip"], M["stock1120_skip"])
                dl = ci_of(A[op].mean() - lp, Mop - lb)
                dl_fixed = ci_of(A[op].mean() - lp, Mop - lb_fixed)
                bracket = ("clamped to Stock-280" if t_op <= t280 else f"280-560, w560 {(t_op - t280) / (t560 - t280):.2f}" if t_op <= t560
                           else f"560-1120, w1120 {(t_op - t560) / (t1120 - t560):.2f}" if t_op <= t1120 else "clamped to Stock-1120")
                tc = pts[op]["t_cas"]
                st.setdefault("ops", {})[op] = {
                    "anls": float(A[op].mean()), "stockline": float(lp), "bracket": bracket, "d_stockline": dl, "d_stockline_fixed_time_weight": dl_fixed,
                    "pass_set": bool(dl[0] > 0 and dl[1] > 0),
                    "time_ms": float(t_op), "pct1120": ci_of(t_op / t1120, t_opb / tb["stock1120"]),
                    "zoom_rate_timed": pts[op]["zoom_rate_timed"], "zoom_rate_eval": S["zoom_rate"][op],
                    "cascade": {"anls": S["rows"][f"cascade_{op}"], "time_ms": float(tc.mean()), "pct1120": float(tc.mean() / t1120),
                                "d_point_minus_cascade": S["diff"][f"{op} - stock cascade"]}}
            tim["sets"][f"{which}/{d}"] = st
            # sweep (full set only)
            if which == "full":
                for B in PAGES:
                    for r, Tq in TH["sweep"][str(B)] + [[1.0, None]]:
                        fire_all = D[d]["H"][B] > (-np.inf if Tq is None else Tq)
                        fire = fire_all[pos]
                        a_g = np.where(fire_all, D[d]["A"][f"mt_p{B}"], D[d]["A"][f"stock{B}_skip"]).mean()
                        a_c = np.where(fire_all, D[d]["A"]["stock1120_skip"], D[d]["A"][f"stock{B}_skip"]).mean()
                        t_g = np.where(fire, ms[f"mt_p{B}"], ms[f"stock{B}"]).mean()
                        t_c = (ms[f"stock{B}"] + fire * ms["stock1120"]).mean()
                        for kind, a_, t_ in (("gated", a_g, t_g), ("cascade", a_c, t_c)):
                            SWEEP.append({"device": dev, "gpu": tim["gpu"], "dataset": d, "B": B, "kind": kind, "calib_zoom_rate": r,
                                          "threshold_entropy": Tq, "test_zoom_rate": float(fire_all.mean()), "timed_zoom_rate": float(fire.mean()),
                                          "anls": float(a_), "time_ms": float(t_), "pct1120": float(t_ / t1120)})
                for N in (280, 560, 1120):
                    SWEEP.append({"device": dev, "gpu": tim["gpu"], "dataset": d, "B": N, "kind": "stock", "calib_zoom_rate": None, "threshold_entropy": None,
                                  "test_zoom_rate": None, "timed_zoom_rate": None, "anls": float(D[d]["A"][f"stock{N}_skip"].mean()),
                                  "time_ms": float(ms[f"stock{N}"].mean()), "pct1120": float(ms[f"stock{N}"].mean() / t1120)})
    # LLM stage vs prompt tokens (stock rows, all timed questions)
    x, y, per = [], [], {}
    for N in (280, 560, 1120):
        pts_ = [(t["prompt_tokens"], t["ms"]["llm"]) for t in rows if t["setting"] == f"stock{N}"]
        per[str(N)] = {"prompt_tokens": float(np.mean([q[0] for q in pts_])), "llm_ms": float(np.mean([q[1] for q in pts_]))}
        x += [q[0] for q in pts_]; y += [q[1] for q in pts_]
    sl, ic = np.polyfit(np.array(x, float), np.array(y, float), 1)
    tim["llm_vs_tokens_skip_stock"] = {"per_budget": per, "slope_ms_per_1000": float(sl * 1000), "intercept_ms": float(ic)}
    res["timing"][dev] = tim

# ---- rule (full sets), per device and over devices
devs = list(res["timing"])


def time_frac(dev, op, which="full"):
    s = [res["timing"][dev]["sets"][f"{which}/{d}"] for d in SETS]
    return float(np.mean([x["ops"][op]["time_ms"] for x in s]) / np.mean([x["settings"]["stock1120"]["total"] for x in s]))


def verdicts(which):
    out = {"per_device": {}, "overall": None}
    P = {dev: {op: all(res["timing"][dev]["sets"][f"{which}/{d}"]["ops"][op]["pass_set"] for d in SETS) for op in OPS} for dev in devs}
    PS = {dev: {d: {op: res["timing"][dev]["sets"][f"{which}/{d}"]["ops"][op]["pass_set"] for op in OPS} for d in SETS} for dev in devs}
    TF = {dev: {op: time_frac(dev, op, which) for op in OPS} for dev in devs}

    def apart(p, q, dl):
        return all(abs(TF[dv][p] - TF[dv][q]) >= 0.10 for dv in dl)

    def verdict(dl):
        both = [op for op in OPS if all(P[dv][op] for dv in dl)]
        conf = any(apart(p, q, dl) for i, p in enumerate(both) for q in both[i + 1:])
        one_set = any(sum(all(PS[dv][d][op] for dv in dl) for op in OPS) >= 2 for d in SETS)
        return "CONFIRMED" if conf else ("PARTIAL" if (both or one_set) else "FAIL"), both
    for dv in devs:
        v, b = verdict([dv])
        out["per_device"][dv] = {"verdict": v, "passing_points": b, "time_frac_1120": TF[dv],
                                 "pass_per_set": {d: [op for op in OPS if PS[dv][d][op]] for d in SETS}}
    v, b = verdict(devs)
    out["overall"] = {"devices": devs, "verdict": v, "passing_on_all_devices": b}
    return out


if devs:
    res["rule"]["full"] = verdicts("full")
    res["rule"]["U_reported_only"] = verdicts("U")

# ---- write sweep
if SWEEP:
    with open(os.path.join(args.dir, "sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(SWEEP[0]))
        w.writeheader(); w.writerows(SWEEP)
    json.dump(SWEEP, open(os.path.join(args.dir, "sweep.json"), "w"), indent=0)

# ---- markdown
for which in res["acc"]:
    for d in SETS:
        for k in ("_idx", "_A", "_m"):
            res["acc"][which][d].pop(k, None)
L = ["# Paper P1 + P2: full-scale single-prefill gated zoom: summary", "",
     f"Eval rows: {res['eval_rows']} (expected {NVAL}). Eval code: {sorted({m['git'] for m in res['eval_meta']})}, GPU {sorted({m['gpu'] for m in res['eval_meta']})}.",
     f"Thresholds (`thresholds.json`, sha256 `{res['thresholds_sha256']}`), entropy, zoom iff entropy > T: {TH['T']}.",
     f"Accuracy: full validation sets, paired bootstrap {args.boot} resamples, 95% CI. Time: seeded random sample, PIL image -> first token of the final answer, "
     "batch 1, median of 3; gated time per question = stock time at B if the gate does not fire, else mt_pB time. "
     "Stock line CI: joint bootstrap of accuracy and timed questions (time uncertainty in the weight).", ""]
if devs:
    R_ = res["rule"]["full"]
    L += [f"## Verdict (rule fixed before results): **{R_['overall']['verdict']}** (devices {', '.join(devs)})", "",
          f"Points passing on all devices: {R_['overall']['passing_on_all_devices'] or 'none'}."]
    for dv, e in R_["per_device"].items():
        L.append(f"- Device {dv} ({res['timing'][dv]['gpu']}): **{e['verdict']}**; passing points {e['passing_points'] or 'none'}; "
                 f"passing per set: {e['pass_per_set']}")
    U_ = res["rule"]["U_reported_only"]
    L += ["", f"Reported only, sub-set U: overall {U_['overall']['verdict']}; " + "; ".join(f"device {dv} {e['verdict']} {e['passing_points']}" for dv, e in U_["per_device"].items()), ""]
    for which in ("full", "U"):
        for dv, tim in res["timing"].items():
            L += [f"### {which}: device {dv} ({tim['gpu']}, code {tim['git']})", "",
                  "| Point | set | ANLS | stock line (bracket) | − stock line [CI] | (fixed-time-weight CI) | time % Stock-1120 | zoom rate eval / timed | cascade ANLS, time % | point − cascade | point − random gate | pass |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for op in OPS + EXTRA:
                for d in SETS:
                    e = tim["sets"][f"{which}/{d}"]["ops"][op]
                    rg = res["acc"][which][d]["diff"].get(f"{op} - random gate")
                    L.append(f"| {op} | {d} | {e['anls']:.4f} | {e['stockline']:.4f} ({e['bracket']}) | {ci(e['d_stockline'])} | {ci(e['d_stockline_fixed_time_weight'])} | "
                             f"{ci(e['pct1120'], True)} | {e['zoom_rate_eval']:.3f} / {e['zoom_rate_timed']:.3f} | {e['cascade']['anls']:.4f}, {100 * e['cascade']['pct1120']:.1f}% | "
                             f"{ci(e['cascade']['d_point_minus_cascade'])} | {ci(rg)} | {'**PASS**' if e['pass_set'] else 'no'} |")
            L.append("")
L += ["## Accuracy rows", ""]
for which, SS in res["acc"].items():
    for d, S in SS.items():
        L += [f"### {which} / {d} (n = {S['n']})", "", "Rows: " + "; ".join(f"{k} {v:.4f}" for k, v in S["rows"].items()), "",
              "Zoom rates: " + "; ".join(f"{k} {v:.3f}" for k, v in S["zoom_rate"].items()), "",
              "| Difference | ANLS [95% CI] |", "|---|---|"] + [f"| {k} | {ci(v)} |" for k, v in S["diff"].items()] + [""]
L += ["## Calibration zoom rates (thresholds) vs realised test zoom rates (full sets)", "", "| point | T (entropy) | calib pooled | calib Info / Doc | test Info | test Doc |", "|---|---|---|---|---|---|"]
for B in PAGES:
    for r in RATES:
        g = f"g{r}"; cz = TH["calib_zoom_rate"][str(B)][g]
        L.append(f"| {g}_p{B} | {TH['T'][str(B)][g]:.4f} | {cz['pooled']:.3f} | {cz['infographic_vqa']:.3f} / {cz['docvqa']:.3f} | "
                 f"{res['acc']['full']['InfographicVQA']['zoom_rate'][f'{g}_p{B}']:.3f} | {res['acc']['full']['DocVQA']['zoom_rate'][f'{g}_p{B}']:.3f} |")
L += ["", "## Reproduction on S (the old 500 + 500) against F27", "", "```", json.dumps(rep, indent=1), "```", ""]
for dv, tim in res["timing"].items():
    L += [f"## Timing, device {dv}: {tim['gpu']} (code {tim['git']}, threads {tim['threads']})", ""]
    for key, st in tim["sets"].items():
        if not key.startswith("full/"): continue
        L += [f"{key} ({st['timed']} timed questions, ms):", "", "| Setting | pre | vision | llm | band pre | band vision | llm2 | total | % Stock-1120 | prompt tokens |", "|---|---|---|---|---|---|---|---|---|---|"]
        for nm, e in st["settings"].items():
            g = lambda s: f"{e[s]:.1f}" if s in e else "–"
            L.append(f"| {nm} | {g('pre')} | {g('vision')} | {g('llm')} | {g('band_pre')} | {g('band_vision')} | {g('llm2')} | {e['total']:.1f} | {ci(e['pct1120'], True)} | {g('prompt_tokens')} |")
        for nm, e in st["settings"].items():
            if "real_check" in e: L.append(f"\nReal execution check {nm}: " + json.dumps(e["real_check"]))
        L.append("")
    lv = tim["llm_vs_tokens_skip_stock"]
    L += ["LLM stage vs prompt tokens (stock rows): " + "; ".join(f"Stock-{N}: {p['prompt_tokens']:.0f} tokens, {p['llm_ms']:.1f} ms" for N, p in lv["per_budget"].items())
          + f"; slope {lv['slope_ms_per_1000']:.1f} ms per 1000 tokens, intercept {lv['intercept_ms']:.1f} ms", ""]
L += ["## Dedup (calibration set)", "", "```", json.dumps(res["dedup"], indent=1), "```", "", "## Self-tests", ""]
L += [f"- {k}: " + json.dumps(v) for k, v in res["selftest"].items()]
json.dump(res, open(os.path.join(args.dir, "summary.json"), "w"), indent=1, default=float)
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
