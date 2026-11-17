"""Summary and gate verdict for the vision-encoder early exit (scripts/56; rule in notes/decisions.md,
"Vision-encoder early exit", fixed before results). CPU only.

Inputs in DIR: eval/preds.jsonl, timing/raw.jsonl, train/summary.json, calib/best_k.json,
kl/summary.json (optional). Writes DIR/summary.md and DIR/summary.json.
Stock line at time t (per dataset): linear mixture of the two neighbouring stock budgets
(280, 560, 1120) at their measured mean times; clamped to the end budgets outside [t280, t1120].
Usage: python scripts/57_encoder_exit_summary.py --dir outputs/results/encoder_exit
"""
import argparse, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--stored", default="outputs/results/gated_zoom/test/preds.jsonl")
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
SETS = ["InfographicVQA", "DocVQA"]
BUDGETS = [1120, 560]
TRAINED = ("cnn", "tr", "kl")
rng = np.random.default_rng(0)


def load(p):
    return [r for r in map(json.loads, open(p)) if "qid" in r] if os.path.exists(p) else []


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def boot(a, idx):
    a = np.asarray(a, float); m = a[idx].mean(1)
    return (float(a.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def boot_ratio(num, den, idx):
    num, den = np.asarray(num, float), np.asarray(den, float)
    r = num[idx].sum(1) / den[idx].sum(1)
    return (float(num.sum() / den.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)))


def ci(t, pct=False):
    if t is None: return "–"
    if pct: return f"{100 * t[0]:.1f}% [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def family(arm):
    return arm.rstrip("0123456789")


R = load(os.path.join(args.dir, "eval", "preds.jsonl"))
TR = [x for x in map(json.loads, open(os.path.join(args.dir, "timing", "raw.jsonl"))) if "ms" in x] if os.path.exists(os.path.join(args.dir, "timing", "raw.jsonl")) else []
TRAIN, BEST, KLS = jl(os.path.join(args.dir, "train", "summary.json")), jl(os.path.join(args.dir, "calib", "best_k.json")), jl(os.path.join(args.dir, "kl", "summary.json"))
STORED = {(r["ds"], r["qid"]): r for r in load(args.stored)}
ROWS = list(R[0]["rows"]) if R else []
ARMS = {B: [nm.split("@")[0] for nm in ROWS if nm.endswith(f"@{B}")] for B in BUDGETS}
res = {"n": {d: sum(r["ds"] == d for r in R) for d in SETS}, "sets": {}, "timing": {}, "pass": {}, "rows": ROWS}

# ---- timing per set
for d in SETS:
    T = {}
    for t in TR:
        if t["ds"] == d: T.setdefault(t["setting"], {})[t["qid"]] = t
    keys = sorted(T.get("stock@1120", {}))
    if not keys: continue
    idx = rng.integers(0, len(keys), (args.boot, len(keys)))
    tt = {}
    for nm, v in T.items():
        if any(k not in v for k in keys): continue
        tot = [v[k]["ms"]["total"] for k in keys]
        B = int(nm.split("@")[1])
        e = {"pages": len(keys), "total": float(np.mean(tot)),
             "pct_1120": boot_ratio(tot, [T["stock@1120"][k]["ms"]["total"] for k in keys], idx)}
        if f"stock@{B}" in T:
            e["pct_own"] = boot_ratio(tot, [T[f"stock@{B}"][k]["ms"]["total"] for k in keys], idx)
        for st in ("pre", "vision", "layers", "adapter", "llm"):
            e[st] = float(np.mean([v[k]["ms"][st] for k in keys]))
        e["first_token_eq_stock"] = sum(v[k]["first_token"] == T[f"stock@{B}"][k]["first_token"] for k in keys) if f"stock@{B}" in T else None
        e["first_token_stable"] = sum(len(set(v[k]["first_tokens_reps"])) == 1 for k in keys)
        tt[nm] = e
    res["timing"][d] = tt


def stock_line(t, tm, A):
    """Per-question stock line at time t from stock times tm {B: ms} and per-question ANLS A {B: array}."""
    pts = sorted((tm[B], B) for B in (280, 560, 1120))
    if t <= pts[0][0]: return A[pts[0][1]], {"lo": pts[0][1], "hi": pts[0][1], "w_hi": 0.0}
    if t >= pts[-1][0]: return A[pts[-1][1]], {"lo": pts[-1][1], "hi": pts[-1][1], "w_hi": 1.0}
    for (t0, b0), (t1, b1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            w = (t - t0) / (t1 - t0)
            return (1 - w) * A[b0] + w * A[b1], {"lo": b0, "hi": b1, "w_hi": float(w)}


# ---- accuracy per set
for d in SETS:
    rr = [r for r in R if r["ds"] == d]
    n = len(rr)
    if not n: continue
    idx = rng.integers(0, n, (args.boot, n))
    A = lambda nm: np.array([r["rows"][nm]["anls"] for r in rr], float)
    st = {B: A(f"stock@{B}") for B in (280, 560, 1120)}
    tt = res["timing"].get(d, {})
    tm = {B: tt[f"stock@{B}"]["total"] for B in (280, 560, 1120) if f"stock@{B}" in tt}
    S = {"n": n, "anls": {nm: float(A(nm).mean()) for nm in ROWS}, "arms": {}, "stored": {}}
    for B in BUDGETS:
        for arm in ARMS[B]:
            nm = f"{arm}@{B}"
            a = A(nm)
            e = {"anls": float(a.mean()), "d_1120": boot(a - st[1120], idx), "d_560": boot(a - st[560], idx)}
            if B == 560: e["d_280"] = boot(a - st[280], idx)
            if nm in tt and len(tm) == 3:
                line, how = stock_line(tt[nm]["total"], tm, st)
                e["d_line"], e["line"] = boot(a - line, idx), how
                e["time_ms"], e["pct_own"], e["pct_1120"] = tt[nm]["total"], tt[nm].get("pct_own"), tt[nm]["pct_1120"]
            S["arms"][nm] = e
    # CNN - Transformer per k and budget
    S["cnn_minus_tr"] = {}
    for B in BUDGETS:
        for arm in ARMS[B]:
            if arm.startswith("cnn") and f"tr{arm[3:]}@{B}" in ROWS:
                S["cnn_minus_tr"][f"k{arm[3:]}@{B}"] = boot(A(f"{arm}@{B}") - A(f"tr{arm[3:]}@{B}"), idx)
    if KLS and f"kl{KLS['k']}@1120" in ROWS:
        S["kl_minus_cnn"] = {B: boot(A(f"kl{KLS['k']}@{B}") - A(f"cnn{KLS['k']}@{B}"), idx) for B in BUDGETS if f"kl{KLS['k']}@{B}" in ROWS}
    # in-batch stock rows vs the stored gated-zoom rows (batch-1 generation)
    for B in (280, 560, 1120):
        sr = [STORED.get((d, r["qid"]), {}).get("rows", {}).get(f"stock{B}") for r in rr]
        ok = [(r, s) for r, s in zip(rr, sr) if s]
        if ok:
            S["stored"][f"stock@{B}"] = {"n": len(ok), "pred_differs": sum(r["rows"][f"stock@{B}"]["pred"] != s["pred"] for r, s in ok),
                                         "d_anls": float(np.mean([r["rows"][f"stock@{B}"]["anls"] - s["anls"] for r, s in ok]))}
    res["sets"][d] = S

# ---- rule (notes/decisions.md, fixed before results)
for B in BUDGETS:
    for arm in ARMS[B]:
        if arm == "stock": continue
        nm = f"{arm}@{B}"
        per = {}
        for d in SETS:
            e = res["sets"].get(d, {}).get("arms", {}).get(nm, {})
            per[d] = {"above_line": "d_line" in e and e["d_line"][0] > 0, "line_ci": "d_line" in e and e["d_line"][1] > 0,
                      "time": e.get("pct_own") is not None and e["pct_own"][0] <= 0.90,
                      "within_005_of_1120": "d_1120" in e and e["d_1120"][0] >= -0.05}
        p = all(per[d]["above_line"] and per[d]["time"] for d in SETS) and any(per[d]["line_ci"] for d in SETS)
        res["pass"][nm] = {"pass": p, "per_set": per, "trained": family(arm) in TRAINED}
pass_tr = {B: [nm for nm, v in res["pass"].items() if v["pass"] and v["trained"] and nm.endswith(f"@{B}")] for B in BUDGETS}
not_kill = [nm for nm, v in res["pass"].items() if nm.endswith("@1120") and all(v["per_set"][d]["within_005_of_1120"] and v["per_set"][d]["time"] for d in SETS)]
if pass_tr[1120] and pass_tr[560]: verdict = "STRONG GO"
elif pass_tr[1120]: verdict = "GO"
elif not not_kill: verdict = "KILL"
else: verdict = "HOLD"
res.update({"verdict": verdict, "passing_trained": pass_tr, "kill_escape_arms": not_kill,
            "passing_any": [nm for nm, v in res["pass"].items() if v["pass"]], "best_k": BEST, "kl": KLS})

# ---- markdown
L = ["# Vision-encoder early exit: summary", "",
     f"**Gate verdict (rule fixed before results): {verdict}.** Trained arms passing at 1120: {pass_tr[1120] or 'none'}; at 560: {pass_tr[560] or 'none'}. "
     f"Arms at 1120 within 0.05 ANLS of Stock-1120 on both sets at ≤ 90% time: {not_kill or 'none'}. Any arm passing: {res['passing_any'] or 'none'}.", "",
     f"Questions: {res['n']}. Paired bootstrap over questions ({args.boot} resamples, 95% CI); time = PIL image → first token, batch 1, "
     "mean over pages of the median of reps; % with a page bootstrap CI. Stock line = mixture of the neighbouring stock budgets at the arm's measured time (per set).", ""]
if BEST:
    L += [f"Best k for the KL arm (calibration, chosen before the test): **k = {BEST['best_k']}** (feasible at ≤ 90% time: {BEST['feasible']}; "
          f"time ratios {', '.join(f'k{k} {v:.3f}' for k, v in BEST['time_ratio_vs_stock1120'].items())}; calib mean ANLS CNN "
          f"{', '.join(f'k{k} {v:.3f}' for k, v in BEST['calib_mean_anls_cnn'].items())}).", ""]
if KLS:
    L += [f"KL arm: {KLS['rows']} rows, {KLS['steps']} optimizer steps, {KLS['elapsed_s']} s, first KL {KLS['first_kl']:.4f}.", ""]
for B in BUDGETS:
    L += [f"## Budget {B}", "", "| Arm | Set | ANLS | − Stock-1120 | − Stock-560 | " + ("− Stock-280 | " if B == 560 else "") +
          "− stock line (lo/hi, w) | time ms | % of Stock-" + str(B) + " | % of Stock-1120 | vision ms | adapter ms | PASS |",
          "|---|---|---|---|---|" + ("---|" if B == 560 else "") + "---|---|---|---|---|---|---|"]
    for arm in ARMS[B]:
        nm = f"{arm}@{B}"
        for d in SETS:
            e = res["sets"].get(d, {}).get("arms", {}).get(nm)
            if not e: continue
            t = res["timing"].get(d, {}).get(nm, {})
            ln = f"{ci(e['d_line'])} ({e['line']['lo']}/{e['line']['hi']}, {e['line']['w_hi']:.2f})" if "d_line" in e else "–"
            ps = ("**yes**" if res["pass"][nm]["pass"] else "no") if nm in res["pass"] else "ref"
            L.append(f"| {arm} | {d[:4]} | {e['anls']:.3f} | {ci(e['d_1120'])} | {ci(e['d_560'])} | " + (f"{ci(e['d_280'])} | " if B == 560 else "") +
                     f"{ln} | {t.get('total', float('nan')):.1f} | {ci(t.get('pct_own'), True)} | {ci(t.get('pct_1120'), True)} | "
                     f"{t.get('vision', float('nan')):.1f} | {t.get('adapter', float('nan')):.2f} | {ps} |")
    L.append("")
L += ["## CNN − Transformer (paired, same k and budget)", ""]
for d in SETS:
    S = res["sets"].get(d)
    if S: L.append(f"- {d}: " + "; ".join(f"{k} {ci(v)}" for k, v in S["cnn_minus_tr"].items()))
    if S and "kl_minus_cnn" in S: L.append(f"  - KL − feature-only CNN at k = {KLS['k']}: " + "; ".join(f"@{B} {ci(v)}" for B, v in S["kl_minus_cnn"].items()))
L += ["", "## Timing stages (ms, mean over pages)", "", "| Set | Setting | pre | layers | adapter | vision | llm | total | first token = stock (pages) | stable over reps |", "|---|---|---|---|---|---|---|---|---|---|"]
for d, tt in res["timing"].items():
    for nm, e in tt.items():
        L.append(f"| {d[:4]} | {nm} | {e['pre']:.1f} | {e['layers']:.1f} | {e['adapter']:.2f} | {e['vision']:.1f} | {e['llm']:.1f} | {e['total']:.1f} | "
                 f"{e['first_token_eq_stock']}/{e['pages']} | {e['first_token_stable']}/{e['pages']} |")
if TRAIN:
    L += ["", f"## Feature regression (held-out {TRAIN['held']} train-split pages; {TRAIN['steps']} steps, {TRAIN['epochs']} epochs over {TRAIN['pages']} pages, {TRAIN['elapsed_s']} s)", "",
          "Parameters: " + ", ".join(f"{k} {v:,}" for k, v in TRAIN["n_params"].items()), "",
          "| Arm | patch cos @560 | pooled cos @560 | patch cos @1120 | pooled cos @1120 | rel. MSE @1120 |", "|---|---|---|---|---|---|"]
    names = sorted({nm.split("@")[0] for nm in TRAIN["cosine_held"]}, key=lambda s: (int(s.lstrip("abcdefghijklmnopqrstuvwxyz")), s))
    for nm in names:
        a, b = TRAIN["cosine_held"].get(f"{nm}@560", {}), TRAIN["cosine_held"].get(f"{nm}@1120", {})
        L.append(f"| {nm} | {a.get('patch_cos', float('nan')):.4f} | {a.get('pooled_cos', float('nan')):.4f} | {b.get('patch_cos', float('nan')):.4f} | "
                 f"{b.get('pooled_cos', float('nan')):.4f} | {b.get('mse', float('nan')):.4f} |")
L += ["", "## In-batch stock rows vs the stored gated-zoom rows (batch-1 generation)", ""]
for d in SETS:
    S = res["sets"].get(d)
    if S: L.append(f"- {d}: " + "; ".join(f"{k}: {v['pred_differs']}/{v['n']} preds differ, ΔANLS {v['d_anls']:+.4f}" for k, v in S["stored"].items()))
json.dump(res, open(os.path.join(args.dir, "summary.json"), "w"), indent=1)
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
print(f"VERDICT {verdict}")
