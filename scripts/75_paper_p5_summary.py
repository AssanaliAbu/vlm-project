"""Paper P5 ablation table: summary of scripts/74 (procedure in notes/decisions.md, "P5 ablation table" and the P5
implementation entry; no verdict, every row is reported). CPU only.
  --stage final  DIR/eval/preds.jsonl (+ DIR/timing_a/raw.jsonl, DIR/selftest_a) -> DIR/summary.md, DIR/summary.json
  --stage smoke  DIR/smoke/eval/preds.jsonl: reproduction check against P1 and seconds per question per row (projection)
Every accuracy CI twice: (c) paired cluster bootstrap over images (image keys of P1, outputs/results/paper_p1/image_keys.json)
and (q) paired bootstrap over questions; 2,000 resamples; 95% percentile intervals; differences are row minus method row.
Usage: python scripts/75_paper_p5_summary.py --stage final --dir outputs/results/paper_p5
"""
import argparse, glob, hashlib, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["final", "smoke"])
ap.add_argument("--dir", required=True)
ap.add_argument("--p1", default="outputs/results/paper_p1")
ap.add_argument("--gate1", default="outputs/results/fovea_gates/gate1/eval/preds.jsonl")
ap.add_argument("--gated", default="outputs/results/gated_zoom/test/preds.jsonl")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--draws", type=int, default=200)
ap.add_argument("--n-questions", type=int, default=1000, help="smoke: questions of the full run (projection)")
args = ap.parse_args()
SETS = ["InfographicVQA", "DocVQA"]
SHORT = {"InfographicVQA": "InfoVQA", "DocVQA": "DocVQA"}
PAGES = [280, 560]
RATES = [25, 50, 75]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load(p, key):
    return [r for r in map(json.loads, open(p)) if key in r] if os.path.exists(p) else []


def metas(p):
    return [json.loads(l)["meta"] for l in open(p) if l.startswith('{"meta"')] if os.path.exists(p) else []


P1 = {(r["ds"], r["j"]): r for r in load(os.path.join(args.p1, "eval", "preds.jsonl"), "j")}
CHECK_ROWS = [f"stock{B}_skip" for B in PAGES] + [f"mt_p{B}" for B in PAGES] + ["stock1120_skip"]


def reproduction(R):
    """Method rows of P5 against P1's stored rows for the same (dataset, j)."""
    out = {}
    for d in SETS:
        rs = [r for r in R if r["ds"] == d]
        e = {"n": len(rs), "in_P1": sum((d, r["j"]) in P1 for r in rs)}
        for nm in CHECK_ROWS:
            pairs = [(r["rows"][nm], P1[(d, r["j"])]["rows"][nm]) for r in rs if (d, r["j"]) in P1]
            e[nm] = {"pred_equal": sum(a["pred"] == b["pred"] for a, b in pairs), "first_tok_equal": sum(a["first_tok"] == b["first_tok"] for a, b in pairs),
                     "anls_P5": float(np.mean([a["anls"] for a, _ in pairs])) if pairs else None, "anls_P1": float(np.mean([b["anls"] for _, b in pairs])) if pairs else None}
            if nm.startswith("stock") and "entropy" in pairs[0][1]:
                e[nm]["entropy_equal"] = sum(a["entropy"] == b["entropy"] for a, b in pairs)
            if nm.startswith("stock") and "band_start" in pairs[0][1]:
                e[nm]["band_equal"] = sum([a["band_start"], a["band_rows"]] == [b["band_start"], b["band_rows"]] for a, b in pairs)
        out[d] = e
    out["exact"] = all(out[d][nm]["pred_equal"] == out[d]["n"] == out[d]["in_P1"] for d in SETS for nm in CHECK_ROWS)
    return out


# ======================================================================================= smoke
if args.stage == "smoke":
    p = os.path.join(args.dir, "smoke", "eval", "preds.jsonl")
    R = list({(r["ds"], r["j"]): r for r in load(p, "j")}.values())
    rep = reproduction(R)
    sec = {}
    for r in R:
        for nm, v in r["rows"].items():
            sec.setdefault(nm, []).append(v.get("sec", 0.0))
    per_row = {k: float(np.mean(v)) for k, v in sec.items()}
    per_q = float(sum(per_row.values()))
    tim = load(os.path.join(args.dir, "smoke", "timing", "raw.jsonl"), "setting")
    out = {"n": len(R), "reproduction": rep, "sec_per_row": per_row, "sec_per_question": per_q,
           "eval_projection_h": per_q * args.n_questions / 3600, "timing_rows": len(tim)}
    if tim:
        tq = {}
        for t in tim: tq.setdefault((t["ds"], t["j"]), 0.0); tq[(t["ds"], t["j"])] += sum(v for k, v in t["ms"].items() if k == "total") / 1000
        out["timing_sec_per_question_per_rep"] = float(np.mean(list(tq.values())))
    json.dump(out, open(os.path.join(args.dir, "smoke", "smoke_summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
    raise SystemExit(0)

# ======================================================================================= final
R = list({(r["ds"], r["j"]): r for r in load(os.path.join(args.dir, "eval", "preds.jsonl"), "j")}.values())
R.sort(key=lambda r: (SETS.index(r["ds"]), r["j"]))
_k = json.load(open(os.path.join(args.p1, "image_keys.json")))
KEYS = {(d, r["j"]): r["key"] for d, s in _k["sets"].items() for r in s["rows"]}
TH = json.load(open(os.path.join(args.p1, "thresholds.json")))
CAL = list({(r["src"], r["k"]): r for r in load(os.path.join(args.p1, "calib", "rows.jsonl"), "src")}.values())
res = {"eval_rows": {d: sum(r["ds"] == d for r in R) for d in SETS}, "eval_meta": [{k: m.get(k) for k in ("git", "gpu", "torch", "transformers", "torch_threads")}
                                                                                  for m in metas(os.path.join(args.dir, "eval", "preds.jsonl"))],
       "image_keys_sha256": sha(os.path.join(args.p1, "image_keys.json")), "thresholds_sha256": sha(os.path.join(args.p1, "thresholds.json")),
       "reproduction_vs_P1": reproduction(R), "images": {}, "acc": {}, "timing": {}, "gate": {}, "checks": {}, "selftest": {}}
for p in sorted(glob.glob(os.path.join(args.dir, "selftest_*", "selftest_summary.json"))):
    res["selftest"][os.path.basename(os.path.dirname(p))] = {k: v for k, v in json.load(open(p)).items() if not k.startswith("example")}


class Boot:
    """scripts/59 Boot: q = questions with replacement; c = images with replacement, all their questions."""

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
            self.members = [np.nonzero(self.cid == c)[0] for c in range(self.nc)]

    def means(self, v):
        v = np.asarray(v, float)
        if self.scheme == "q":
            return v[self.idx].mean(1)
        return np.bincount(self.cid, weights=v, minlength=self.nc)[self.idx].sum(1) / self.den

    def samples(self):
        """question-index arrays of the resamples (for statistics that are not means, e.g. AUROC)."""
        for b in range(args.boot):
            yield self.idx[b] if self.scheme == "q" else np.concatenate([self.members[c] for c in self.idx[b]])


def ci_of(point, samples):
    return [float(point), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def fci(t, pct=False, ms=False):
    if t is None: return "–"
    if pct: return f"{100 * t[0]:.1f}% [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    if ms: return f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


SCH = ["c", "q"]
BT = {}
for d in SETS:
    rs = [r for r in R if r["ds"] == d]
    img = np.array([KEYS[(d, r["j"])] for r in rs])
    res["images"][d] = {"questions": len(rs), "images": int(len(set(img)))}
    BT[d] = {sc: Boot(sc, len(rs), img if sc == "c" else None) for sc in SCH}
rows_all = sorted({nm for r in R for nm in r["rows"]})
A = {d: {nm: np.array([r["rows"][nm]["anls"] for r in R if r["ds"] == d], float) for nm in rows_all} for d in SETS}


def acc_cell(d, nm, ref):
    e = {"anls": float(A[d][nm].mean()), "n": int(len(A[d][nm]))}
    if ref is not None and ref != nm:
        dv = A[d][nm] - A[d][ref]
        for sc in SCH:
            e[f"d_{sc}"] = ci_of(dv.mean(), BT[d][sc].means(dv))
    return e


def field_mean(d, nm, key):
    v = [r["rows"][nm].get(key) for r in R if r["ds"] == d]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def same_band(d, nm, B):
    m = f"mt_p{B}"
    v = [[r["rows"][nm].get("band_start"), r["rows"][nm].get("band_rows")] == [r["rows"][m]["band_start"], r["rows"][m]["band_rows"]] for r in R if r["ds"] == d]
    return float(np.mean(v))


GROUPS = {
    "A": ("band source", lambda B: [(f"mt_p{B}", "layer 29 (method)"), (f"A_l23_p{B}", "layer 23"), (f"A_l35_p{B}", "layer 35"), (f"A_l41_p{B}", "layer 41"),
                                    (f"A_rand_p{B}", "random band (seeded)"), (f"A_centre_p{B}", "centre band"), (f"A_or1120_p{B}", "Stock-1120 attention (upper bound)")]),
    "B": ("band size", lambda B: [(f"B_f12_p{B}", "12.5% of the rows"), (f"mt_p{B}", "25% (method)"), (f"B_f50_p{B}", "50% of the rows")]),
    "C": ("band budget (band density)", lambda B: [(f"C_d280_p{B}", "band at Stock-280 density"), (f"C_d560_p{B}", "band at Stock-560 density"),
                                                   (f"mt_p{B}", "band at 1120 density (method)")]),
    "D": ("continuation", lambda B: [(f"mt_p{B}", "c1 empty model turn (method)"), (f"D_c2_p{B}", "c2 fixed phrase"), (f"D_c3_p{B}", "c3 first-look answer")]),
    "E": ("mechanism", lambda B: [(f"E_ts_p{B}", "two-pass zoom (second LLM pass)"), (f"E_noskip_p{B}", "single prefill, no layer skip"),
                                  (f"mt_p{B}", "single prefill with the skip (method)")]),
}
STOCK_E = lambda N: [(f"stock{N}_hf", "plain HF generate path"), (f"stock{N}_trim", "trimmed path"), (f"stock{N}_skip", "trimmed + skip path (method's stock rows)")]
for g, (title, fn) in GROUPS.items():
    res["acc"][g] = {}
    for B in PAGES:
        for nm, lab in fn(B):
            if nm not in rows_all: continue
            res["acc"][g][nm] = {"label": lab, "B": B, **{d: {**acc_cell(d, nm, f"mt_p{B}"), "tokens": field_mean(d, nm, "tokens"),
                                                             "same_band_as_method": same_band(d, nm, B) if g in "AB" else None,
                                                             "reused_rows": sum(bool(r["rows"][nm].get("reused")) for r in R if r["ds"] == d)} for d in SETS}}
res["acc"]["E_stock"] = {}
for N in (280, 560, 1120):
    for nm, lab in STOCK_E(N):
        if nm in rows_all:
            res["acc"]["E_stock"][nm] = {"label": lab, "N": N, **{d: acc_cell(d, nm, f"stock{N}_skip") for d in SETS}}

# ---- checks reported (not part of anything)
chk = {}
for d in SETS:
    rs = [r for r in R if r["ds"] == d]
    e = {}
    for B in PAGES:
        if all(f"E_noskip_p{B}" in r["rows"] for r in rs):
            e[f"E_noskip_p{B}"] = {"band_eq_method": sum(r["rows"][f"E_noskip_p{B}"]["band_eq_method"] for r in rs),
                                   "step1_first_tok_eq_skip": sum(r["rows"][f"E_noskip_p{B}"]["step1_first_tok_eq_skip"] for r in rs),
                                   "step1_max_abs_dlogit_max": max(r["rows"][f"E_noskip_p{B}"]["step1_max_abs_dlogit"] for r in rs), "n": len(rs)}
        if all(f"D_c3_p{B}" in r["rows"] for r in rs):
            e[f"D_c3_p{B}_errors"] = sum("error" in r["rows"][f"D_c3_p{B}"] for r in rs)
    chk[d] = e
G1 = {(r["ds"], r["qid"]): r for r in load(args.gate1, "qid")}
GZ = {(r["ds"], r["qid"]): r for r in load(args.gated, "qid")}


def np_band(sc, cw, f=0.25):
    ch = len(sc); k = min(ch, max(1, round(f * ch)))
    s = int(np.argmax([sum(sc[i:i + k]) for i in range(ch - k + 1)]))
    return [s, k]


for d in SETS:
    rs = [r for r in R if r["ds"] == d]
    m = [(r, G1[(d, r["qid"])]) for r in rs if (d, r["qid"]) in G1 and "oracle_scores" in G1[(d, r["qid"])]]
    chk[d]["or1120_band_eq_gate1_stored"] = {"n": len(m), "equal": sum(r["bands"]["or1120"] == np_band(np.array(g["oracle_scores"]).reshape(g["grid_cells"][1], g["grid_cells"][0]).sum(1).tolist(), g["grid_cells"][0])
                                                                      for r, g in m)}
    mz = [(r, GZ[(d, r["qid"])]) for r in rs if (d, r["qid"]) in GZ]
    chk[d]["trim_eq_gated_zoom_stock_generate"] = {f"stock{N}": sum(r["rows"][f"stock{N}_trim"]["pred"] == g["rows"][f"stock{N}"]["pred"] for r, g in mz)
                                                   for N in (280, 560, 1120) if all(f"stock{N}_trim" in r["rows"] for r, _ in mz)}
    chk[d]["E_ts_eq_gated_zoom_ts"] = {f"p{B}": sum(r["rows"][f"E_ts_p{B}"]["pred"] == g["rows"][f"ts_p{B}_f25_a{B}"]["pred"] for r, g in mz)
                                       for B in PAGES if all(f"E_ts_p{B}" in r["rows"] for r, _ in mz)}
    chk[d]["matched_gated_zoom"] = len(mz)
res["checks"] = chk


# ---- (F) gate signal
def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0: return float("nan")
    order = np.argsort(s, kind="mergesort")
    rk = np.empty(len(s)); rk[order] = np.arange(1, len(s) + 1)
    _, inv = np.unique(s, return_inverse=True)
    rk = (np.bincount(inv, rk) / np.bincount(inv))[inv]
    return float((rk[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


SIG = ["entropy", "maxp", "margin", "random"]
SCORE = {"entropy": lambda v: v, "maxp": lambda v: -v, "margin": lambda v: -v}          # higher = less confident = zoom
gate = {"procedure": "AUROC: positives = first-look (stock_skip) ANLS < 0.5, score = low confidence (entropy, -max prob, -margin, seeded uniform). "
                     "Gated rows: zoom answer mt_pB if the gate fires, else stock_skip. Thresholds (primary): P1's procedure on P1's 1,000 + 1,000 "
                     "train-split calibration rows, pooled, zoom rate r: entropy > quantile(H, 1 - r) (= thresholds.json), max prob / margin < quantile(signal, r); "
                     "random = exactly round(r n) zoomed questions per set, mean over 200 draws. Matched-rate rows (reported only): every signal at "
                     "exactly round(r n) zoomed questions per set by its own test ranking.", "thresholds": {}, "auroc": {}, "gated": {}, "gated_matched": {}}
for B in PAGES:
    T = {}
    for sg in ("entropy", "maxp", "margin"):
        cv = np.array([c["rows"][f"stock{B}_skip"][sg] for c in CAL])
        T[sg] = {r: float(np.quantile(cv, 1 - r / 100)) if sg == "entropy" else float(np.quantile(cv, r / 100)) for r in RATES}
    T["entropy_thresholds_json"] = {r: TH["T"][str(B)][f"g{r}"] for r in RATES}
    T["entropy_equal_thresholds_json"] = all(T["entropy"][r] == TH["T"][str(B)][f"g{r}"] for r in RATES)
    gate["thresholds"][str(B)] = T
    for d in SETS:
        rs = [r for r in R if r["ds"] == d]
        n = len(rs)
        st = np.array([r["rows"][f"stock{B}_skip"]["anls"] for r in rs]); zm = np.array([r["rows"][f"mt_p{B}"]["anls"] for r in rs])
        y = st < 0.5
        sv = {sg: np.array([r["rows"][f"stock{B}_skip"][sg] for r in rs]) for sg in ("entropy", "maxp", "margin")}
        rng = np.random.default_rng(7)
        sv["random"] = rng.random(n)
        sc_ = {sg: (SCORE[sg](sv[sg]) if sg != "random" else sv[sg]) for sg in SIG}
        key = f"{d}/p{B}"
        gate["auroc"][key] = {"positives": int(y.sum()), "n": n}
        for sg in SIG:
            a = auroc(sc_[sg], y)
            e = {"auroc": a}
            for scm in SCH:
                diffs, vals = [], []
                for idx in BT[d][scm].samples():
                    v = auroc(sc_[sg][idx], y[idx]); vals.append(v)
                    if sg != "entropy": diffs.append(v - auroc(sc_["entropy"][idx], y[idx]))
                e[f"ci_{scm}"] = ci_of(a, np.array(vals))
                if sg != "entropy": e[f"d_vs_entropy_{scm}"] = ci_of(a - auroc(sc_["entropy"], y), np.array(diffs))
            gate["auroc"][key][sg] = e
        gate["gated"][key], gate["gated_matched"][key] = {}, {}
        for r in RATES:
            g_rows, gm_rows = {}, {}
            for sg in ("entropy", "maxp", "margin"):
                fire = sv[sg] > T[sg][r] if sg == "entropy" else sv[sg] < T[sg][r]
                g_rows[sg] = (np.where(fire, zm, st), float(fire.mean()))
                kz = int(round(r / 100 * n))
                fm = np.zeros(n, bool); fm[np.argsort(-sc_[sg], kind="mergesort")[:kz]] = True
                gm_rows[sg] = (np.where(fm, zm, st), float(fm.mean()))
            kz = int(round(r / 100 * n)); acc = np.zeros(n); g = np.random.default_rng(1)
            for _ in range(args.draws):
                z = np.zeros(n, bool); z[g.choice(n, kz, replace=False)] = True; acc += np.where(z, zm, st)
            g_rows["random"] = gm_rows["random"] = (acc / args.draws, kz / n)
            for tgt, rows_ in ((gate["gated"][key], g_rows), (gate["gated_matched"][key], gm_rows)):
                ent = rows_["entropy"][0]
                tgt[str(r)] = {sg: {"anls": float(v.mean()), "zoom_rate": zr, **({f"d_vs_entropy_{scm}": ci_of((v - ent).mean(), BT[d][scm].means(v - ent)) for scm in SCH}
                                                                               if sg != "entropy" else {})} for sg, (v, zr) in rows_.items()}
        # P1 cross-check: the entropy gate at P1's thresholds on S equals P1's gated rows on the same questions
        p1v = np.array([np.where(P1[(d, r["j"])]["rows"][f"stock{B}_skip"]["entropy"] > TH["T"][str(B)]["g50"], P1[(d, r["j"])]["rows"][f"mt_p{B}"]["anls"],
                                 P1[(d, r["j"])]["rows"][f"stock{B}_skip"]["anls"]) for r in rs if (d, r["j"]) in P1])
        gate["gated"][key]["g50_entropy_P1_rows"] = float(p1v.mean()) if len(p1v) else None
res["gate"] = gate

# ---- timing (device a)
TIMED_REF = {}
for tdir in sorted(glob.glob(os.path.join(args.dir, "timing_*"))):
    dev = os.path.basename(tdir).split("_", 1)[1]
    p = os.path.join(tdir, "raw.jsonl")
    rows = load(p, "setting")
    if not rows: continue
    mt = metas(p)
    tim = {"gpu": mt[0]["gpu"], "git": sorted({m["git"] for m in mt}), "threads": mt[0]["torch_threads"], "sample_sha256": sorted({m.get("sample_sha256") for m in mt}, key=str), "sets": {}}
    T = {}
    for t in rows:
        T.setdefault((t["ds"], t["j"]), {})[t["setting"]] = t
    settings = list(dict.fromkeys(t["setting"] for t in rows))
    for d in SETS:
        keys = sorted(k for k, v in T.items() if k[0] == d and all(s in v for s in settings))
        if not keys: continue
        cl = np.array([KEYS[k] for k in keys])
        bt = Boot("c", len(keys), cl, seed=2)
        ms = {s: np.array([T[k][s]["ms"]["total"] for k in keys]) for s in settings}
        ref = ms["stock1120_skip"]
        st = {"timed": len(keys), "images": int(len(set(cl))), "settings": {}}
        for s in settings:
            e = {"total": float(ms[s].mean()), "pct1120": ci_of(ms[s].mean() / ref.mean(), bt.means(ms[s]) / bt.means(ref))}
            for sg in ("pre", "vision", "llm", "band_pre", "band_vision", "llm2"):
                if sg in T[keys[0]][s]["ms"]: e[sg] = float(np.mean([T[k][s]["ms"][sg] for k in keys]))
            pt = [T[k][s].get("prompt_tokens") for k in keys if T[k][s].get("prompt_tokens") is not None]
            if pt: e["prompt_tokens"] = float(np.mean(pt))
            tk = [T[k][s].get("tokens") for k in keys if T[k][s].get("tokens") is not None]
            if tk: e["tokens"] = float(np.mean(tk))
            rf = (f"mt_p{s.rsplit('_p', 1)[1]}" if "_p" in s else f"stock{s[5:].split('_')[0]}_skip")
            if rf in ms and rf != s:
                dv = ms[s] - ms[rf]
                e["ref"] = rf
                e["d_ms_vs_ref"] = ci_of(dv.mean(), bt.means(dv))
            st["settings"][s] = e
        tim["sets"][d] = st
    res["timing"][dev] = tim

# ---- markdown
DEV = "a" if "a" in res["timing"] else (next(iter(res["timing"])) if res["timing"] else None)


def tcell(nm, d):
    if DEV is None or d not in res["timing"][DEV]["sets"] or nm not in res["timing"][DEV]["sets"][d]["settings"]: return "–"
    e = res["timing"][DEV]["sets"][d]["settings"][nm]
    s = f"{e['total']:.1f} ms ({fci(e['pct1120'], pct=True)})"
    if "d_ms_vs_ref" in e: s += f"; Δ {fci(e['d_ms_vs_ref'], ms=True)} ms"
    return s


rp = res["reproduction_vs_P1"]
L = ["# Paper P5: ablation table (single-prefill gated zoom, frozen Gemma 4 E4B): summary", "",
     f"Eval rows {res['eval_rows']} (S = the first 500 of j % STRIDE == 0 per set); code {sorted({m['git'] for m in res['eval_meta']})}, GPU {sorted({m['gpu'] for m in res['eval_meta']})}. "
     f"Distinct images: {json.dumps(res['images'])}. No verdict: every row is reported.",
     "ANLS cells: row ANLS, then row minus the method row (Δ) with the paired 95% CI of the **image-cluster bootstrap** (c, 2,000 resamples); "
     "question-level (q) CIs in the second table of each group. Time (device a, the first N per set of P1's timing sample (N in the timing section below), batch 1, "
     "5 warm-ups, median of 3): mean ms, % of Stock-1120 (skip path) with an image-cluster CI over the timed questions, and the paired time difference "
     "to the method row (zoom rows) or to the same budget's trimmed + skip stock row (stock rows).", "",
     f"**Method rows equal to P1's stored rows over the full run (S):** exact = **{rp['exact']}**. " + "; ".join(
         f"{SHORT[d]}: " + ", ".join(f"{nm} {rp[d][nm]['pred_equal']}/{rp[d]['n']}" for nm in CHECK_ROWS) for d in SETS), ""]
COLS = [(d, B) for B in PAGES for d in SETS]
for g, (title, fn) in GROUPS.items():
    if not any(nm in rows_all for B in PAGES for nm, _ in fn(B) if not nm.startswith("mt_")):
        L += [f"## ({g}) {title}: not run in this scope", ""]
        continue
    L += [f"## ({g}) {title}", "", "| Row | " + " | ".join(f"{SHORT[d]} p{B}" for d, B in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    labels = list(dict.fromkeys(lab for _, lab in fn(280)))
    for i, lab in enumerate(labels):
        cells = []
        for d, B in COLS:
            nm = fn(B)[i][0]
            e = res["acc"][g].get(nm, {}).get(d)
            if e is None: cells.append("–"); continue
            cells.append(f"{e['anls']:.4f}" + (f" ({fci(e['d_c'])})" if "d_c" in e else " (method)"))
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L += ["", "Question-level CIs (q) of Δ, and mean image tokens (page + band) / share of questions with the method's band:", "",
          "| Row | " + " | ".join(f"{SHORT[d]} p{B}" for d, B in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for i, lab in enumerate(labels):
        cells = []
        for d, B in COLS:
            nm = fn(B)[i][0]
            e = res["acc"][g].get(nm, {}).get(d)
            if e is None: cells.append("–"); continue
            tk = f"{e['tokens']:.0f} tok" if e.get("tokens") else ""
            sb = f", same band {100 * e['same_band_as_method']:.0f}%" if e.get("same_band_as_method") is not None else ""
            cells.append((fci(e["d_q"]) if "d_q" in e else "method") + f"; {tk}{sb}")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    if g in "BE":
        L += ["", f"Time ({g}), device {DEV} ({res['timing'][DEV]['gpu'] if DEV else '–'}):", "",
              "| Row | " + " | ".join(f"{SHORT[d]} p{B}" for d, B in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
        for i, lab in enumerate(labels):
            L.append(f"| {lab} | " + " | ".join(tcell(fn(B)[i][0], d) for d, B in COLS) + " |")
    L.append("")
L += ["## (E) mechanism, stock rows (Δ = row minus the same budget's trimmed + skip row)", "",
      "| Row | " + " | ".join(f"{SHORT[d]} {N}" for N in (280, 560, 1120) for d in SETS) + " |", "|---" * 7 + "|"]
for i, lab in enumerate(["plain HF generate path", "trimmed path", "trimmed + skip path (method's stock rows)"]):
    cells = []
    for N in (280, 560, 1120):
        for d in SETS:
            e = res["acc"]["E_stock"].get(STOCK_E(N)[i][0], {}).get(d)
            cells.append("–" if e is None else f"{e['anls']:.4f}" + (f" (c {fci(e['d_c'])}; q {fci(e['d_q'])})" if "d_c" in e else ""))
    L.append(f"| {lab} | " + " | ".join(cells) + " |")
L += ["", f"Time, device {DEV}:", "", "| Row | " + " | ".join(f"{SHORT[d]} {N}" for N in (280, 560, 1120) for d in SETS) + " |", "|---" * 7 + "|"]
for i, lab in enumerate(["plain HF generate path", "trimmed path", "trimmed + skip path (method's stock rows)"]):
    L.append(f"| {lab} | " + " | ".join(tcell(STOCK_E(N)[i][0], d) for N in (280, 560, 1120) for d in SETS) + " |")
L += ["", "## (F) gate signal (offline from the stored first-token distribution of the skip-stock first look)", "", gate["procedure"], "",
      "AUROC (image-cluster CI; Δ vs entropy with image-cluster CI):", "", "| Signal | " + " | ".join(f"{SHORT[d]} p{B}" for d, B in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
for sg in SIG:
    cells = []
    for d, B in COLS:
        e = gate["auroc"][f"{d}/p{B}"][sg]
        cells.append(f"{e['auroc']:.3f} [{e['ci_c'][1]:.3f}, {e['ci_c'][2]:.3f}]" + (f"; Δ {fci(e['d_vs_entropy_c'])}" if "d_vs_entropy_c" in e else " (method)"))
    L.append(f"| {sg} | " + " | ".join(cells) + " |")
L += ["", "Positives (first-look ANLS < 0.5): " + "; ".join(f"{SHORT[d]} p{B} {gate['auroc'][f'{d}/p{B}']['positives']}/{gate['auroc'][f'{d}/p{B}']['n']}" for d, B in COLS), ""]
for kind, title in (("gated", "Gated ANLS at calibration zoom rates 25 / 50 / 75% (P1 threshold procedure; realised test zoom rate in brackets); Δ vs entropy, image-cluster CI"),
                    ("gated_matched", "Reported only: gated ANLS at exactly matched test zoom rates (each signal ranks the test questions itself); Δ vs entropy, image-cluster CI")):
    L += [title + ":", "", "| Signal | rate | " + " | ".join(f"{SHORT[d]} p{B}" for d, B in COLS) + " |", "|---" * (len(COLS) + 2) + "|"]
    for r in RATES:
        for sg in SIG:
            cells = []
            for d, B in COLS:
                e = gate[kind][f"{d}/p{B}"][str(r)][sg]
                cells.append(f"{e['anls']:.4f} ({e['zoom_rate']:.2f})" + (f"; Δ {fci(e['d_vs_entropy_c'])}" if "d_vs_entropy_c" in e else ""))
            L.append(f"| {sg} | {r}% | " + " | ".join(cells) + " |")
    L.append("")
L += ["Question-level (q) CIs of every F difference are in `summary.json`.", "",
      "## Checks (reported)", "", "```", json.dumps({"reproduction_vs_P1": rp, "checks": chk, "entropy_thresholds_equal_P1": {B: gate["thresholds"][str(B)]["entropy_equal_thresholds_json"] for B in PAGES},
                                                   "g50_entropy_on_S_from_P1_rows_vs_P5": {k: [v["g50_entropy_P1_rows"], v["50"]["entropy"]["anls"]] for k, v in gate["gated"].items()}}, indent=1), "```", "",
      "## Timing, all settings (device %s)" % DEV, ""]
for dv, tim in res["timing"].items():
    for d, st in tim["sets"].items():
        L += [f"{SHORT[d]}: {st['timed']} timed questions ({st['images']} images), GPU {tim['gpu']}, code {tim['git']}, threads {tim['threads']}", "",
              "| Setting | pre | vision | llm | band pre | band vision | llm2 | total | % Stock-1120 | Δ ms vs ref | prompt tokens |", "|---" * 11 + "|"]
        for nm, e in st["settings"].items():
            g_ = lambda s: f"{e[s]:.1f}" if s in e else "–"
            L.append(f"| {nm} | {g_('pre')} | {g_('vision')} | {g_('llm')} | {g_('band_pre')} | {g_('band_vision')} | {g_('llm2')} | {e['total']:.1f} | {fci(e['pct1120'], pct=True)} | "
                     f"{(e['ref'] + ' ' + fci(e['d_ms_vs_ref'], ms=True)) if 'ref' in e else '–'} | {g_('prompt_tokens')} |")
        L.append("")
L += ["## Self-tests", ""] + [f"- {k}: " + json.dumps(v) for k, v in res["selftest"].items()]
json.dump(res, open(os.path.join(args.dir, "summary.json"), "w"), indent=1, default=float)
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
