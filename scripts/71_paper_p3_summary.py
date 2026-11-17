"""Paper P3 summary (scripts/70; rule and procedure in notes/decisions.md, "P3 more datasets", 17:50 UTC, fixed before
results). CPU only. Statistics, stock line, cascade, random gate and sweep are those of scripts/59_paper_p1_summary.py
(commit e34fc72), with the task metric (`score`) in place of ANLS and three datasets; P1's thresholds file is used
unchanged (sha256 asserted).
  --stage sample  the seeded uniform timing sample (300 per set) -> DIR/timing_sample.json
  --stage final   eval rows + timing_<dev> rows -> summary.md, summary.json, sweep.csv, sweep.json, image_keys.json;
                  every CI twice: (c) paired cluster bootstrap over images (binding), (q) over questions
Usage: python scripts/71_paper_p3_summary.py --stage final --dir outputs/results/paper_p3
"""
import argparse, csv, glob, hashlib, json, os
from importlib import import_module
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["sample", "final"])
ap.add_argument("--dir", required=True)
ap.add_argument("--thresholds", default="outputs/results/paper_p1/thresholds.json")
ap.add_argument("--thresholds-sha", default="90b2d899a97f6327c2f88c53c2c14a2e91927b7e6fb73aa776dce36ff6e46521")
ap.add_argument("--gate", default="outputs/results/gated_zoom/gate.json", help="F25 thresholds (extra rows only, as P1)")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--draws", type=int, default=200)
args = ap.parse_args()
SETS = ["ChartQA", "TextVQA", "POPE"]
NVAL = {"ChartQA": 2500, "TextVQA": 5000, "POPE": 9000}   # POPE: adversarial + popular + random (amendment 19:20 UTC)
METRIC = {"ChartQA": "relaxed accuracy (lmms-eval relaxed_overall)", "TextVQA": "VQA accuracy (lmms-eval exact_match)",
          "POPE": "accuracy (lmms-eval pope_accuracy)"}
PAGES = [280, 560]
RATES = [25, 50, 75]
SEED_SAMPLE = 20261117
POPE_CUT = 1500


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ======================================================================================= sample
if args.stage == "sample":
    rng = np.random.default_rng(SEED_SAMPLE)
    perm = {d: [int(v) for v in rng.permutation({"ChartQA": 2500, "TextVQA": 5000, "POPE": 3000}[d])] for d in SETS}   # as committed (POPE adversarial)
    out = {"seed": SEED_SAMPLE, "procedure": "np.random.default_rng(seed); per set in order ChartQA, TextVQA, POPE: rng.permutation(N); "
           "j = the first 300 (stream indices of the full split); j_pope_cut = the first 300 entries < 1500 of the same POPE permutation "
           "(used only if POPE is cut to its first 1,500, drop item 2)",
           "N": NVAL, "j": {d: perm[d][:300] for d in SETS}, "j_pope_cut": [v for v in perm["POPE"] if v < POPE_CUT][:300]}
    p = os.path.join(args.dir, "timing_sample.json")
    os.makedirs(args.dir, exist_ok=True)
    json.dump(out, open(p, "w"), indent=0)
    print(p, sha(p))
    raise SystemExit(0)


def load(p, key):
    return [r for r in map(json.loads, open(p)) if key in r] if os.path.exists(p) else []


M = import_module("70_lmms_metrics")
THF = args.thresholds
assert sha(THF) == args.thresholds_sha, "P1 thresholds file changed"
TH = json.load(open(THF))
G25 = json.load(open(args.gate))
F25T = {int(B): {t: -v for t, v in d.items()} for B, d in G25["T"].items()}
EP = os.path.join(args.dir, "eval", "preds.jsonl")
R = {(r["ds"], r["j"]): r for r in load(EP, "j")}
meta_eval = [json.loads(l)["meta"] for l in open(EP) if l.startswith('{"meta"')]
SCHEMES = ["c", "q"]
SNAME = {"c": "cluster bootstrap over images (binding)", "q": "bootstrap over questions"}
present = [d for d in SETS if any(k[0] == d for k in R)]
res = {"thresholds_file": THF, "thresholds_sha256": sha(THF), "thresholds": TH["T"], "f25_entropy_thresholds": F25T, "metric": METRIC,
       "eval_rows": {d: sum(k[0] == d for k in R) for d in SETS}, "expected_rows": NVAL, "schemes": SCHEMES, "selftest": {},
       "eval_meta": [{k: m.get(k) for k in ("git", "gpu", "torch", "transformers", "torch_threads", "lmms_eval_commit", "metrics_module_sha256")}
                     for m in meta_eval],
       "acc": {s: {} for s in SCHEMES}, "timing": {}, "rule": {}, "images": {}, "pope_f1": {}, "parts": {}}
for p in sorted(glob.glob(os.path.join(args.dir, "selftest_*", "selftest_summary.json"))):
    res["selftest"][os.path.basename(os.path.dirname(p))] = {k: v for k, v in json.load(open(p)).items() if not k.startswith("example")}

OPS = [f"g{r}_p{B}" for B in PAGES for r in RATES + [100]]
EXTRA = [f"f25T{t}_p{B}" for B in PAGES for t in ("a", "b")]
GATED = [f"g{r}_p{B}" for B in PAGES for r in RATES]               # HURTS test set
HIGH = [f"g{r}_p560" for r in RATES + [100]]                         # HELPS test set
ROWS = ("stock280_skip", "stock560_skip", "stock1120_skip", "mt_p280", "mt_p560")


def thr(op):
    nm, B = op.split("_p"); B = int(B)
    if nm == "g100": return B, -np.inf
    if nm.startswith("f25"): return B, F25T[B][nm[-1]]
    return B, TH["T"][str(B)][nm]


class Boot:
    """scheme q: questions with replacement; scheme c: images with replacement, all their questions (scripts/59)."""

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


def ci(t, pct=False):
    if t is None: return "–"
    if pct: return f"{100 * t[0]:.1f}% [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


# ---- per-dataset vectors; image keys (stored at evaluation time)
D, KEYOUT = {}, {"procedure": "image key per question stored by scripts/70 at evaluation time: TextVQA image_id, POPE image_source, "
                 "ChartQA md5 of the stored image bytes (no image id in the dataset); md5 stored for every question", "sets": {}}
for d in present:
    rows = sorted((r for k, r in R.items() if k[0] == d), key=lambda r: r["j"])
    js = np.array([r["j"] for r in rows])
    A = {nm: np.array([r["rows"][nm]["score"] for r in rows], float) for nm in ROWS}
    H = {B: np.array([r["rows"][f"stock{B}_skip"]["entropy"] for r in rows]) for B in PAGES + [1120]}
    FIRE, CAS = {}, {}
    for op in OPS + EXTRA:
        B, T = thr(op)
        FIRE[op] = H[B] > T
        A[op] = np.where(FIRE[op], A[f"mt_p{B}"], A[f"stock{B}_skip"])
        CAS[op] = np.where(FIRE[op], A["stock1120_skip"], A[f"stock{B}_skip"])
    img = np.array([r["image_key"] for r in rows])
    D[d] = {"rows": rows, "js": js, "jpos": {int(j): i for i, j in enumerate(js)}, "A": A, "H": H, "FIRE": FIRE, "CAS": CAS, "img": img}
    md5 = [r["image_md5"] for r in rows]
    k2m, m2k = {}, {}
    for r in rows:
        k2m.setdefault(r["image_key"], set()).add(r["image_md5"]); m2k.setdefault(r["image_md5"], set()).add(r["image_key"])
    KEYOUT["sets"][d] = {"questions": len(rows), "distinct_keys": len(set(img)), "distinct_md5": len(set(md5)),
                         "keys_with_several_md5": sum(len(v) > 1 for v in k2m.values()), "md5_with_several_keys": sum(len(v) > 1 for v in m2k.values()),
                         "qid_unique": len({r["qid"] for r in rows}) == len(rows),
                         "rows": [{"j": r["j"], "qid": r["qid"], "key": r["image_key"], "md5": r["image_md5"]} for r in rows]}
    res["images"][d] = {"questions": len(rows), "images": len(set(img))}
    part = {"ChartQA": lambda r: "human" if r["gold"]["type"] == "human_test" else "augmented", "TextVQA": lambda r: None,
            "POPE": lambda r: r["gold"].get("split") or r.get("split")}[d]
    D[d]["part"] = np.array([str(part(r)) for r in rows])
    if d == "POPE":
        P = {nm: [r["rows"][nm]["parsed"] for r in rows] for nm in ROWS}
        for op in OPS + EXTRA:
            B, _ = thr(op)
            P[op] = [P[f"mt_p{B}"][i] if FIRE[op][i] else P[f"stock{B}_skip"][i] for i in range(len(rows))]
        gts = [r["gold"]["answer"].lower().strip() for r in rows]
        sp = D[d]["part"]
        f1 = {}
        for nm in list(ROWS) + OPS + EXTRA:
            e = {"pooled": M.pope_f1(P[nm], gts)}
            for s_ in sorted(set(sp)):
                idx = np.flatnonzero(sp == s_)
                e[s_] = M.pope_f1([P[nm][i] for i in idx], [gts[i] for i in idx])
            ss = [k for k in e if k != "pooled"]
            e["mean_of_splits"] = {m: float(np.mean([e[k][m] for k in ss])) for m in ("accuracy", "f1", "precision", "recall", "yes_ratio")}
            f1[nm] = e
        res["pope_f1"] = f1
json.dump(KEYOUT, open(os.path.join(args.dir, "image_keys.json"), "w"))
res["image_keys"] = {"file": "image_keys.json", "sha256": sha(os.path.join(args.dir, "image_keys.json")),
                     **{d: {k: v for k, v in s.items() if k != "rows"} for d, s in KEYOUT["sets"].items()}}


def random_gate(a_zoom, a_stock, rate, n):
    k = int(round(rate * n))
    acc = np.zeros(n)
    g = np.random.default_rng(1)
    for _ in range(args.draws):
        z = np.zeros(n, bool); z[g.choice(n, k, replace=False)] = True
        acc += np.where(z, a_zoom, a_stock)
    return acc / args.draws


# ---- accuracy tables per scheme
for d in present:
    A, n = D[d]["A"], len(D[d]["js"])
    RG = {op: random_gate(A[f"mt_p{thr(op)[0]}"], A[f"stock{thr(op)[0]}_skip"], D[d]["FIRE"][op].mean(), n) for op in OPS + EXTRA if not op.startswith("g100")}
    for sc in SCHEMES:
        bt = Boot(sc, n, D[d]["img"] if sc == "c" else None)
        S = {"n": n, "rows": {k: float(v.mean()) for k, v in A.items()}, "zoom_rate": {}, "diff": {}}
        for op in OPS + EXTRA:
            B, _ = thr(op)
            S["zoom_rate"][op] = float(D[d]["FIRE"][op].mean())
            cas = D[d]["CAS"][op]
            S["diff"][f"{op} - stock cascade"] = ci_of((A[op] - cas).mean(), bt.means(A[op] - cas))
            if op in RG:
                S["diff"][f"{op} - random gate"] = ci_of((A[op] - RG[op]).mean(), bt.means(A[op] - RG[op]))
            for ref in ("stock1120_skip", f"stock{B}_skip"):
                S["diff"][f"{op} - {ref}"] = ci_of((A[op] - A[ref]).mean(), bt.means(A[op] - A[ref]))
            S["rows"][f"cascade_{op}"] = float(cas.mean())
        for a_, b_ in (("stock1120_skip", "stock280_skip"), ("stock1120_skip", "stock560_skip"), ("mt_p560", "mt_p280")):
            S["diff"][f"{a_} - {b_}"] = ci_of((A[a_] - A[b_]).mean(), bt.means(A[a_] - A[b_]))
        S["_bt"] = bt
        res["acc"][sc][d] = S


# ---- ChartQA answer-format check (reported only; the binding score is lmms-eval's relaxed_correctness on the raw answer).
# A "format-lenient" re-reading of the SAME stored answers: trailing period stripped, number words zero..twenty -> digits,
# leading $, thousands commas, a trailing % sign and a trailing k / m / bn / million / billion / thousand removed; then
# relaxed_correctness again. Also counted: answers with a % sign where the gold has none (relaxed_correctness divides them
# by 100), answers that hit the 32-token cap, number words.
import re as _re
_NUMW = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}


def _lenient(p):
    q = p.strip().rstrip(".").strip()
    q = _NUMW.get(q.lower(), q)
    return _re.sub(r"^\$|,(?=\d{3})|%$|\s*(k|m|bn|million|billion|thousand)$", "", q, flags=_re.I)


if "ChartQA" in present:
    rows = D["ChartQA"]["rows"]
    fc = {}
    for part in ("human_test", "augmented_test", "all"):
        R_ = [r for r in rows if part == "all" or r["gold"]["type"] == part]
        e = {"n": len(R_)}
        for nm in ROWS:
            e[nm] = {"official": float(np.mean([r["rows"][nm]["score"] for r in R_])),
                     "format_lenient": float(np.mean([M.relaxed_correctness(_lenient(r["rows"][nm]["pred"]), r["gold"]["answer"]) for r in R_])),
                     "pct_sign_gold_without": int(sum(r["rows"][nm]["pred"].strip().endswith("%") and not r["gold"]["answer"].strip().endswith("%") for r in R_)),
                     "hit_32_token_cap": int(sum(r["rows"][nm]["n_new"] >= 32 for r in R_)),
                     "number_word": int(sum(r["rows"][nm]["pred"].strip().rstrip(".").lower() in _NUMW for r in R_))}
        fc[part] = e
    res["chartqa_format_check"] = fc


# ---- per part (ChartQA human / augmented, POPE split): scores and paired differences, both schemes (reported only)
for d in present:
    parts = sorted(set(D[d]["part"]) - {"None"})
    for pt in parts:
        m = D[d]["part"] == pt
        A = {k: v[m] for k, v in D[d]["A"].items()}
        n = int(m.sum())
        RG = {op: random_gate(A[f"mt_p{thr(op)[0]}"], A[f"stock{thr(op)[0]}_skip"], D[d]["FIRE"][op][m].mean(), n) for op in OPS if not op.startswith("g100")}
        e = {"n": n, "images": int(len(set(D[d]["img"][m]))), "rows": {k: float(v.mean()) for k, v in A.items()},
             "zoom_rate": {op: float(D[d]["FIRE"][op][m].mean()) for op in OPS}, "diff": {}}
        for sc in SCHEMES:
            bt = Boot(sc, n, D[d]["img"][m] if sc == "c" else None, seed=3)
            dd = {}
            for op in OPS:
                B, _ = thr(op)
                for ref in ("stock1120_skip", f"stock{B}_skip"):
                    dd[f"{op} - {ref}"] = ci_of((A[op] - A[ref]).mean(), bt.means(A[op] - A[ref]))
                if op in RG:
                    dd[f"{op} - random gate"] = ci_of((A[op] - RG[op]).mean(), bt.means(A[op] - RG[op]))
                cas = D[d]["CAS"][op][m]
                dd[f"{op} - stock cascade"] = ci_of((A[op] - cas).mean(), bt.means(A[op] - cas))
            for a_, b_ in (("stock1120_skip", "stock280_skip"), ("stock1120_skip", "stock560_skip")):
                dd[f"{a_} - {b_}"] = ci_of((A[a_] - A[b_]).mean(), bt.means(A[a_] - A[b_]))
            e["diff"][sc] = dd
        res["parts"][f"{d}/{pt}"] = e


# ---- timing per device (scripts/59)
def stock_line(t, t280, t560, t1120, m280, m560, m1120):
    w1 = np.clip((t - t280) / (t560 - t280), 0, 1)
    w2 = np.clip((t - t560) / (t1120 - t560), 0, 1)
    return np.where(t <= t560, (1 - w1) * m280 + w1 * m560, (1 - w2) * m560 + w2 * m1120)


SWEEP = []
BASE = ["stock280", "stock560", "stock1120", "mt_p280", "mt_p560"]
for tdir in sorted(glob.glob(os.path.join(args.dir, "timing_*"))):
    dev = os.path.basename(tdir).split("_", 1)[1]
    p = os.path.join(tdir, "raw.jsonl")
    rows = load(p, "setting")
    if not rows: continue
    metas = [json.loads(l)["meta"] for l in open(p) if l.startswith('{"meta"')]
    tim = {"gpu": metas[0]["gpu"], "git": sorted({m["git"] for m in metas}), "threads": metas[0]["torch_threads"],
           "thresholds_sha256": sorted({m.get("thresholds_sha256") for m in metas}, key=str), "sample_sha256": sorted({m.get("sample_sha256") for m in metas}, key=str),
           "sets": {s: {} for s in SCHEMES}}
    T = {}
    for t in rows:
        T.setdefault((t["ds"], t["j"]), {})[t["setting"]] = t
    for d in present:
        keys = sorted(k for k, v in T.items() if k[0] == d and all(s in v for s in BASE) and k[1] in D[d]["jpos"])
        if not keys: continue
        pos = np.array([D[d]["jpos"][k[1]] for k in keys])
        assert all(T[k]["stock280"]["image_key"] == D[d]["img"][i] for k, i in zip(keys, pos)), "timing and eval image keys differ"
        ms = {s: np.array([T[k][s]["ms"]["total"] for k in keys]) for s in BASE}
        mT = len(keys)
        A = D[d]["A"]
        res["images"][f"timed_{dev}/{d}"] = {"questions": mT, "images": int(len(set(D[d]["img"][pos])))}
        pts = {}
        for op in OPS + EXTRA:
            B, _ = thr(op)
            fire = D[d]["FIRE"][op][pos]
            pts[op] = {"t": np.where(fire, ms[f"mt_p{B}"], ms[f"stock{B}"]), "t_cas": ms[f"stock{B}"] + fire * ms["stock1120"],
                       "zoom_rate_timed": float(fire.mean())}
        t280, t560, t1120 = (ms[s].mean() for s in ("stock280", "stock560", "stock1120"))
        for sc in SCHEMES:
            btt = Boot(sc, mT, D[d]["img"][pos] if sc == "c" else None, seed=2)
            tb = {s: btt.means(v) for s, v in ms.items()}
            st = {"timed": mT, "settings": {}, "ops": {}}
            for s in BASE + [x for x in ("g50r_p280", "g50r_p560") if all(x in T[k] for k in keys)]:
                v = np.array([T[k][s]["ms"]["total"] for k in keys])
                e = {"total": float(v.mean()), "pct1120": ci_of(v.mean() / t1120, btt.means(v) / tb["stock1120"])}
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
                                       "ratio_ci": ci_of(v.mean() / comp.mean(), btt.means(v) / btt.means(comp)),
                                       "within_3pct": bool(abs(v.mean() / comp.mean() - 1) <= 0.03),
                                       "gate_agree_with_stored": int((real_z == fire).sum()), "n": mT}
                st["settings"][s] = e
            bt = res["acc"][sc][d]["_bt"]
            Mb = {s: bt.means(A[s]) for s in ("stock280_skip", "stock560_skip", "stock1120_skip")}
            Mp = [A[s].mean() for s in ("stock280_skip", "stock560_skip", "stock1120_skip")]
            for op in OPS + EXTRA:
                t_op, t_opb = pts[op]["t"].mean(), btt.means(pts[op]["t"])
                lp = stock_line(t_op, t280, t560, t1120, *Mp)
                Mop = bt.means(A[op])
                lb = stock_line(t_opb, tb["stock280"], tb["stock560"], tb["stock1120"], Mb["stock280_skip"], Mb["stock560_skip"], Mb["stock1120_skip"])
                lb_fixed = stock_line(t_op, t280, t560, t1120, Mb["stock280_skip"], Mb["stock560_skip"], Mb["stock1120_skip"])
                dl = ci_of(A[op].mean() - lp, Mop - lb)
                bracket = ("clamped to Stock-280" if t_op <= t280 else f"280-560, w560 {(t_op - t280) / (t560 - t280):.2f}" if t_op <= t560
                           else f"560-1120, w1120 {(t_op - t560) / (t1120 - t560):.2f}" if t_op <= t1120 else "clamped to Stock-1120")
                tc = pts[op]["t_cas"]
                Sacc = res["acc"][sc][d]
                st["ops"][op] = {"score": float(A[op].mean()), "stockline": float(lp), "bracket": bracket, "d_stockline": dl,
                                 "d_stockline_fixed_time_weight": ci_of(A[op].mean() - lp, Mop - lb_fixed),
                                 "above": bool(dl[0] > 0 and dl[1] > 0), "below": bool(dl[0] < 0 and dl[2] < 0),
                                 "time_ms": float(t_op), "pct1120": ci_of(t_op / t1120, t_opb / tb["stock1120"]),
                                 "zoom_rate_timed": pts[op]["zoom_rate_timed"], "zoom_rate_eval": Sacc["zoom_rate"][op],
                                 "cascade": {"score": Sacc["rows"][f"cascade_{op}"], "time_ms": float(tc.mean()), "pct1120": ci_of(tc.mean() / t1120, btt.means(tc) / tb["stock1120"]),
                                             "d_point_minus_cascade": Sacc["diff"][f"{op} - stock cascade"]}}
            tim["sets"][sc][d] = st
        for B in PAGES:                                   # sweep: point estimates (scheme-free)
            for r, Tq in TH["sweep"][str(B)] + [[1.0, None]]:
                fire_all = D[d]["H"][B] > (-np.inf if Tq is None else Tq)
                fire = fire_all[pos]
                a_g = np.where(fire_all, A[f"mt_p{B}"], A[f"stock{B}_skip"]).mean()
                a_c = np.where(fire_all, A["stock1120_skip"], A[f"stock{B}_skip"]).mean()
                t_g = np.where(fire, ms[f"mt_p{B}"], ms[f"stock{B}"]).mean()
                t_c = (ms[f"stock{B}"] + fire * ms["stock1120"]).mean()
                for kind, a_, t_ in (("gated", a_g, t_g), ("cascade", a_c, t_c)):
                    SWEEP.append({"device": dev, "gpu": tim["gpu"], "dataset": d, "B": B, "kind": kind, "calib_zoom_rate": r,
                                  "threshold_entropy": Tq, "test_zoom_rate": float(fire_all.mean()), "timed_zoom_rate": float(fire.mean()),
                                  "score": float(a_), "time_ms": float(t_), "pct1120": float(t_ / t1120)})
        for N in (280, 560, 1120):
            SWEEP.append({"device": dev, "gpu": tim["gpu"], "dataset": d, "B": N, "kind": "stock", "calib_zoom_rate": None, "threshold_entropy": None,
                          "test_zoom_rate": None, "timed_zoom_rate": None, "score": float(A[f"stock{N}_skip"].mean()),
                          "time_ms": float(ms[f"stock{N}"].mean()), "pct1120": float(ms[f"stock{N}"].mean() / t1120)})
    x, y, per = [], [], {}
    for N in (280, 560, 1120):
        pts_ = [(t["prompt_tokens"], t["ms"]["llm"]) for t in rows if t["setting"] == f"stock{N}"]
        per[str(N)] = {"prompt_tokens": float(np.mean([q[0] for q in pts_])), "llm_ms": float(np.mean([q[1] for q in pts_]))}
        x += [q[0] for q in pts_]; y += [q[1] for q in pts_]
    sl, ic = np.polyfit(np.array(x, float), np.array(y, float), 1)
    tim["llm_vs_tokens_skip_stock"] = {"per_budget": per, "slope_ms_per_1000": float(sl * 1000), "intercept_ms": float(ic)}
    res["timing"][dev] = tim

# ---- rule, per dataset (notes/decisions.md 17:50 UTC): HELPS = >= 2 of the four B = 560 points above the stock line with the
# CI excluding 0 on both devices; HURTS = any gated point (g25 / g50 / g75 at either budget) below with the CI excluding 0 on either
# device; NEUTRAL otherwise. Both conditions met at once: reported as such (the rule does not order them; decisions.md entry 2026-11-17).
devs = list(res["timing"])


def rule(sc, dl):
    out = {}
    for d in present:
        if not all(d in res["timing"][dv]["sets"][sc] for dv in dl): continue
        O = {dv: res["timing"][dv]["sets"][sc][d]["ops"] for dv in dl}
        helps_pts = [op for op in HIGH if all(O[dv][op]["above"] for dv in dl)]
        hurts_pts = sorted({f"{op}@{dv}" for dv in dl for op in GATED if O[dv][op]["below"]})
        helps, hurts = len(helps_pts) >= 2, bool(hurts_pts)
        v = "HELPS and HURTS conditions both met" if (helps and hurts) else "HELPS" if helps else "HURTS" if hurts else "NEUTRAL"
        out[d] = {"verdict": v, "B560_points_above_on_all": helps_pts, "gated_points_below": hurts_pts,
                  "above_per_device": {dv: [op for op in OPS if O[dv][op]["above"]] for dv in dl},
                  "below_per_device": {dv: [op for op in OPS if O[dv][op]["below"]] for dv in dl}}
    return out


for sc in SCHEMES:
    if devs:
        res["rule"][sc] = {"devices": devs, "overall": rule(sc, devs), "per_device": {dv: rule(sc, [dv]) for dv in devs}}

if SWEEP:
    with open(os.path.join(args.dir, "sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(SWEEP[0]))
        w.writeheader(); w.writerows(SWEEP)
    json.dump(SWEEP, open(os.path.join(args.dir, "sweep.json"), "w"), indent=0)

# ---- markdown
for sc in SCHEMES:
    for d in present:
        res["acc"][sc][d].pop("_bt", None)
L = ["# Paper P3: more datasets (ChartQA test, TextVQA validation, POPE adversarial + popular + random): summary", "",
     f"Eval rows: {res['eval_rows']} (expected {NVAL}). Eval code: {sorted({str(m['git']) for m in res['eval_meta']})}, GPU {sorted({str(m['gpu']) for m in res['eval_meta']})}, "
     f"lmms-eval commit {sorted({str(m['lmms_eval_commit']) for m in res['eval_meta']})}, metrics module sha256 {sorted({str(m['metrics_module_sha256'])[:16] for m in res['eval_meta']})}.",
     f"Metrics: {METRIC}. Prompts (lmms-eval default post_prompt, verbatim): {json.dumps(M.DEFAULT_KWARGS)}.",
     f"Thresholds: P1's `{THF}` unchanged (sha256 `{res['thresholds_sha256']}`), entropy, zoom iff entropy > T: {TH['T']}.",
     f"Scores: full splits, paired bootstrap {args.boot} resamples, 95% CI, (c) {SNAME['c']}, (q) {SNAME['q']}. Time: seeded random sample, PIL image -> first "
     "token of the final answer, batch 1, median of 3; gated time per question = stock time at B if the gate does not fire, else mt_pB time. "
     "Stock-line CI: independent resamples of score and timed questions (time uncertainty in the weight), same scheme.",
     f"Distinct images: {json.dumps(res['images'])}", ""]
for sc in SCHEMES:
    if not devs: break
    Rr = res["rule"][sc]
    L += [f"## Verdict per dataset, scheme ({sc}) {SNAME[sc]} (devices {', '.join(devs)})", ""]
    for d, e in Rr["overall"].items():
        L.append(f"- **{d}: {e['verdict']}** (B = 560 points above the line on all devices: {e['B560_points_above_on_all'] or 'none'}; "
                 f"gated points below the line: {e['gated_points_below'] or 'none'})")
    for dv, pd in Rr["per_device"].items():
        L.append(f"- Rule applied to device {dv} alone ({res['timing'][dv]['gpu']}): " + "; ".join(f"{d} {e['verdict']}" for d, e in pd.items()))
    L.append("")
for sc in SCHEMES:
    for dv, tim in res["timing"].items():
        L += [f"### ({sc}) device {dv} ({tim['gpu']}, code {tim['git']})", "",
              "| Point | set | score | stock line (bracket) | − stock line [CI] | (fixed-time-weight CI) | time % Stock-1120 | zoom rate eval / timed | cascade score, time % | point − cascade | point − random gate | point − Stock-1120 | above / below |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for op in OPS + EXTRA:
            for d in present:
                if d not in tim["sets"][sc]: continue
                e = tim["sets"][sc][d]["ops"][op]
                dd = res["acc"][sc][d]["diff"]
                L.append(f"| {op} | {d} | {e['score']:.4f} | {e['stockline']:.4f} ({e['bracket']}) | {ci(e['d_stockline'])} | {ci(e['d_stockline_fixed_time_weight'])} | "
                         f"{ci(e['pct1120'], True)} | {e['zoom_rate_eval']:.3f} / {e['zoom_rate_timed']:.3f} | {e['cascade']['score']:.4f}, {ci(e['cascade']['pct1120'], True)} | "
                         f"{ci(e['cascade']['d_point_minus_cascade'])} | {ci(dd.get(f'{op} - random gate'))} | {ci(dd[f'{op} - stock1120_skip'])} | "
                         f"{'**ABOVE**' if e['above'] else '**BELOW**' if e['below'] else '–'} |")
        L.append("")
L += ["## Score rows", ""]
for sc in SCHEMES:
    for d, S in res["acc"][sc].items():
        L += [f"### ({sc}) {d} (n = {S['n']}, {METRIC[d]})", "", "Rows: " + "; ".join(f"{k} {v:.4f}" for k, v in S["rows"].items()), "",
              "Zoom rates: " + "; ".join(f"{k} {v:.3f}" for k, v in S["zoom_rate"].items()), "",
              "| Difference | score [95% CI] |", "|---|---|"] + [f"| {k} | {ci(v)} |" for k, v in S["diff"].items()] + [""]
if res["pope_f1"]:
    ks = [k for k in next(iter(res["pope_f1"].values())) if k not in ("pooled", "mean_of_splits")]
    L += ["## POPE: accuracy / F1 per split, mean of the splits, pooled (lmms-eval aggregates over parsed predictions)", "",
          "| row | " + " | ".join(f"{k} acc / F1" for k in ks) + " | mean of splits acc / F1 | pooled acc / F1 / precision / recall / yes ratio |", "|---|" + "---|" * (len(ks) + 2)]
    for k, v in res["pope_f1"].items():
        L.append(f"| {k} | " + " | ".join(f"{v[s]['accuracy']:.4f} / {v[s]['f1']:.4f}" for s in ks) + f" | {v['mean_of_splits']['accuracy']:.4f} / {v['mean_of_splits']['f1']:.4f} | "
                 f"{v['pooled']['accuracy']:.4f} / {v['pooled']['f1']:.4f} / {v['pooled']['precision']:.4f} / {v['pooled']['recall']:.4f} / {v['pooled']['yes_ratio']:.4f} |")
    L.append("")
if res.get("chartqa_format_check"):
    L += ["## ChartQA answer-format check (reported only; the official score is binding)", "",
          "Format-lenient = the same stored answers re-read after stripping a trailing period, a trailing % sign, k / m / bn / million / billion / thousand, "
          "a leading $, thousands commas, and number words zero..twenty -> digits; then lmms-eval's relaxed_correctness.", "",
          "| part | row | official | format-lenient | answers with % (gold without) | hit 32-token cap | number words |", "|---|---|---|---|---|---|---|"]
    for part, e in res["chartqa_format_check"].items():
        for nm in ROWS:
            v = e[nm]
            L.append(f"| {part} (n={e['n']}) | {nm} | {v['official']:.4f} | {v['format_lenient']:.4f} | {v['pct_sign_gold_without']} | {v['hit_32_token_cap']} | {v['number_word']} |")
    L.append("")
for key, e in res["parts"].items():
    L += [f"## Part {key} (n = {e['n']}, {e['images']} images; reported only)", "", "Rows: " + "; ".join(f"{k} {v:.4f}" for k, v in e["rows"].items()), "",
          "Zoom rates: " + "; ".join(f"{k} {v:.3f}" for k, v in e["zoom_rate"].items()), "",
          "| Difference | (c) cluster [95% CI] | (q) questions [95% CI] |", "|---|---|---|"]
    L += [f"| {k} | {ci(v)} | {ci(e['diff']['q'][k])} |" for k, v in e["diff"]["c"].items()] + [""]
L += ["## Calibration zoom rates (P1 thresholds) vs realised zoom rates here", "", "| point | T (entropy) | P1 calib pooled | " + " | ".join(present) + " |",
      "|---|---|---|" + "---|" * len(present)]
for B in PAGES:
    for r in RATES:
        g = f"g{r}"
        L.append(f"| {g}_p{B} | {TH['T'][str(B)][g]:.4f} | {TH['calib_zoom_rate'][str(B)][g]['pooled']:.3f} | "
                 + " | ".join(f"{res['acc']['c'][d]['zoom_rate'][f'{g}_p{B}']:.3f}" for d in present) + " |")
for dv, tim in res["timing"].items():
    L += ["", f"## Timing, device {dv}: {tim['gpu']} (code {tim['git']}, threads {tim['threads']}); CIs scheme (c)", ""]
    for d, st in tim["sets"]["c"].items():
        L += [f"{d} ({st['timed']} timed questions, ms):", "", "| Setting | pre | vision | llm | band pre | band vision | llm2 | total | % Stock-1120 | prompt tokens |", "|---|---|---|---|---|---|---|---|---|---|"]
        for nm, e in st["settings"].items():
            g = lambda s: f"{e[s]:.1f}" if s in e else "–"
            L.append(f"| {nm} | {g('pre')} | {g('vision')} | {g('llm')} | {g('band_pre')} | {g('band_vision')} | {g('llm2')} | {e['total']:.1f} | {ci(e['pct1120'], True)} | {g('prompt_tokens')} |")
        for nm, e in st["settings"].items():
            if "real_check" in e: L.append(f"\nReal execution check {nm}: " + json.dumps(e["real_check"]))
        L.append("")
    lv = tim["llm_vs_tokens_skip_stock"]
    L += ["LLM stage vs prompt tokens (stock rows): " + "; ".join(f"Stock-{N}: {p['prompt_tokens']:.0f} tokens, {p['llm_ms']:.1f} ms" for N, p in lv["per_budget"].items())
          + f"; slope {lv['slope_ms_per_1000']:.1f} ms per 1000 tokens, intercept {lv['intercept_ms']:.1f} ms"]
L += ["", "## Image keys", "", "```", json.dumps(res["image_keys"], indent=1), "```", "", "## Self-tests", ""]
L += [f"- {k}: " + json.dumps(v, default=str) for k, v in res["selftest"].items()]
json.dump(res, open(os.path.join(args.dir, "summary.json"), "w"), indent=1, default=float)
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
