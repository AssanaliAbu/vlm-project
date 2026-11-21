"""Paper P10 phase 1 summary: the rule of notes/decisions.md (entry "2026-11-18: P10 'think longer or look closer' ...") applied
mechanically. CPU only (numpy; torch only to run the committed trained gates on the stored features). Run ONLY after the gate
file (DIR/gate/gate.json + weights) is committed with its sha256 (--gate-sha asserts it).

Per dataset (InfographicVQA validation full; DocVQA validation and ChartQA test seeded image-cluster samples, DIR/samples.json):
  rows       stored P1 / P3 non-thinking rows (stock 280 / 560 / 1120, mt_p560 = a2) and P0 / P7 thinking rows (InfographicVQA);
             new thinking rows (DIR/eval/preds_*.jsonl); gate features (DIR/eval/feat_*.jsonl).
  cascade    stage 1 answer a1 (stock560) if e1 <= T1; else stage 2 answer a2 (mt_p560) if the gate stops; else a3 (zt_p1120).
             G-ent: stop iff e2 <= T2; G-trn: stop iff gate score <= tau (per arm and seed; the G-trn row = the per-question mean
             over the 3 seeds of the selected arm, score and time alike).
  time       per timed question (DIR/timing/raw.jsonl, 100 per set), image -> last answer token, composed from the measured
             stages the question ran under the gate decisions of the evaluation rows:
               G-ent: s1_ft + [stop 1] a1_dec + [stage >= 2] (s2_ft + [stop 2] a2_dec + [stage 3] T(zt_p1120))
               G-trn: s1_ft + a1_dec + [stage >= 2] (s2_ft + a2_dec + gate + [stage 3] T(zt_p1120))   (a1 = a2 is a gate input)
               B2:    no think: T(stock1120); think: T(stock1120).llm (first-token prefill; image encoding shared) + T(t1120)
               stock rows: T(row).total; mt_p560: s1_ft + s2_ft + a2_dec.
  B1         upper concave frontier in (mean time, score) of {stock 280 / 560 / 1120} x {thinking off, on}; linear between
             vertices (mixtures), flat beyond the last vertex and before the first. B2 line: its points (0% = stock-1120
             non-thinking, 25 / 50 / 75%, 100% = t1120) sorted by time, linear between neighbours, flat outside.
  CIs        paired cluster bootstrap over images, 2,000 resamples, seed 0 (scripts/59 Boot): scores over the set's questions,
             times over the timed questions. Comparisons with a line: d_i = a_i - ((1 - w) a_lo,i + w a_hi,i), w from mean times.
Rules: MATCH / HULL / GATE per dataset; overall WIN / PARTIAL / NO for G-ent and for G-trn, STRICT reading (coordinator's ruling of
2026-11-18: WIN = >= 2 datasets on each of which MATCH and GATE both hold; else PARTIAL if MATCH on >= 2; else NO; the looser reading
is printed as information only); TRAINED GATE HELPS; INVERSION. Gate inputs incl. H (eval/hidden_*.f16, 2026-11-20 amendment).
Usage: python scripts/87_paper_p10_summary.py --dir outputs/results/paper_p10 --gate-sha <sha256 of gate/gate.json>
"""
import argparse, glob, hashlib, json, os, sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger import p10gate as G10  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--gate-sha", required=True)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
D = args.dir
SETS = ["InfographicVQA", "DocVQA", "ChartQA"]
PTS = ["lbt25", "lbt50", "lbt75"]
RATE = {"lbt25": 0.25, "lbt50": 0.50, "lbt75": 0.75}


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


gpath = os.path.join(D, "gate", "gate.json")
assert sha(gpath) == args.gate_sha, f"gate.json sha256 {sha(gpath)} != committed {args.gate_sha}"
GATE = json.load(open(gpath))
T1 = GATE["T1"]
SAMPLES = json.load(open(os.path.join(D, "samples.json")))
P1 = [r for r in jl(os.path.join(ROOT, "outputs/results/paper_p1/eval/preds.jsonl")) if "j" in r]
P3 = [r for r in jl(os.path.join(ROOT, "outputs/results/paper_p3/eval/preds.jsonl")) if r.get("ds") == "ChartQA" and "j" in r]
ST = {"InfographicVQA": {r["j"]: r for r in P1 if r["ds"] == "InfographicVQA"}, "DocVQA": {r["j"]: r for r in P1 if r["ds"] == "DocVQA"},
      "ChartQA": {r["j"]: r for r in P3}}
P0 = {(r["j"], r["budget"]): r for r in jl(os.path.join(ROOT, "outputs/results/paper_p0_thinking/eval/preds.jsonl"))
      if r.get("ds") == "InfographicVQA" and r.get("mode") == "t"}
P7 = {(r["j"], r["row"]): r for r in jl(os.path.join(ROOT, "outputs/results/paper_p7_lookthink/eval/preds.jsonl")) if "row" in r}
NEW, dup = {}, 0
for f in sorted(glob.glob(os.path.join(D, "eval", "preds_*.jsonl"))):
    for r in jl(f):
        if "row" not in r: continue
        k = (r["ds"], r["j"], r["row"]); dup += k in NEW; NEW[k] = r
FEAT = {}
for f in sorted(glob.glob(os.path.join(D, "eval", "feat_*.jsonl"))):
    for r in jl(f):
        if "j" in r: FEAT[(r["ds"], r["j"])] = r
TIM = {}
for r in jl(os.path.join(D, "timing", "raw.jsonl")):
    if "setting" in r and r["setting"] != "END":
        TIM[(r["ds"], r["j"], r["setting"])] = r


def thinkrow(ds, j, row):
    """Thinking row record: InfographicVQA t280 / t1120 = P0, zt_p1120 = P7, t560 = P7 (first 384) or new; else new."""
    if ds == "InfographicVQA":
        if row in ("t280", "t1120"):
            r = P0.get((j, int(row[1:])))
            return None if r is None else {**r, "score": r["anls"]}
        if row in ("zt_p1120", "t560") and (j, row) in P7:
            r = P7[(j, row)]
            return {**r, "score": r["anls"]}
    return NEW.get((ds, j, row))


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


def ci(b, d):
    d = np.asarray(d, float)
    s = b.means(d)
    return [float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def fmt(t, p=3):
    return "–" if t is None else f"{t[0]:+.{p}f} [{t[1]:+.{p}f}, {t[2]:+.{p}f}]"


# ---- trained gates on the stored evaluation features
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

NETS = {}
for arm, a in GATE["arms"].items():
    for s, sd in a["seeds"].items():
        m = G10.ARMS[arm]()
        m.load_state_dict(load_file(os.path.join(D, "gate", sd["file"]))); m.eval()
        NETS[(arm, s)] = m
TRN = bool(GATE["arms"])            # False: thresholds-only gate file (86 --thresholds-only; G-trn and TRAINED GATE HELPS "not run")
if TRN:
    MEAN, STD = np.array(GATE["scaler"]["mean"], np.float32), np.array(GATE["scaler"]["std"], np.float32)
    _hs = load_file(os.path.join(D, "gate", GATE["scaler_h"]["file"]))
    HMEAN, HSTD = _hs["mean"].numpy(), _hs["std"].numpy()


def gate_scores(feats):
    if not TRN:
        return {}
    S = torch.tensor((np.array([G10.scalar_vec(f) for f in feats], np.float32) - MEAN) / STD)
    MI = torch.tensor(G10.map_input(np.stack([np.stack([G10.dec16(f["map1"]), G10.dec16(f["map2"])]) for f in feats]).astype(np.float32)))
    H = np.zeros((len(feats), 2, G10.HDIM), np.float32)
    for hf in sorted({f["h_file"] for f in feats}):
        ix = [i for i, f in enumerate(feats) if f["h_file"] == hf]
        H[ix] = G10.read_h(os.path.join(D, "eval", hf), [feats[i]["h_off"] for i in ix])
    Ht = torch.tensor((H - HMEAN) / HSTD)
    out = {}
    with torch.no_grad():
        for k, m in NETS.items():
            out[k] = torch.sigmoid(m(S, MI, Ht)).numpy().astype(np.float64)
    return out


SEL = GATE.get("selected")
SEEDS = sorted(GATE["arms"][SEL]["seeds"]) if TRN else []
res = {"gate_sha256": args.gate_sha, "T1": T1, "gent": GATE["gent"], "b2": GATE["b2"], "selected_arm": SEL, "duplicate_new_rows": dup,
       "inputs": {"samples": sha(os.path.join(D, "samples.json")), "timing": sha(os.path.join(D, "timing", "raw.jsonl")) if TIM else None,
                  **{os.path.basename(f): sha(f) for f in sorted(glob.glob(os.path.join(D, "eval", "*.jsonl")))}},
       "sets": {}, "missing": {}}
TH_ROWS = ["t280", "t560", "t1120", "zt_p1120"]


def frontier(pts):
    """pts: {name: (time, score)} -> upper concave frontier vertices sorted by time, cut at the best score."""
    P = sorted(pts.items(), key=lambda kv: (kv[1][0], -kv[1][1]))
    hull = []
    for nm, (t, s) in P:
        while len(hull) >= 2:
            (n1, (t1, s1)), (n2, (t2, s2)) = hull[-2], hull[-1]
            if (s2 - s1) * (t - t1) <= (s - s1) * (t2 - t1):     # middle point on or below the chord -> drop
                hull.pop()
            else:
                break
        hull.append((nm, (t, s)))
    best = max(range(len(hull)), key=lambda i: hull[i][1][1])
    return hull[:best + 1]


def line_ref(t, verts, A):
    """Per-question reference vector of a piecewise-linear line through `verts` [(name, (time, score))] at time t."""
    if t <= verts[0][1][0]:
        return A[verts[0][0]], {verts[0][0]: 1.0}
    if t >= verts[-1][1][0]:
        return A[verts[-1][0]], {verts[-1][0]: 1.0}
    for (n0, (t0, _)), (n1, (t1, _)) in zip(verts, verts[1:]):
        if t0 <= t <= t1:
            w = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
            return (1 - w) * A[n0] + w * A[n1], {n0: 1 - w, n1: w}


for ds in SETS:
    J = SAMPLES["sets"][ds]["j"]
    KEY = np.array([SAMPLES["sets"][ds]["key_of_j"][str(j)] for j in J])
    TJ = SAMPLES["sets"][ds]["timing"]
    TJ = [j for j in TJ if all((ds, j, s) in TIM for s in ("stock280", "stock560", "stock1120", "casc", "t280", "t560", "t1120", "zt_p1120"))]
    TKEY = np.array([SAMPLES["sets"][ds]["key_of_j"][str(j)] for j in TJ])
    pos = {j: i for i, j in enumerate(J)}
    tix = np.array([pos[j] for j in TJ], int)
    miss = {w: sum(thinkrow(ds, j, w) is None for j in J) for w in TH_ROWS}
    miss["feat"] = sum((ds, j) not in FEAT for j in J)
    res["missing"][ds] = miss
    if any(miss.values()) or len(TJ) == 0:
        print(f"{ds}: incomplete rows {miss}, timed questions {len(TJ)}: skipped", flush=True)
        continue
    st = ST[ds]
    A = {f"stock{B}": np.array([st[j]["rows"][f"stock{B}_skip"].get("anls", st[j]["rows"][f"stock{B}_skip"].get("score")) for j in J], float) for B in (280, 560, 1120)}
    A["mt_p560"] = np.array([st[j]["rows"]["mt_p560"].get("anls", st[j]["rows"]["mt_p560"].get("score")) for j in J], float)
    TR = {w: [thinkrow(ds, j, w) for j in J] for w in TH_ROWS}
    for w in TH_ROWS:
        A[w] = np.array([r["score"] for r in TR[w]], float)
    e1 = np.array([st[j]["rows"]["stock560_skip"]["entropy"] for j in J])
    e1120 = np.array([st[j]["rows"]["stock1120_skip"]["entropy"] for j in J])
    F = [FEAT[(ds, j)] for j in J]
    e2 = np.array([f["e2"] for f in F])
    stage2 = e1 > T1
    NG = {"stock560": np.array([st[j]["rows"]["stock560_skip"]["n_new"] for j in J], float),
          "mt_p560": np.array([st[j]["rows"]["mt_p560"]["n_new"] for j in J], float),
          **{w: np.array([r["n_gen"] for r in TR[w]], float) for w in TH_ROWS}}
    for B in (280, 1120):
        NG[f"stock{B}"] = np.array([st[j]["rows"][f"stock{B}_skip"]["n_new"] for j in J], float)
    GS = gate_scores(F)
    # timing components on the timed questions
    def tm(s, comp="total"):
        return np.array([TIM[(ds, j, s)]["ms"][comp] for j in TJ], float)
    TT = {f"stock{B}": tm(f"stock{B}") for B in (280, 560, 1120)}
    for w in TH_ROWS:
        TT[w] = tm(w)
    C = {c: tm("casc", c) for c in ("s1_ft", "a1_dec", "s2_ft", "a2_dec")}
    GT = {arm: tm("casc", f"gate_{arm}") for arm in GATE["arms"]}
    TT["mt_p560"] = C["s1_ft"] + C["s2_ft"] + C["a2_dec"]
    bc, bt = Boot("c", len(J), KEY), Boot("c", len(TJ), TKEY)
    bq = Boot("q", len(J))
    R = {"n": len(J), "images": int(len(set(KEY))), "timed": len(TJ), "rows": {}, "points": {}, "cmp": {}, "verdict": {}}

    def add_row(name, score_vec, time_vec, think_vec, gen_vec, note=""):
        R["rows"][name] = {"score": float(score_vec.mean()), "score_ci_c": ci(bc, score_vec)[1:], "think_rate": float(np.mean(think_vec)),
                           "gen_tokens": float(np.mean(gen_vec)), "time_ms": float(np.mean(time_vec)), "note": note}

    one, zero = np.ones(len(J)), np.zeros(len(J))
    for B in (280, 560, 1120):
        add_row(f"stock{B}", A[f"stock{B}"], TT[f"stock{B}"], zero, NG[f"stock{B}"])
    for w in TH_ROWS:
        add_row(w, A[w], TT[w], np.array([r["think_opened"] for r in TR[w]], float), NG[w], "think_rate = share with a thought channel")
    add_row("mt_p560", A["mt_p560"], TT["mt_p560"], zero, NG["mt_p560"])

    # ---- cascades
    def casc(stage, gtrn=False, gate_ms=None):
        """stage: per-question 1 / 2 / 3 over J -> (scores over J, times over TJ, generated tokens over J)."""
        sc = np.where(stage == 1, A["stock560"], np.where(stage == 2, A["mt_p560"], A["zt_p1120"]))
        if gtrn:
            gen = np.where(stage == 1, NG["stock560"], NG["stock560"] + NG["mt_p560"] + np.where(stage == 3, NG["zt_p1120"], 0))
        else:
            gen = np.where(stage == 1, NG["stock560"], np.where(stage == 2, NG["mt_p560"], NG["zt_p1120"]))
        s = stage[tix]
        if gtrn:
            t = C["s1_ft"] + C["a1_dec"] + np.where(s >= 2, C["s2_ft"] + C["a2_dec"] + gate_ms + np.where(s == 3, TT["zt_p1120"], 0), 0)
        else:
            t = C["s1_ft"] + np.where(s == 1, C["a1_dec"], C["s2_ft"] + np.where(s == 2, C["a2_dec"], TT["zt_p1120"]))
        return sc, t, gen

    PT = {}                    # point name -> (scores over J, times over TJ, think indicator over J, gen over J)
    for p in PTS:
        T2 = GATE["gent"][p]
        stg = np.where(~stage2, 1, np.where(e2 <= T2, 2, 3))
        sc, t, gen = casc(stg)
        PT[f"{p}_gent"] = (sc, t, (stg == 3).astype(float), gen, stg)
        for arm in GATE["arms"]:
            per = []
            for s in sorted(GATE["arms"][arm]["seeds"]):
                tau = GATE["arms"][arm]["seeds"][s]["thr"][p]
                stg_s = np.where(~stage2, 1, np.where(GS[(arm, s)] <= tau, 2, 3))
                per.append((*casc(stg_s, True, GT[arm]), stg_s))
            PT[f"{p}_{arm}"] = (np.mean([x[0] for x in per], 0), np.mean([x[1] for x in per], 0), np.mean([(x[3] == 3) for x in per], 0),
                                np.mean([x[2] for x in per], 0), None)
            PT[f"{p}_{arm}"] = PT[f"{p}_{arm}"] + ([x[0] for x in per],)
        # B2 (gated thinking alone)
        think = e1120 > GATE["b2"][p]
        tthink = think[tix]
        PT[f"{p}_b2"] = (np.where(think, A["t1120"], A["stock1120"]), np.where(tthink, tm("stock1120", "llm") + TT["t1120"], TT["stock1120"]),
                         think.astype(float), np.where(think, NG["t1120"], NG["stock1120"]), None)
    for nm, v in PT.items():
        add_row(nm, v[0], v[1], v[2], v[3])

    # ---- B1 hull and B2 line
    hull_pts = {w: (float(TT[w].mean()), float(A[w].mean())) for w in ("stock280", "stock560", "stock1120", "t280", "t560", "t1120")}
    HV = frontier(hull_pts)
    B2V = sorted([("stock1120", (float(TT["stock1120"].mean()), float(A["stock1120"].mean())))] +
                 [(f"{p}_b2", (float(PT[f"{p}_b2"][1].mean()), float(PT[f"{p}_b2"][0].mean()))) for p in PTS] +
                 [("t1120", (float(TT["t1120"].mean()), float(A["t1120"].mean())))], key=lambda kv: kv[1][0])
    AX = {**A, **{nm: v[0] for nm, v in PT.items()}}
    R["hull_vertices"] = [[n, t, s] for n, (t, s) in HV]
    R["b2_line"] = [[n, t, s] for n, (t, s) in B2V]

    def judge(tag):
        """MATCH / HULL / GATE for the three points of gate `tag` (gent or an arm)."""
        out = {"points": {}}
        for p in PTS:
            sc, t = PT[f"{p}_{tag}"][0], PT[f"{p}_{tag}"][1]
            tm_ = float(t.mean())
            ref1, w1 = line_ref(tm_, HV, AX)
            ref2, w2 = line_ref(tm_, B2V, AX)
            d0 = ci(bc, sc - A["t1120"])
            out["points"][p] = {"score": float(sc.mean()), "time_ms": tm_, "time_pct_t1120": 100 * tm_ / float(TT["t1120"].mean()),
                                "minus_t1120": d0, "minus_t1120_q": ci(bq, sc - A["t1120"]), "minus_B1": ci(bc, sc - ref1), "B1_weights": w1,
                                "minus_B2": ci(bc, sc - ref2), "B2_weights": w2, "time_minus_t1120_ms": ci(bt, t - TT["t1120"], ),
                                "think_rate": float(PT[f"{p}_{tag}"][2].mean()), "think_rate_timed": float(PT[f"{p}_{tag}"][2][tix].mean())}
        order = sorted(PTS, key=lambda p: out["points"][p]["time_ms"])
        cand = next((p for p in order if out["points"][p]["minus_t1120"][1] > -0.010), None)
        if cand is None:
            match = False
        else:
            match = out["points"][cand]["time_minus_t1120_ms"][2] < 0
        out["match_point"] = cand
        out["match_time_ratio"] = None if cand is None else out["points"][cand]["time_ms"] / float(TT["t1120"].mean())
        out["MATCH"] = bool(match)
        out["HULL"] = sum(out["points"][p]["minus_B1"][1] > 0 for p in PTS) >= 2
        out["GATE"] = sum(out["points"][p]["minus_B2"][1] > 0 for p in PTS) >= 2
        return out

    R["verdict"]["gent"] = judge("gent")
    if TRN:
        R["verdict"]["gtrn"] = judge(SEL)
    for arm in GATE["arms"]:
        if arm != SEL:
            R["verdict"][f"arm_{arm}"] = judge(arm)
    # ---- trained component
    R["trained"] = {"rates_passing": None}
    R["arm_pairs"] = {}
    for p in (PTS if TRN else []):
        d = PT[f"{p}_{SEL}"][0] - PT[f"{p}_gent"][0]
        R["trained"][p] = {"gtrn_minus_gent": ci(bc, d), "pass": bool(ci(bc, d)[1] > 0)}
    if TRN:
        R["trained"]["rates_passing"] = sum(R["trained"][p]["pass"] for p in PTS)
    for a_, b_ in () if not TRN else (("cnn", "tf"), ("cnn", "mlp"), ("tf", "mlp"), ("mlp", "lr"), ("cnn_h", "tf_h"), ("cnn_h", "mlp_h"), ("tf_h", "mlp_h"),
                   ("mlp_h", "mlp"), ("cnn_h", "cnn"), ("tf_h", "tf"), ("probe", "lr")):
        for p in PTS:
            d = PT[f"{p}_{a_}"][0] - PT[f"{p}_{b_}"][0]
            per = [float((x - y).mean()) for x, y in zip(PT[f"{p}_{a_}"][5], PT[f"{p}_{b_}"][5])]
            R["arm_pairs"][f"{a_} - {b_} @ {p}"] = {"seed_avg": ci(bc, d), "per_seed": per}
    # ---- AUROC for "thinking beats a2"
    y = A["zt_p1120"] > A["mt_p560"]
    R["auroc"] = {"label_rate_stage2": float(y[stage2].mean()), "label_rate_all": float(y.mean()),
                  "gent_e2": {"stage2": G10.auroc(e2[stage2], y[stage2]), "all": G10.auroc(e2, y)}}
    for arm in GATE["arms"]:
        v = [G10.auroc(GS[(arm, s)][stage2], y[stage2]) for s in sorted(GATE["arms"][arm]["seeds"])]
        R["auroc"][arm] = {"stage2_mean": float(np.mean(v)), "stage2_sd": float(np.std(v)), "per_seed": v}
    # ---- timing inversion
    th = {w: np.array([r["think_tokens"] for r in TR[w]], float) for w in ("t280", "t560", "t1120")}
    R["inversion"] = {"think_tokens_t280_minus_t1120": ci(bc, th["t280"] - th["t1120"]),
                      "think_tokens_t560_minus_t1120": ci(bc, th["t560"] - th["t1120"]),
                      "time_t280_minus_t1120_ms": ci(bt, TT["t280"] - TT["t1120"]), "time_t560_minus_t1120_ms": ci(bt, TT["t560"] - TT["t1120"])}
    R["inversion"]["SUBSTITUTION"] = R["inversion"]["think_tokens_t280_minus_t1120"][1] > 0
    R["inversion"]["INVERSION"] = R["inversion"]["time_t280_minus_t1120_ms"][1] > 0
    tab = {}
    for w in ("t280", "t560", "t1120", "t1120pool6", "zt_p1120"):
        tr = [TIM[(ds, j, w)] for j in TJ if (ds, j, w) in TIM]
        tab[w] = {"timed_n": len(tr), "time_ms": float(np.mean([r["ms"]["total"] for r in tr])), "prefill_ms": float(np.mean([r["ms"]["prefill"] for r in tr])),
                  "decode_ms": float(np.mean([r["ms"]["dec"] for r in tr])), "ms_per_decoded_token": float(np.mean([r["ms_per_decoded_token"] for r in tr])),
                  "timed_think_tokens": float(np.mean([r["think_tokens"] for r in tr])), "timed_n_gen": float(np.mean([r["n_gen"] for r in tr]))}
        if w in th:
            tab[w]["think_tokens_full_rows"] = float(th[w].mean())
            tab[w]["score"] = float(A[w].mean())
    # pool6 on its 700 sample, paired with t1120 on the same questions
    P6J = SAMPLES["sets"][ds]["pool6"]
    p6 = [NEW.get((ds, j, "t1120pool6")) for j in P6J]
    if all(r is not None for r in p6):
        ix6 = np.array([pos[j] for j in P6J]); b6 = Boot("c", len(P6J), KEY[ix6])
        s6 = np.array([r["score"] for r in p6]); k6 = np.array([r["think_tokens"] for r in p6], float)
        tab["t1120pool6"].update(score_700=float(s6.mean()), t1120_score_700=float(A["t1120"][ix6].mean()), minus_t1120_700=ci(b6, s6 - A["t1120"][ix6]),
                                 think_tokens_700=float(k6.mean()), think_minus_t1120_700=ci(b6, k6 - th["t1120"][ix6]),
                                 thought_channel_share_700=float(np.mean([r["think_opened"] for r in p6])))
        tp6 = np.array([TIM[(ds, j, "t1120pool6")]["ms"]["total"] for j in TJ])
        tab["t1120pool6"]["time_minus_t1120_ms"] = ci(bt, tp6 - TT["t1120"])
    else:
        res["missing"][ds]["t1120pool6"] = sum(r is None for r in p6)
    R["inversion"]["table"] = tab
    # ---- reported only: stage 2 settles questions unsure after stage 1
    R["stage2_settles"] = {}
    for p in PTS:
        stg = PT[f"{p}_gent"][4]
        n2 = int(stage2.sum())
        R["stage2_settles"][p] = {"unsure_after_stage1": n2, "stop_at_stage2": int((stg == 2).sum()),
                                  "stop_at_stage2_and_a2_right": int(((stg == 2) & (A["mt_p560"] >= 0.5)).sum()),
                                  "share_of_unsure_settled": float(((stg == 2) & (A["mt_p560"] >= 0.5)).sum() / max(n2, 1))}
    # real execution check of lbt50 G-ent on the timed questions
    rl = [TIM.get((ds, j, "real_lbt50_gent")) for j in TJ]
    if all(r is not None for r in rl):
        real_t = np.array([r["ms"]["total"] for r in rl]); real_s = np.array([r["stage"] for r in rl])
        R["real_lbt50_gent"] = {"real_ms": float(real_t.mean()), "composed_ms": float(PT["lbt50_gent"][1].mean()),
                                "stage_agreement": int((real_s == PT["lbt50_gent"][4][tix]).sum()), "n": len(TJ)}
    R["feat_vs_stored"] = {k: int(sum(bool(f[k]) for f in F)) for k in ("eq_a1", "eq_e1", "eq_band", "eq_a2")}
    R["timed_answer_agreement"] = {w: int(sum(TIM[(ds, j, w)]["answer"] == thinkrow(ds, j, w)["answer"] for j in TJ)) for w in TH_ROWS}
    R["gen_stats"] = {w: {"no_thought_channel": int(sum(not r["think_opened"] for r in TR[w])), "unfinished": int(sum(not r["finished_thinking"] for r in TR[w])),
                          "hit_cap": int(sum(bool(r["hit_cap"]) for r in TR[w])), "answers_over_8_words": int(sum(len(r["answer"].split()) > 8 for r in TR[w])),
                          "empty": int(sum(r["answer"] == "" for r in TR[w])), "mean_think_tokens": float(np.mean([r["think_tokens"] for r in TR[w]]))} for w in TH_ROWS}
    res["sets"][ds] = R

# ---- thinking-skip control (InfographicVQA, 700)
CJ = SAMPLES["sets"]["InfographicVQA"]["control"]
ctl = {}
for w in ("t1120", "ctl_rep", "zt_p1120", "ctl_rand"):
    rs = [thinkrow("InfographicVQA", j, w) for j in CJ]
    if all(r is not None for r in rs):
        ctl[w] = {"n": len(rs), "thought_channel_share": float(np.mean([r["think_opened"] for r in rs])), "think_tokens": float(np.mean([r["think_tokens"] for r in rs])),
                  "score": float(np.mean([r["score"] for r in rs]))}
    else:
        ctl[w] = {"missing": sum(r is None for r in rs)}
res["control"] = ctl
# ---- reported only (2026-11-21): does the F19 refiner shorten thinking at budget 280? (InfographicVQA, the 700 list)
ri = [NEW.get(("InfographicVQA", j, "t280inj")) for j in CJ]
rr_ = [NEW.get(("InfographicVQA", j, "t280ref")) for j in CJ]
if all(r is not None for r in ri + rr_):
    br = Boot("c", len(CJ), [SAMPLES["sets"]["InfographicVQA"]["key_of_j"][str(j)] for j in CJ])
    v = lambda rs, k: np.array([float(r[k]) for r in rs])
    res["refiner_thinking"] = {"n": len(CJ), "t280inj": {"score": float(v(ri, "score").mean()), "think_tokens": float(v(ri, "think_tokens").mean()),
                                                        "skip_rate": float(1 - v(ri, "think_opened").mean())},
                               "t280ref": {"score": float(v(rr_, "score").mean()), "think_tokens": float(v(rr_, "think_tokens").mean()),
                                           "skip_rate": float(1 - v(rr_, "think_opened").mean())},
                               "ref_minus_inj": {"think_tokens": ci(br, v(rr_, "think_tokens") - v(ri, "think_tokens")),
                                                 "skip_rate": ci(br, (1 - v(rr_, "think_opened")) - (1 - v(ri, "think_opened"))),
                                                 "score": ci(br, v(rr_, "score") - v(ri, "score"))}}
else:
    res["refiner_thinking"] = {"missing": sum(r is None for r in ri + rr_)}
rc = sorted(glob.glob(os.path.join(D, "eval", "refcheck_*.json")))
res["refiner_check"] = {os.path.basename(p_): {k: v for k, v in json.load(open(p_)).items() if not k.endswith("_answers")} for p_ in rc}
stp = sorted(glob.glob(os.path.join(D, "selftest_*", "selftest_summary.json")))
res["selftest"] = {os.path.basename(os.path.dirname(p)): json.load(open(p)) for p in stp}
res["rendered_prompts"] = next((v.get("rendered") for v in res["selftest"].values() if v.get("rendered")), None)

# ---- overall verdicts
done = [ds for ds in SETS if ds in res["sets"]]
for tag in (("gent", "gtrn") if TRN else ("gent",)):
    m = sum(res["sets"][ds]["verdict"][tag]["MATCH"] for ds in done)
    gg = sum(res["sets"][ds]["verdict"][tag]["GATE"] for ds in done)
    both = sum(res["sets"][ds]["verdict"][tag]["MATCH"] and res["sets"][ds]["verdict"][tag]["GATE"] for ds in done)
    # STRICT reading binds (coordinator's ruling, 2026-11-18): WIN = >= 2 datasets on each of which MATCH and GATE both hold;
    # PARTIAL = MATCH on >= 2 datasets otherwise; NO = MATCH on < 2. The looser reading is printed as information only.
    v = "WIN" if both >= 2 else ("PARTIAL" if m >= 2 else "NO")
    vl = "WIN" if (m >= 2 and gg >= 2) else ("PARTIAL" if m >= 2 else "NO")
    res[f"overall_{tag}"] = {"verdict": v if len(done) == 3 else f"INCOMPLETE ({v} on {len(done)} sets)", "MATCH_sets": m, "GATE_sets": gg,
                             "MATCH_and_GATE_same_set": both, "loose_reading_info_only": vl, "readings_agree": v == vl}
if TRN:
    helps = sum(res["sets"][ds]["trained"]["rates_passing"] >= 2 for ds in done)
    res["trained_gate"] = "TRAINED GATE HELPS" if helps >= 2 else "DOES NOT HELP"
else:
    helps = None
    res["trained_gate"] = "TRAINED GATE HELPS: NOT RUN (discarded by user decision before any gate was trained or scored; thresholds-only gate file)"
    res["overall_gtrn"] = {"verdict": "NOT RUN (discarded by user decision before any gate was trained or scored)", "MATCH_sets": None, "GATE_sets": None, "MATCH_and_GATE_same_set": None, "loose_reading_info_only": None}
sub = sum(res["sets"][ds]["inversion"]["SUBSTITUTION"] for ds in done)
inv = sum(res["sets"][ds]["inversion"]["INVERSION"] for ds in done)
res["inversion_verdict"] = "INVERSION CONFIRMED" if inv >= 2 else ("SUBSTITUTION ONLY" if sub >= 2 else "NO")
json.dump(res, open(os.path.join(D, "summary.json"), "w"), indent=1, default=float)

# ---- markdown
L = ["# Paper P10 phase 1: think longer or look closer (validation)", "",
     "Rule: `notes/decisions.md`, entry \"2026-11-18: P10 'think longer or look closer' (merged run ...)\"; implementation entry of the same date. "
     f"Gate file sha256 `{args.gate_sha}` (committed before this summary). Binding CIs: paired image-cluster bootstrap, {args.boot} resamples. "
     "Time = PIL image to the last answer token, batch 1, composed per timed question from the stages it ran.", "",
     "## Verdicts (mechanical)", "",
     f"- **Overall, G-ent: {res['overall_gent']['verdict']}** (strict reading; MATCH and GATE on the same dataset: {res['overall_gent']['MATCH_and_GATE_same_set']}; "
     f"MATCH on {res['overall_gent']['MATCH_sets']}, GATE on {res['overall_gent']['GATE_sets']} datasets; looser reading, information only: {res['overall_gent']['loose_reading_info_only']})",
     f"- **Overall, G-trn ({SEL}, seed-averaged): {res['overall_gtrn']['verdict']}** (strict; same set {res['overall_gtrn']['MATCH_and_GATE_same_set']}; MATCH {res['overall_gtrn']['MATCH_sets']}, "
     f"GATE {res['overall_gtrn']['GATE_sets']}; looser reading, information only: {res['overall_gtrn']['loose_reading_info_only']})",
     f"- **{res['trained_gate']}** (datasets with >= 2 rates passing: {helps})",
     f"- **Timing inversion: {res['inversion_verdict']}** (SUBSTITUTION on {sub}, INVERSION on {inv} datasets)", "",
     "| Dataset | G-ent MATCH | G-ent HULL | G-ent GATE | G-trn MATCH | G-trn HULL | G-trn GATE | SUBSTITUTION | INVERSION |", "|---|---|---|---|---|---|---|---|---|"]
for ds in done:
    v = res["sets"][ds]["verdict"]; iv = res["sets"][ds]["inversion"]
    yn = lambda b: "yes" if b else "no"
    g_ = v.get("gtrn")
    L.append(f"| {ds} | {yn(v['gent']['MATCH'])} | {yn(v['gent']['HULL'])} | {yn(v['gent']['GATE'])} | {yn(g_['MATCH']) if g_ else 'not run'} | {yn(g_['HULL']) if g_ else 'not run'} | "
             f"{yn(g_['GATE']) if g_ else 'not run'} | {yn(iv['SUBSTITUTION'])} | {yn(iv['INVERSION'])} |")
for ds in done:
    R = res["sets"][ds]
    t11 = R["rows"]["t1120"]["time_ms"]
    L += ["", f"## {ds} (n = {R['n']}, {R['images']} images; {R['timed']} timed questions)", "",
          "| Setting | Score | 95% CI (c) | Thinking rate | Generated tokens / q | Time (ms) | % of t1120 time |", "|---|---|---|---|---|---|---|"]
    for nm, r in R["rows"].items():
        L.append(f"| {nm} | {r['score']:.4f} | [{r['score_ci_c'][0]:.3f}, {r['score_ci_c'][1]:.3f}] | {100 * r['think_rate']:.1f}% | {r['gen_tokens']:.1f} | "
                 f"{r['time_ms']:.0f} | {100 * r['time_ms'] / t11:.0f}% |")
    L += ["", f"B1 frontier vertices: {[(v[0], round(v[1]), round(v[2], 4)) for v in R['hull_vertices']]}; B2 line: {[(v[0], round(v[1]), round(v[2], 4)) for v in R['b2_line']]}", ""]
    for tag, lab in ((("gent", "G-ent"), ("gtrn", f"G-trn ({SEL})")) if TRN else (("gent", "G-ent"),)):
        V = R["verdict"][tag]
        L += [f"**{lab}**: MATCH {V['MATCH']} (point {V['match_point']}, time ratio {V['match_time_ratio'] if V['match_time_ratio'] is None else round(V['match_time_ratio'], 3)}), HULL {V['HULL']}, GATE {V['GATE']}", "",
              "| Point | Score | − t1120 [CI] | − B1 [CI] | − B2 [CI] | Time ms (% t1120) | time − t1120 ms [CI] | think rate (timed) |", "|---|---|---|---|---|---|---|---|"]
        for p in PTS:
            q = V["points"][p]
            L.append(f"| {p} | {q['score']:.4f} | {fmt(q['minus_t1120'])} | {fmt(q['minus_B1'])} | {fmt(q['minus_B2'])} | {q['time_ms']:.0f} ({q['time_pct_t1120']:.0f}%) | "
                     f"{fmt(q['time_minus_t1120_ms'], 0)} | {100 * q['think_rate']:.1f}% ({100 * q['think_rate_timed']:.0f}%) |")
        L.append("")
    L += ["Trained component (G-trn seed-avg − G-ent): " + ("; ".join(f"{p} {fmt(R['trained'][p]['gtrn_minus_gent'])}" for p in PTS) if TRN else "not run"), "",
          "Arm pairs (seed-averaged, per-seed means): " + "; ".join(f"{k}: {fmt(v['seed_avg'])} {[round(x, 3) for x in v['per_seed']]}" for k, v in R["arm_pairs"].items()), "",
          f"AUROC (thinking beats a2), stage-2 questions: G-ent e2 {R['auroc']['gent_e2']['stage2']:.3f}; " +
          "; ".join(f"{a} {R['auroc'][a]['stage2_mean']:.3f} ± {R['auroc'][a]['stage2_sd']:.3f}" for a in GATE["arms"]) + f" (label rate {R['auroc']['label_rate_stage2']:.3f})", "",
          "Timing inversion: think tokens t280 − t1120 " + fmt(R["inversion"]["think_tokens_t280_minus_t1120"], 1) + ", t560 − t1120 " + fmt(R["inversion"]["think_tokens_t560_minus_t1120"], 1)
          + "; time t280 − t1120 " + fmt(R["inversion"]["time_t280_minus_t1120_ms"], 0) + " ms, t560 − t1120 " + fmt(R["inversion"]["time_t560_minus_t1120_ms"], 0) + " ms", "",
          "| Thinking row | Score | think tokens (full rows) | timed think tokens | ms / decoded token | prefill ms | decode ms | time ms |", "|---|---|---|---|---|---|---|---|"]
    for w, t in R["inversion"]["table"].items():
        L.append(f"| {w} | {t.get('score', t.get('score_700', float('nan'))):.4f} | {t.get('think_tokens_full_rows', t.get('think_tokens_700', float('nan'))):.0f} | {t['timed_think_tokens']:.0f} | "
                 f"{t['ms_per_decoded_token']:.1f} | {t['prefill_ms']:.0f} | {t['decode_ms']:.0f} | {t['time_ms']:.0f} |")
    if "minus_t1120_700" in R["inversion"]["table"]["t1120pool6"]:
        p6 = R["inversion"]["table"]["t1120pool6"]
        L += ["", f"t1120pool6 on its 700: score {p6['score_700']:.4f} vs t1120 {p6['t1120_score_700']:.4f}, − t1120 {fmt(p6['minus_t1120_700'])}; think tokens − t1120 "
              f"{fmt(p6['think_minus_t1120_700'], 1)}; time − t1120 {fmt(p6['time_minus_t1120_ms'], 0)} ms"]
    L += ["", "Stage 2 settles (G-ent): " + json.dumps(R["stage2_settles"]), "", "Real lbt50 G-ent execution: " + json.dumps(R.get("real_lbt50_gent")), "",
          "Stage-1/2 features vs stored rows (equal of n): " + json.dumps(R["feat_vs_stored"]) + "; timed batch-1 answers equal to the accuracy rows: " + json.dumps(R["timed_answer_agreement"]), "",
          "Generation stats: " + json.dumps(R["gen_stats"])]
if TRN:
    L += ["", "## Gate arms (fitting set, 20% model-selection split, stage-2 questions; 100% models)", "",
          "| Arm | Features | Parameters | AUROC sel. (mean ± sd over seeds) | best val loss (mean) |", "|---|---|---|---|---|"]
    for a_, v_ in GATE["arms"].items():
        lc_ = GATE["learning_curve"][a_]["1.0"]
        L.append(f"| {a_}{' (selected)' if a_ == SEL else ''} | {v_['features']} | {v_['params']:,} | {lc_['auroc_mean']:.3f} ± {lc_['auroc_sd']:.3f} | {lc_['val_loss_mean']:.4f} |")
    L += ["", f"G-ent (e2) AUROC on the same questions: {GATE['auroc_selection_stage2_gent_e2']:.3f}", "",
          "## Learning curve (reported): held-out AUROC / loss against the fitting-split fraction", "",
          "| Arm | " + " | ".join(f"{int(100 * f)}% (n = {GATE['learning_curve'][next(iter(GATE['learning_curve']))][str(f)]['n_train']})" for f in GATE["fracs"]) + " |",
          "|---|" + "---|" * len(GATE["fracs"])]
    for a_ in GATE["arms"]:
        L.append(f"| {a_} | " + " | ".join(f"{GATE['learning_curve'][a_][str(f)]['auroc_mean']:.3f} ± {GATE['learning_curve'][a_][str(f)]['auroc_sd']:.3f} / "
                                           f"{GATE['learning_curve'][a_][str(f)]['val_loss_mean']:.4f}" for f in GATE["fracs"]) + " |")
else:
    L += ["", "## Gate arms", "", "Not run (discarded by user decision before any gate was trained or scored; thresholds-only gate file: G-ent, B2 and T1 thresholds only)."]
for ds in done:
    L += ["", f"### All gate arms as cascades, {ds} (seed-averaged; MATCH / HULL / GATE per arm)", "", "| Arm | lbt25 | lbt50 | lbt75 | MATCH | HULL | GATE |", "|---|---|---|---|---|---|---|"]
    for a_ in ["gent"] + list(GATE["arms"]):                # GATE["arms"] is empty for a thresholds-only gate file
        V_ = res["sets"][ds]["verdict"]["gent" if a_ == "gent" else ("gtrn" if a_ == SEL else f"arm_{a_}")]
        L.append(f"| {a_} | " + " | ".join(f"{V_['points'][p]['score']:.4f} ({V_['points'][p]['time_pct_t1120']:.0f}%)" for p in PTS) +
                 f" | {V_['MATCH']} | {V_['HULL']} | {V_['GATE']} |")
L += ["", "## Thinking-skip control (InfographicVQA, 700 questions; reported, no verdict)", "", "| Row | Thought channel | Think tokens | Score |", "|---|---|---|---|"]
for w, c in ctl.items():
    L.append(f"| {w} | {100 * c['thought_channel_share']:.1f}% | {c['think_tokens']:.0f} | {c['score']:.4f} |" if "n" in c else f"| {w} | missing {c['missing']} | | |")
L += ["", "## Refiner and thinking at budget 280 (InfographicVQA, 700 questions; reported only, 2026-11-21 entry)", "",
      "```", json.dumps(res["refiner_thinking"], indent=1), "```", "", "Check before the rows (thinking off, this path vs stored F19 predictions): " + json.dumps(res["refiner_check"])]
L += ["", "Rendered prompts:", "", "```", json.dumps(res["rendered_prompts"], indent=1), "```", "", "## Missing rows", "", "```", json.dumps(res["missing"]), "```",
      "", "## Inputs (sha256)", "", "```", json.dumps(res["inputs"], indent=1), "```"]
open(os.path.join(D, "summary.md"), "w").write("\n".join(L))
print(f"G-ent {res['overall_gent']} | G-trn {res['overall_gtrn']} | {res['trained_gate']} | {res['inversion_verdict']}")
