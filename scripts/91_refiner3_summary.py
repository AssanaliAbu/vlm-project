"""Summary of refiner run 3 (rules: notes/decisions.md, "Refiner run 3 rule (coordinator)" and its amendments of
2026-11-21, all written before any result). CPU only.

Inputs (layout written by scripts/run_refiner3.sh and copied off the pod by scripts/watch_refiner3.sh):
  ROOT/split/split_report.json, ROOT/split/eval_qid_dhash.json      scripts/88, scripts/93 evalmap
  ROOT/train/rung{R}_t{4R}/{summary.json, train_log.jsonl, val_log.jsonl, val_ref.json, best/best.json}
  ROOT/eval/rung{R}[_conv|_attn]/preds_{InfographicVQA,DocVQA}.jsonl  scripts/40; rows "stock", "28k/<arch>:<seed>" (best-val),
        "28kfinal/<arch>:<seed>" (final), "4k/conv:<seed>" (run-2 Run A finals), "4k/attn:<seed>" (run-1 finals), one batch
        (or one job per arm family, each with its own stock and 4k rows: folders rung{R}_conv / rung{R}_attn)
  ROOT/transfer/rung{R}/preds_<set>.jsonl                           scripts/40; rows "stock", "28k/<arch>:<seed>"
  RUN2 (outputs/results/refiner_run2): runA/rung{R} (4k CNN), transfer_old/rung{R} (4k Transformer), stock_next/b{280,560}.

Statistics as scripts/41 (run 2): paired bootstrap over questions, 2,000 resamples, numpy default_rng(0) per n; no clustering
(run 2 did not cluster). Gain = seed-averaged score minus the stock row of the same batch. 28k - 4k = per-question
difference of the two gains. A family enters a verdict only with all 3 seeds present and none diverged (diverged arms,
from best.json, are listed and left out of every mean). DATA HELPS uses the same-batch 4k CNN rows only; if they are
missing, or the question sets differ, the verdict is "not evaluable". Pairing with run-2 files is checked on content
(gold answers / source ids per question id, and the stock-prediction agreement rate is shown); if any content differs,
the paired numbers are replaced by "not pairable".

Usage: python scripts/91_refiner3_summary.py --root outputs/results/refiner_run3 [--run2 outputs/results/refiner_run2]
"""
import argparse, json, math, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--run2", default="outputs/results/refiner_run2")
ap.add_argument("--near", type=int, default=4)
ap.add_argument("--out", default=None)
args = ap.parse_args()
REPS, SEEDS, ARCHS = 2000, (0, 1, 2), ("conv", "attn")
NAME = {"conv": "CNN", "attn": "Transformer"}
NEXT = {140: 280, 280: 560}
RUNGS = ((140, 560), (280, 1120))
MAIN = ("InfographicVQA", "DocVQA")
UNSEEN = ("OCRBench", "AI2D", "MMStar", "POPE")
FAMILY_TRAINED = ("ChartQA", "TextVQA")   # their train splits are in the mix (chartqa / textvqa sources, 15% each)
CONTENT = ("answers", "answer", "src_id")
_idx = {}


def idx(n):
    if n not in _idx:
        _idx[n] = np.random.default_rng(0).integers(0, n, size=(REPS, n))
    return _idx[n]


def ci(d):
    d = np.asarray(d, float)
    m = d[idx(len(d))].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def fmt(d):
    m, lo, hi = ci(d)
    return f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def ratio_ci(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    I = idx(len(num))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num[I].mean(1) / den[I].mean(1)
    return num.mean() / den.mean(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def load(path):
    """-> dict(q=[qid], S={row: scores}, P={row: preds}, C={qid: content}) or None."""
    if not os.path.exists(path): return None
    recs = jl(path)
    if not recs: return None   # empty file (job started, nothing written yet)
    names = list(recs[0]["rows"])
    return {"q": [r["qid"] for r in recs], "S": {n: np.array([r["rows"][n]["score"] for r in recs], float) for n in names},
            "P": {n: [r["rows"][n]["pred"] for r in recs] for n in names},
            "C": {r["qid"]: json.dumps({k: r.get(k) for k in CONTENT}, sort_keys=True, default=str) for r in recs}}


def pair(cur, other):
    """Align another file to cur's questions. -> (ok, keep idx in cur, other's arrays re-ordered, note). ok = same question set
    and identical stored content per question."""
    pos = {x: i for i, x in enumerate(other["q"])}
    keep = [i for i, x in enumerate(cur["q"]) if x in pos]
    same_set = len(keep) == len(cur["q"]) == len(other["q"])
    diff = sum(cur["C"][cur["q"][i]] != other["C"][cur["q"][i]] for i in keep)
    order = [pos[cur["q"][i]] for i in keep]
    S = {n: v[order] for n, v in other["S"].items()}
    agree = np.mean([cur["P"]["stock"][i] == other["P"]["stock"][j] for i, j in zip(keep, order)]) if keep else float("nan")
    sets = "identical" if same_set else f"DIFFER ({len(cur['q'])} vs {len(other['q'])}, {len(keep)} common)"
    note = f"question sets {sets}; stored content differs on {diff} questions; stock predictions agree on {100 * agree:.1f}%"
    return same_set and diff == 0, keep, S, note


diverged = {}
for R, T in RUNGS:
    p = os.path.join(args.root, "train", f"rung{R}_t{T}", "best", "best.json")
    if os.path.exists(p):
        for spec, v in json.load(open(p))["arms"].items():
            if v.get("diverged"): diverged[(R, spec)] = v.get("diverged_step")
best_step = {}
for R, T in RUNGS:
    p = os.path.join(args.root, "train", f"rung{R}_t{T}", "best", "best.json")
    if os.path.exists(p): best_step[R] = {s: v["step"] for s, v in json.load(open(p))["arms"].items()}


def fam(S, prefix, arch, R, check_div=True):
    """-> (seed-mean array or None, {seed: array}, excluded seeds)."""
    rows, excl = {}, []
    for s in SEEDS:
        n = f"{prefix}{arch}:{s}"
        if n not in S: continue
        if check_div and prefix.startswith("28k") and (R, f"{arch}:{s}") in diverged: excl.append(s); continue
        rows[s] = S[n]
    return (np.mean(list(rows.values()), 0) if rows else None), rows, excl


def seedline(rows, base):
    g = {s: float((r - base).mean()) for s, r in rows.items()}
    return ", ".join(f"s{s} {v:+.4f}" for s, v in g.items()), (max(g.values()) - min(g.values()) if g else float("nan"))


out, verdict = ["# Refiner run 3 summary (28k mix)", ""], []
sp = os.path.join(args.root, "split", "split_report.json")
if os.path.exists(sp):
    s = json.load(open(sp))
    out += [f"Split: manifest sha256 `{s['manifest_sha256']}`, {s['train_rows']} training rows (sha `{s['train_sha256'][:16]}`), "
            f"{s['val_rows']} held-out rows from {s.get('val_images', '?')} images (sha `{s['val_sha256'][:16]}`); dropped from training: "
            f"{s.get('dropped_near_eval_rows', '?')} rows near an evaluation image, {s.get('dropped_near_held_out_rows', '?')} near a held-out "
            f"image; per source: " + "; ".join(f"{k} train {v['train']} / held-out {v['held_out']} (quota {v.get('quota')})"
                                              for k, v in s["per_source"].items()),
            f"Near-duplicate counts (rows within 4 / 8 / 12 bits): {json.dumps(s.get('near_duplicates', {}))}", ""]
if diverged:
    verdict.append("- DIVERGED arms (left out of every mean): " + ", ".join(f"rung {R} {sp_} (step {st})" for (R, sp_), st in diverged.items()))

# ---- training and validation curves
out += ["## Training and held-out validation KL", ""]
second_pass = {}
for R, T in RUNGS:
    d = os.path.join(args.root, "train", f"rung{R}_t{T}")
    if not os.path.exists(os.path.join(d, "val_log.jsonl")): out += [f"- rung {R}: no validation log", ""]; continue
    vl = jl(os.path.join(d, "val_log.jsonl"))
    sm = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else {}
    if sm:
        out.append(f"- rung {R} (teacher {T}): {sm['samples_used']} rows, {sm['steps']} steps, warm-up {sm['warmup']}, "
                   f"{sm['samples_per_s']} samples/s (last session, training only), peak {sm['peak_gb']} GB, git {sm['git']}, "
                   f"env {json.dumps(sm.get('env'))}, resumed {len(sm['resumed_from'])} time(s); params "
                   + ", ".join(f"{a['spec']} {a['n_params']:,}" for a in sm["arms"]) + f"; checks {json.dumps(sm['checks'])}")
    ref = json.load(open(os.path.join(d, "val_ref.json"))) if os.path.exists(os.path.join(d, "val_ref.json")) else None
    out += ["", f"| Arm (rung {R}) | val KL step 0 | best step | best val KL | final val KL |", "|---|---|---|---|---|"]
    for spec in vl[0]["val_kl"]:
        fin = [(r["val_kl"][spec], r["step"]) for r in vl if math.isfinite(r["val_kl"][spec])]
        v, st = min(fin)
        out.append(f"| {spec}{' (DIVERGED)' if (R, spec) in diverged else ''} | {vl[0]['val_kl'][spec]:.4f} | {st} | {v:.4f} | "
                   f"{vl[-1]['val_kl'][spec]:.4f} |")
    if ref:
        for nm, v in ref["val_kl"].items(): out.append(f"| {nm} (4k final, reference) | | | | {v:.4f} |")
    out.append("")
    cnn = [np.mean([r["val_kl"][f"conv:{s}"] for s in SEEDS]) for r in vl]
    if len(cnn) >= 4 and all(math.isfinite(x) for x in cnn[-4:]):
        last2, prev2 = np.mean(cnn[-2:]), np.mean(cnn[-4:-2])
        falling = (prev2 - last2) / prev2 > 0.01
        second_pass[R] = falling
        out.append(f"- CNN seed-mean val KL, last two points {last2:.4f} vs the two before {prev2:.4f} "
                   f"({100 * (prev2 - last2) / prev2:+.2f}% relative): {'STILL FALLING (> 1%)' if falling else 'not falling by > 1%'}")
    else:
        out.append(f"- second-pass test not evaluable ({len(cnn)} validation points, or non-finite CNN values)")
    out.append("")
if second_pass:
    verdict.append(f"- Second pass: {'PROPOSE to the user' if any(second_pass.values()) else 'not proposed'} "
                   f"(CNN val KL still falling at rung(s) {[r for r, f in second_pass.items() if f] or 'none'})")

# ---- main evaluation
emap = os.path.join(args.root, "split", "eval_qid_dhash.json")
near_q = None
if os.path.exists(emap):
    em = json.load(open(emap))["sets"]
    near_q = {ds: {q for q, v in em[ds].items() if v["d_train"] <= args.near} for ds in em}
out += ["## Main evaluation (InfographicVQA val first 2,000; DocVQA val every 2nd, first 2,000)", ""]
gap, cells = {}, {}
for R, _ in RUNGS:
    for ds in MAIN:
        files = {}
        for a in ARCHS:   # the single 19-row batch if complete, else the EVAL_SPLIT job if complete, else the larger partial one
            cands = []
            for d in (f"rung{R}", f"rung{R}_{a}"):
                cur = load(os.path.join(args.root, "eval", d, f"preds_{ds}.jsonl"))
                if cur is not None and f"28k/{a}:0" in cur["S"]: cands.append((d, cur))
            if cands:
                full = [c for c in cands if len(c[1]["q"]) == 2000]
                files[a] = full[0] if full else max(cands, key=lambda c: len(c[1]["q"]))
        if not files: continue
        out += [f"### rung {R}, {ds}", ""]
        m28 = {}
        for a in ARCHS:
            if a not in files: out.append(f"- {NAME[a]}: no evaluation file"); continue
            d, cur = files[a]
            S, st = cur["S"], cur["S"]["stock"]
            m, rows, excl = fam(S, "28k/", a, R)
            n_ok = len(rows)
            if m is None:
                out.append(f"- {NAME[a]} 28k ({d}): NOT EVALUABLE (no usable seed; diverged {excl})"); continue
            m28[a] = (cur, m)
            sl, spr = seedline(rows, st)
            out.append(f"- {NAME[a]} 28k best-val ({d}, n = {len(cur['q'])}, stock-{R} {st.mean():.4f}, seeds used {n_ok}"
                       + (f", excluded diverged {excl}" if excl else "")
                       + ("" if len(cur["q"]) == 2000 else ", PARTIAL") + f"; source {d}): gain {fmt(m - st)}; seed gains {sl} (spread {spr:.4f}); "
                       f"best steps {[best_step.get(R, {}).get(f'{a}:{s}') for s in SEEDS]}")
            mf, rf, _ = fam(S, "28kfinal/", a, R, check_div=False)
            if mf is not None:
                out.append(f"  - 28k final checkpoints (reported, no verdict): gain {fmt(mf - st)}; seed gains {seedline(rf, st)[0]}")
            m4, r4, _ = fam(S, "4k/", a, R, check_div=False)
            if m4 is not None:
                g28, g4 = m - st, m4 - st
                dd = g28 - g4
                per_seed = ", ".join(f"s{s} {float((rows[s] - r4[s]).mean()):+.4f}" for s in SEEDS if s in rows and s in r4)
                out.append(f"  - 4k final, same batch (n seeds {len(r4)}): gain {fmt(g4)}; seed gains {seedline(r4, st)[0]}")
                out.append(f"  - 28k minus 4k (same batch, paired): {fmt(dd)}; per-seed differences {per_seed}")
                lo = ci(dd)[1]
                cells[(R, a, ds)] = {"lo": lo, "seeds_ok": n_ok == 3 and len(r4) == 3, "dd": dd, "q": cur["q"]}
                if near_q is not None:
                    keep = np.array([q not in near_q.get(ds, set()) for q in cur["q"]])
                    out.append(f"  - sensitivity: without the {int((~keep).sum())} questions whose image is within {args.near} bits of a "
                               f"training image: {fmt(dd[keep])}")
                    cells[(R, a, ds)]["lo_sens"] = ci(dd[keep])[1]
            else:
                out.append("  - 4k final, same batch: MISSING (no '4k/" + a + ":*' rows in this job)")
            if a == "conv":   # informational: run 2's own predictions (other batch)
                o = load(os.path.join(args.run2, "runA", f"rung{R}", f"preds_{ds}.jsonl"))
                if o is not None:
                    ok, keep, So, note = pair(cur, o)
                    if ok:
                        mo, _, _ = fam(So, "", "conv", R, check_div=False)
                        out.append(f"  - (information only) run-2 predictions of the same 4k checkpoints, other batch: gain {fmt(mo - So['stock'])}; "
                                   f"{note}")
                    else:
                        out.append(f"  - (information only) run-2 predictions: not pairable ({note})")
            nx = load(os.path.join(args.run2, "stock_next", f"b{NEXT[R]}", f"preds_{ds}.jsonl"))
            if nx is not None:
                ok, keep, Sn, note = pair(cur, nx)
                if ok:
                    r, rlo, rhi = ratio_ci((m - st)[keep], Sn["stock"] - st[keep])
                    gap[(R, a, ds)] = (r, ci(m - st)[1], n_ok == 3)
                    out.append(f"  - gap closed (stock-{NEXT[R]} {Sn['stock'].mean():.4f}): {100 * r:.1f}% [{100 * rlo:.1f}%, {100 * rhi:.1f}%]")
                else:
                    out.append(f"  - gap closed: not evaluable, next-budget stock row not pairable ({note})")
        if "conv" in m28 and "attn" in m28:
            (cc, mc), (ca, ma) = m28["conv"], m28["attn"]
            sprc = seedline(fam(cc["S"], "28k/", "conv", R)[1], cc["S"]["stock"])[1]
            spra = seedline(fam(ca["S"], "28k/", "attn", R)[1], ca["S"]["stock"])[1]
            if cc is ca:
                d = mc - ma; how = "same batch"
            else:
                ok, keep, Sa, note = pair(cc, ca)
                d = None if not ok else (mc - cc["S"]["stock"]) - (np.mean([Sa[f"28k/attn:{s}"] for s in SEEDS if f"28k/attn:{s}" in Sa], 0) - Sa["stock"])
                how = f"two jobs, difference of gains ({note})"
            if d is None:
                out.append(f"- CNN minus Transformer at 28k: not pairable ({how})")
            else:
                m, lo, hi = ci(d)
                spr = max(sprc, spra)
                out.append(f"- CNN minus Transformer at 28k ({how}): {fmt(d)}; larger seed spread {spr:.4f} -> "
                           + (("difference holds (CI excludes 0" + (", above the seed spread)" if abs(m) > spr else ", but not above the seed spread)"))
                              if lo > 0 or hi < 0 else "no difference claimed (CI includes 0)"))
        out.append("")
    c = [cells.get((R, "conv", ds)) for ds in MAIN]
    if all(c) and all(x["seeds_ok"] for x in c) and len(c[0]["q"]) == 2000 and len(c[1]["q"]) == 2000:
        helps = all(x["lo"] > 0 for x in c)
        verdict.append(f"- Rung {R}: {'DATA HELPS: more data and more optimiser steps help (about 3,400 steps vs 499)' if helps else 'more data does not help at this rung'} "
                       f"(CNN 28k best-val minus same-batch 4k final, CI lower bounds: InfographicVQA {c[0]['lo']:+.4f}, DocVQA {c[1]['lo']:+.4f})")
        if near_q is None:
            verdict.append("  - sensitivity: NOT RUN (eval_qid_dhash.json missing)")
        elif all("lo_sens" in x for x in c):
            hs = all(x["lo_sens"] > 0 for x in c)
            verdict.append(f"  - sensitivity (near-duplicate questions removed): {'same verdict' if hs == helps else 'VERDICT WOULD CHANGE'} "
                           f"(lower bounds {c[0]['lo_sens']:+.4f} / {c[1]['lo_sens']:+.4f})")
        if helps:
            verdict.append(f"  - follow-up to PROPOSE (not part of this run): a 4k multi-pass control with equal optimiser steps at rung {R}")
        t = [cells.get((R, "attn", ds)) for ds in MAIN]
        if all(t):
            verdict.append(f"  - Transformer, reported without a verdict: 28k - 4k CI lower bounds {t[0]['lo']:+.4f} / {t[1]['lo']:+.4f}")
    elif any(os.path.isdir(os.path.join(args.root, "eval", d)) for d in (f"rung{R}", f"rung{R}_conv")):
        all_div = all((R, f"conv:{sd}") in diverged for sd in SEEDS)
        why = ("every CNN seed diverged" if all_div else "same-batch 4k CNN rows missing" if not all(c) else "fewer than 3 usable seeds" if not all(x["seeds_ok"] for x in c)
               else "question set is not the full 2,000 per set")
        verdict.append(f"- Rung {R}: DATA HELPS rule NOT EVALUABLE ({why})")

levels = []
for R, _ in RUNGS:
    for a in ARCHS:
        if all((R, a, ds) in gap for ds in MAIN):
            share = min(gap[(R, a, ds)][0] for ds in MAIN)
            sig = all(gap[(R, a, ds)][1] > 0 for ds in MAIN)
            full = all(gap[(R, a, ds)][2] for ds in MAIN)
            lev = ("STRONG" if share >= 0.5 and sig else "MODERATE" if share >= 1 / 3 and sig else "small") if full else "not evaluable (< 3 seeds)"
            levels.append(lev)
            verdict.append(f"- Gap closed, rung {R}, {NAME[a]} 28k best-val: InfographicVQA {100 * gap[(R, a, 'InfographicVQA')][0]:.1f}%, "
                           f"DocVQA {100 * gap[(R, a, 'DocVQA')][0]:.1f}%, gain CIs exclude 0: {sig} -> {lev}")
if levels:
    verdict.append(f"- Gap-closed rule (run 2's, unchanged): {'STRONG' if 'STRONG' in levels else 'MODERATE' if 'MODERATE' in levels else 'neither STRONG nor MODERATE'}")


# ---- transfer sets
def transfer_block(sets, title):
    blk, any_ = [f"## {title}", ""], False
    for R, _ in RUNGS:
        for ds in sets:
            cur = load(os.path.join(args.root, "transfer", f"rung{R}", f"preds_{ds}.jsonl"))
            if cur is None: continue
            any_ = True
            S, st = cur["S"], cur["S"]["stock"]
            blk += [f"### rung {R}, {ds}: n = {len(cur['q'])}, stock-{R} {st.mean():.4f}", ""]
            refs = {"conv": (os.path.join(args.run2, "runA", f"rung{R}", f"preds_{ds}.jsonl"), "run 2 Run A"),
                    "attn": (os.path.join(args.run2, "transfer_old", f"rung{R}", f"preds_{ds}.jsonl"), "run-1 checkpoints, run 2 step 3a")}
            for a in ARCHS:
                m28, rows, excl = fam(S, "28k/", a, R)
                if m28 is None:
                    if excl: blk.append(f"- {NAME[a]} 28k: NOT EVALUABLE (all seeds diverged: {excl})")
                    continue
                sl, spr = seedline(rows, st)
                blk.append(f"- {NAME[a]} 28k (seeds {len(rows)}{f', excluded diverged {excl}' if excl else ''}): gain {fmt(m28 - st)}; "
                           f"seed gains {sl} (spread {spr:.4f})")
                o = load(refs[a][0])
                if o is None: blk.append("  - 4k: no local per-item predictions"); continue
                ok, keep, So, note = pair(cur, o)
                m4, r4, _ = fam(So, "", a, R, check_div=False)
                if m4 is None: blk.append("  - 4k: rows missing in the run-2 file"); continue
                if not ok:
                    blk.append(f"  - 4k ({refs[a][1]}): not pairable ({note})"); continue
                g4 = m4 - So["stock"]
                blk.append(f"  - 4k ({refs[a][1]}, other batch): gain {fmt(g4)}; 28k minus 4k {fmt((m28 - st)[keep] - g4)}; {note}")
            mc, ma = fam(S, "28k/", "conv", R)[0], fam(S, "28k/", "attn", R)[0]
            if mc is not None and ma is not None:
                blk.append(f"- CNN minus Transformer at 28k: {fmt(mc - ma)}")
            blk.append("")
    return blk if any_ else []


out += transfer_block(UNSEEN, "Never trained on (OCRBench, AI2D, MMStar, POPE): reported without a verdict, evidence on the adaptation question only")
out += transfer_block(FAMILY_TRAINED, "Trained-on family (train split in the mix): ChartQA test, TextVQA val")
out += ["Note: the 28k checkpoints are leak-checked only against the eight evaluation sets of this run; do not evaluate them on other "
        "benchmarks without a new check (rule amendment D2 v).", ""]
text = "\n".join(["# Verdicts (rules fixed before results)", ""] + (verdict or ["- nothing evaluable yet"]) + [""] + out) + "\n"
open(args.out or os.path.join(args.root, "summary.md"), "w").write(text)
print(text)
