"""Summary of refiner run 3 (rule: notes/decisions.md, "2026-11-21 ... Refiner run 3 rule (coordinator)"). CPU only.

Inputs (layout written by scripts/run_refiner3.sh and copied off the pod by scripts/watch_refiner3.sh):
  ROOT/split/split_report.json                          scripts/88
  ROOT/train/rung{R}_t{4R}/{summary.json, train_log.jsonl, val_log.jsonl, best/best.json}
  ROOT/eval/rung{R}/preds_{InfographicVQA,DocVQA}.jsonl  scripts/40, rows "stock", "28k/<arch>:<seed>" (best-val),
                                                         "4k/attn:<seed>" (run-1 checkpoints) and, if re-evaluated,
                                                         "4k/conv:<seed>" (run-2 Run A checkpoints)
  ROOT/transfer/rung{R}/preds_<set>.jsonl                scripts/40, same rows as the main evaluation minus the 4k rows
  RUN2 (outputs/results/refiner_run2): runA/rung{R}/preds_<set>.jsonl (4k conv, rows "conv:<seed>", their own stock
        row), transfer_old/rung{R}/preds_<set>.jsonl (4k Transformer = run-1 checkpoints on the transfer sets),
        stock_next/b{280,560}/preds_<set>.jsonl (next-budget stock rows of the gap-closed rule).

Statistics as scripts/41 (run 2): paired bootstrap over questions, 2,000 resamples, numpy default_rng(0) per n;
run 2 did not cluster by image, so neither does this. "Gain" = seed-averaged score minus the stock row of the SAME
batch (each 4k reference against its own batch's stock row). 28k − 4k = per-question difference of the two gains.
Questions are paired by question id; the question sets must be identical (checked, reported).

Usage: python scripts/91_refiner3_summary.py --root outputs/results/refiner_run3 [--run2 outputs/results/refiner_run2]
"""
import argparse, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--run2", default="outputs/results/refiner_run2")
ap.add_argument("--out", default=None)
args = ap.parse_args()
REPS, SEEDS, ARCHS = 2000, (0, 1, 2), ("conv", "attn")
NAME = {"conv": "CNN", "attn": "Transformer"}
NEXT = {140: 280, 280: 560}
RUNGS = ((140, 560), (280, 1120))
MAIN = ("InfographicVQA", "DocVQA")
UNSEEN = ("OCRBench", "AI2D", "MMStar", "POPE")
FAMILY_TRAINED = ("ChartQA", "TextVQA")   # their train splits are in the mix (chartqa / textvqa sources, 15% each)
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
    """-> (qid list, {row name: score array}) or None."""
    if not os.path.exists(path): return None
    recs = jl(path)
    names = list(recs[0]["rows"])
    return [r["qid"] for r in recs], {n: np.array([r["rows"][n]["score"] for r in recs], float) for n in names}


def align(ref_q, other, note):
    """Re-order another file's rows to ref_q; report differences of the question sets."""
    q, S = other
    pos = {x: i for i, x in enumerate(q)}
    missing = [x for x in ref_q if x not in pos]
    if missing or len(q) != len(ref_q):
        note.append(f"  - WARNING: question sets differ ({len(ref_q)} here, {len(q)} there, {len(missing)} missing there); "
                    "the comparison uses the common questions only")
    keep = [i for i, x in enumerate(ref_q) if x in pos]
    return keep, {n: v[[pos[ref_q[i]] for i in keep]] for n, v in S.items()}


def fam(S, prefix, arch):
    """seed-averaged score array and per-seed arrays of rows '<prefix><arch>:<seed>'."""
    rows = [S[f"{prefix}{arch}:{s}"] for s in SEEDS if f"{prefix}{arch}:{s}" in S]
    return (np.mean(rows, 0), rows) if rows else (None, [])


def spread(rows, base):
    g = [float((r - base).mean()) for r in rows]
    return max(g) - min(g), g


out, verdict = ["# Refiner run 3 summary (28k mix, best-val checkpoints)", ""], []
sp = os.path.join(args.root, "split", "split_report.json")
if os.path.exists(sp):
    s = json.load(open(sp))
    out += [f"Split: manifest sha256 `{s['manifest_sha256']}`, {s['train_rows']} training rows (sha `{s['train_sha256'][:16]}`), "
            f"{s['val_rows']} held-out rows (sha `{s['val_sha256'][:16]}`), {s['removed_rows']} rows removed from training "
            f"(image shared with a held-out row); per source: " + "; ".join(
                f"{k} train {v['train']} / held-out {v['held_out']} ({v['held_out_images']} images) / removed {v['removed_from_train']}"
                for k, v in s["per_source"].items()), ""]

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
                   f"resumed {len(sm['resumed_from'])} time(s); params " + ", ".join(f"{a['spec']} {a['n_params']:,}" for a in sm["arms"])
                   + f"; checks {json.dumps(sm['checks'])}")
    out += ["", f"| Arm (rung {R}) | val KL step 0 | best step | best val KL | final val KL |", "|---|---|---|---|---|"]
    specs = list(vl[0]["val_kl"])
    for spec in specs:
        v, st = min((r["val_kl"][spec], r["step"]) for r in vl)
        out.append(f"| {spec} | {vl[0]['val_kl'][spec]:.4f} | {st} | {v:.4f} | {vl[-1]['val_kl'][spec]:.4f} |")
    out.append("")
    cnn = [np.mean([r["val_kl"][f"conv:{s}"] for s in SEEDS]) for r in vl]
    if len(cnn) >= 4:
        last2, prev2 = np.mean(cnn[-2:]), np.mean(cnn[-4:-2])
        falling = (prev2 - last2) / prev2 > 0.01
        second_pass[R] = falling
        out.append(f"- CNN seed-mean val KL, last two points {last2:.4f} vs the two before {prev2:.4f} "
                   f"({100 * (prev2 - last2) / prev2:+.2f}% relative): {'STILL FALLING (> 1%)' if falling else 'not falling by > 1%'}")
    else:
        out.append(f"- only {len(cnn)} validation points: the second-pass test needs 4")
    out.append("")
if second_pass:
    verdict.append(f"- Second pass: {'PROPOSE to the user' if any(second_pass.values()) else 'not proposed'} "
                   f"(CNN val KL still falling at rung(s) {[r for r, f in second_pass.items() if f] or 'none'})")

# ---- main evaluation
out += ["## Main evaluation (InfographicVQA val first 2,000; DocVQA val every 2nd, first 2,000)", ""]
data_helps, gap = {}, {}
for R, _ in RUNGS:
    cells = {}
    for ds in MAIN:
        cur = load(os.path.join(args.root, "eval", f"rung{R}", f"preds_{ds}.jsonl"))
        if cur is None: continue
        q, S = cur
        st = S["stock"]
        note = []
        out += [f"### rung {R}, {ds}: n = {len(q)}, stock-{R} {st.mean():.4f}", ""]
        f28 = {a: fam(S, "28k/", a) for a in ARCHS}
        ref4 = {}
        for a in ARCHS:
            if f"4k/{a}:0" in S:
                m, rows = fam(S, "4k/", a); ref4[a] = (list(range(len(q))), m, st, rows, "re-evaluated in this job")
            elif a == "conv":
                o = load(os.path.join(args.run2, "runA", f"rung{R}", f"preds_{ds}.jsonl"))
                if o is not None:
                    keep, So = align(q, o, note)
                    m, rows = fam(So, "", a); ref4[a] = (keep, m, So["stock"], rows, "run 2 Run A predictions (scripts/40, same questions)")
        out += note
        for a in ARCHS:
            m28, rows28 = f28[a]
            if m28 is None: continue
            sp28, g28s = spread(rows28, st)
            out.append(f"- {NAME[a]} 28k: score {m28.mean():.4f}; gain over stock {fmt(m28 - st)}; seed gains "
                       + ", ".join(f"{g:+.4f}" for g in g28s) + f" (spread {sp28:.4f})")
            if a in ref4:
                keep, m4, st4, rows4, src = ref4[a]
                sp4, g4s = spread(rows4, st4)
                g28, g4 = (m28 - st)[keep], m4 - st4
                d = g28 - g4
                lo = ci(d)[1]
                out.append(f"  - 4k ({src}): gain {fmt(g4)}; seed gains " + ", ".join(f"{g:+.4f}" for g in g4s) + f" (spread {sp4:.4f})")
                out.append(f"  - 28k minus 4k (gain difference, paired, n = {len(keep)}): {fmt(d)}")
                cells[(a, ds)] = lo
            else:
                out.append(f"  - 4k reference: MISSING (no '4k/{a}:*' rows in this job" + (" and no run-2 file" if a == "conv" else "") + ")")
            nx = load(os.path.join(args.run2, "stock_next", f"b{NEXT[R]}", f"preds_{ds}.jsonl"))
            if nx is not None:
                keep, Sn = align(q, nx, out)
                num, den = (m28 - st)[keep], Sn["stock"] - st[keep]
                r, rlo, rhi = ratio_ci(num, den)
                gain_lo = ci(m28 - st)[1]
                gap[(R, a, ds)] = (r, gain_lo)
                out.append(f"  - gap closed (stock-{NEXT[R]} {Sn['stock'].mean():.4f}): {100 * r:.1f}% [{100 * rlo:.1f}%, {100 * rhi:.1f}%]")
        if f28["conv"][0] is not None and f28["attn"][0] is not None:
            d = f28["conv"][0] - f28["attn"][0]
            m, lo, hi = ci(d)
            spr = max(spread(f28["conv"][1], st)[0], spread(f28["attn"][1], st)[0])
            out.append(f"- CNN minus Transformer at 28k (seed-averaged, paired): {fmt(d)}; larger seed spread {spr:.4f} -> "
                       + ("difference holds (CI excludes 0" + (", above the seed spread)" if abs(m) > spr else ", but not above the seed spread)")
                          if lo > 0 or hi < 0 else "no difference claimed (CI includes 0)"))
        out.append("")
    if ("conv", "InfographicVQA") in cells and ("conv", "DocVQA") in cells:
        data_helps[R] = cells[("conv", "InfographicVQA")] > 0 and cells[("conv", "DocVQA")] > 0
        verdict.append(f"- Rung {R}: {'DATA HELPS' if data_helps[R] else 'more data does not help at this rung'} "
                       f"(CNN 28k − 4k CI lower bounds: InfographicVQA {cells[('conv', 'InfographicVQA')]:+.4f}, DocVQA {cells[('conv', 'DocVQA')]:+.4f})")
        if ("attn", "InfographicVQA") in cells and ("attn", "DocVQA") in cells:
            verdict.append(f"  - Transformer, reported without a verdict: 28k − 4k CI lower bounds {cells[('attn', 'InfographicVQA')]:+.4f} / "
                           f"{cells[('attn', 'DocVQA')]:+.4f}")
    elif os.path.exists(os.path.join(args.root, "eval", f"rung{R}")):
        verdict.append(f"- Rung {R}: DATA HELPS rule not evaluable (CNN 4k reference or a set missing)")

levels = []
for R, _ in RUNGS:
    for a in ARCHS:
        if all((R, a, ds) in gap for ds in MAIN):
            share = min(gap[(R, a, ds)][0] for ds in MAIN)
            sig = all(gap[(R, a, ds)][1] > 0 for ds in MAIN)
            lev = "STRONG" if share >= 0.5 and sig else "MODERATE" if share >= 1 / 3 and sig else "small"
            levels.append(lev)
            verdict.append(f"- Gap closed, rung {R}, {NAME[a]} 28k: InfographicVQA {100 * gap[(R, a, 'InfographicVQA')][0]:.1f}%, "
                           f"DocVQA {100 * gap[(R, a, 'DocVQA')][0]:.1f}%, gain CIs exclude 0: {sig} -> {lev}")
if levels:
    verdict.append(f"- Gap-closed rule (run 2's, unchanged): {'STRONG' if 'STRONG' in levels else 'MODERATE' if 'MODERATE' in levels else 'neither STRONG nor MODERATE'}")


# ---- transfer sets
def transfer_block(sets, title):
    blk = [f"## {title}", ""]
    any_ = False
    for R, _ in RUNGS:
        for ds in sets:
            cur = load(os.path.join(args.root, "transfer", f"rung{R}", f"preds_{ds}.jsonl"))
            if cur is None: continue
            any_ = True
            q, S = cur
            st = S["stock"]
            blk += [f"### rung {R}, {ds}: n = {len(q)}, stock-{R} {st.mean():.4f}", ""]
            refs = {"conv": os.path.join(args.run2, "runA", f"rung{R}", f"preds_{ds}.jsonl"),
                    "attn": os.path.join(args.run2, "transfer_old", f"rung{R}", f"preds_{ds}.jsonl")}
            for a in ARCHS:
                m28, rows28 = fam(S, "28k/", a)
                if m28 is None: continue
                sp28, _ = spread(rows28, st)
                blk.append(f"- {NAME[a]} 28k: gain over stock {fmt(m28 - st)} (seed spread {sp28:.4f})")
                o = load(refs[a])
                if o is None: blk.append("  - 4k: no local per-item predictions"); continue
                note = []
                keep, So = align(q, o, note)
                m4, rows4 = fam(So, "", a)
                if m4 is None: blk.append("  - 4k: rows missing in the run-2 file"); continue
                blk += note
                g4 = m4 - So["stock"]
                blk.append(f"  - 4k ({'run 2 Run A' if a == 'conv' else 'run-1 checkpoints, run 2 step 3a'}): gain {fmt(g4)}; "
                           f"28k minus 4k {fmt((m28 - st)[keep] - g4)}")
            if "28k/conv:0" in S and "28k/attn:0" in S:
                blk.append(f"- CNN minus Transformer at 28k: {fmt(fam(S, '28k/', 'conv')[0] - fam(S, '28k/', 'attn')[0])}")
            blk.append("")
    return blk if any_ else []


out += transfer_block(UNSEEN, "Never trained on (OCRBench, AI2D, MMStar, POPE): reported without a verdict, evidence on the adaptation question only")
out += transfer_block(FAMILY_TRAINED, "Trained-on family (train split in the mix): ChartQA test, TextVQA val")
text = "\n".join(["# Verdicts (rules fixed before results)", ""] + (verdict or ["- nothing evaluable yet"]) + [""] + out) + "\n"
open(args.out or os.path.join(args.root, "summary.md"), "w").write(text)
print(text)
