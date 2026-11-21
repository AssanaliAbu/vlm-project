"""Summary of refiner run 4 at one rung (rule: notes/decisions.md, "Refiner run 4 rule (coordinator): train to convergence",
2026-11-21, written before any run-4 result). CPU only (numpy).

Inputs (layout written by scripts/run_refiner4.sh, copied off the pod by scripts/watch_refiner4.sh):
  ROOT/split/eval_qid_dhash.json                                   scripts/93 evalmap (sensitivity line)
  ROOT/train/{28k,4k}/rung{R}_t{4R}/{summary.json, train_log.jsonl, val_log.jsonl, plan.json, best/best.json}   continuation
  ROOT/train/{28k,4k}/rung{R}_t{4R}/phase1/{summary.json, train_log.jsonl, val_log.jsonl, best.json}            phase one
  ROOT/eval/rung{R}/preds_{InfographicVQA,DocVQA}.jsonl   scripts/40, ONE batch: rows "stock", "28kc/<arch>:<seed>" (28k converged,
        best-val over both phases), "4kc/<arch>:<seed>" (4k converged), "28k1p/<arch>:<seed>" (run 3 one pass, cosine, best-val)
  ROOT/transfer/rung{R}/preds_<set>.jsonl                  rows "stock", "28kc/*", "4kc/*"
  ROOT/missing_rows.txt                                    families the pipeline could not evaluate
  RUN2/stock_next/b{280,560}                               next-budget stock rows (gap-closed rule)

Statistics, seed handling, pairing guards and the sensitivity line are scripts/91's (run 3), copied unchanged: paired bootstrap
over questions, 2,000 resamples, numpy default_rng(0) per n, no clustering; gain = seed-averaged score minus the stock row of the
same batch; a family enters a verdict only with all 3 seeds present and none diverged (diverged arms listed, left out of every
mean); pairing with run-2 files requires identical question sets and stored content.
PART=28k launch (amendment of 2026-11-21 16:30 UTC): rows stock, 28kc, 28k1p and 4k1p (old 4k one-pass finals); CONTINUATION
HELPS (CNN, 28kc - 28k1p, same batch, CI above 0 on BOTH sets); 28kc - 4k1p reported without a verdict; DATA HELPS "NOT
EVALUABLE: no 4k control in this launch"; an arm whose reported checkpoint is its phase-one checkpoint is named.
Verdicts (rule): CONVERGED per arm; DATA HELPS (CNN, 28k converged - 4k converged, same batch, CI above 0 on BOTH sets; says when
it uses a not-converged arm); Transformer reported without a verdict; CNN vs Transformer at 28k converged (F19 reading); run 2's
gap-closed rule; run 3's one-pass rows reported as "one pass, cosine" (their own rule is run 3's); unseen sets without a verdict.

Usage: python scripts/96_refiner4_summary.py --root outputs/results/refiner_run4/rung140 --rung 140 [--run2 outputs/results/refiner_run2]
"""
import argparse, json, math, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--rung", type=int, required=True, choices=[140, 280])
ap.add_argument("--run2", default="outputs/results/refiner_run2")
ap.add_argument("--near", type=int, default=4)
ap.add_argument("--out", default=None)
ap.add_argument("--allow_test_plateau", action="store_true", help="accept self-test plateau settings (tests only)")
args = ap.parse_args()
REPS, SEEDS, ARCHS = 2000, (0, 1, 2), ("conv", "attn")
NAME = {"conv": "CNN", "attn": "Transformer"}
NEXT = {140: 280, 280: 560}
R, T = args.rung, 4 * args.rung
RT = f"rung{R}_t{T}"
MAIN = ("InfographicVQA", "DocVQA")
UNSEEN = ("OCRBench", "AI2D", "MMStar", "POPE")
FAMILY_TRAINED = ("ChartQA", "TextVQA")
CONTENT = ("answers", "answer", "src_id")
FAM = {"28kc": "28k converged", "4kc": "4k converged", "28k1p": "28k one pass, cosine (run 3)",
       "4k1p": "4k one pass (run-2 Run A CNN / run-1 Transformer finals)"}
REAL_PLATEAU = {"rel": 0.005, "patience": 4, "halvings": 3, "rel_arm_selftest": {}}
_idx = {}


# ---- helpers copied verbatim from scripts/91_refiner3_summary.py (idx, ci, fmt, ratio_ci, jl, load, pair, seedline)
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
    if not os.path.exists(path): return None
    recs = jl(path)
    if not recs: return None
    names = list(recs[0]["rows"])
    return {"q": [r["qid"] for r in recs], "S": {n: np.array([r["rows"][n]["score"] for r in recs], float) for n in names},
            "P": {n: [r["rows"][n]["pred"] for r in recs] for n in names},
            "C": {r["qid"]: json.dumps({k: r.get(k) for k in CONTENT}, sort_keys=True, default=str) for r in recs}}


def pair(cur, other):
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


def seedline(rows, base):
    g = {s: float((r - base).mean()) for s, r in rows.items()}
    return ", ".join(f"s{s} {v:+.4f}" for s, v in g.items()), (max(g.values()) - min(g.values()) if g else float("nan"))


# ---- training status (best.json of each family; run 3's own best.json for the one-pass rows' diverged flags)
best, status, diverged = {}, {}, {}
for fam_, sub in (("28kc", "28k"), ("4kc", "4k")):
    p = os.path.join(args.root, "train", sub, RT, "best", "best.json")
    if os.path.exists(p):
        best[fam_] = json.load(open(p))
        for spec, v in best[fam_]["arms"].items():
            status[(fam_, spec)] = v["status"]
            if v.get("diverged"): diverged[(fam_, spec)] = v.get("diverged_step")
    p1 = os.path.join(args.root, "train", sub, RT, "phase1", "best.json")
    if fam_ == "28kc" and os.path.exists(p1):
        for spec, v in json.load(open(p1))["arms"].items():
            if v.get("diverged"): diverged[("28k1p", spec)] = v.get("diverged_step")


def fam(S, prefix, arch, check_div=True):
    """-> (seed-mean array or None, {seed: array}, excluded seeds). prefix 28kc / 4kc / 28k1p."""
    rows, excl = {}, []
    for s in SEEDS:
        n = f"{prefix}/{arch}:{s}"
        if n not in S: continue
        if check_div and (prefix, f"{arch}:{s}") in diverged: excl.append(s); continue
        rows[s] = S[n]
    return (np.mean(list(rows.values()), 0) if rows else None), rows, excl


def not_conv(prefix, arch):
    return [f"{arch}:{s} ({status.get((prefix, f'{arch}:{s}'), 'status unknown')})" for s in SEEDS if status.get((prefix, f"{arch}:{s}"), "status unknown (no best.json here)") != "CONVERGED"]


out, verdict = [f"# Refiner run 4 summary, rung {R} (two-phase procedure: one cosine pass, then continued with halving on plateau)", ""], []
mr = os.path.join(args.root, "missing_rows.txt")
if os.path.exists(mr) and open(mr).read().strip():
    verdict.append("- Evaluation rows MISSING (not on the pod): " + "; ".join(l.strip() for l in open(mr) if l.strip()))

# ---- convergence
out += ["## Convergence (per arm)", ""]
conv_line = []
for fam_, sub in (("28kc", "28k"), ("4kc", "4k")):
    d = os.path.join(args.root, "train", sub, RT)
    if fam_ not in best:
        out += [f"- {FAM[fam_]}: not trained / not copied here", ""]; continue
    sm = json.load(open(os.path.join(d, "summary.json")))
    if not args.allow_test_plateau:
        assert sm.get("plateau") == REAL_PLATEAU, f"{d}: plateau settings {sm.get('plateau')} are not the rule's {REAL_PLATEAU}"
    p1 = json.load(open(os.path.join(d, "phase1", "summary.json"))) if os.path.exists(os.path.join(d, "phase1", "summary.json")) else {}
    out.append(f"- {FAM[fam_]}: phase one {p1.get('steps', '?')} cosine steps ({p1.get('train_rows_listed', '?')} rows listed, warm-up "
               f"{p1.get('warmup', '?')}, git {p1.get('git', '?')}); continuation from step {sm['init_step']} (init sha256 "
               f"`{sm['init_from']['sha256'][:16]}`, hash OK {sm['init_from'].get('state_hash_ok')}), lr ramp {sm['lr_from']:.3g} -> "
               f"{sm['cont_lr']:.3g} over {sm['cont_ramp']} steps, cap {sm['cap']} steps ({sm['cap_kind']}), ended at step {sm['final_step']} "
               f"({sm['end_reason']}); {sm['steps_per_pass']} steps per pass; {sm['samples_per_s']} samples/s (last session); git {sm['git']}; "
               f"resumed {len(sm['resumed_from'])} time(s), all hashes OK {all(e.get('state_hash_ok') for e in sm['resumed_from'])}")
    out += ["", f"| {FAM[fam_]} arm | status | stop step | halvings (steps) | passes seen | best val KL (step, phase) | last four val KL |",
            "|---|---|---|---|---|---|---|"]
    for spec, v in best[fam_]["arms"].items():
        out.append(f"| {spec} | {v['status']} | {v['stop_step']} | {v['halvings']} ({', '.join(map(str, v['halve_steps']))}) | {v['passes_seen']:.2f} | "
                   f"{v['val_kl']:.4f} ({v['step']}, {v['phase']}) | {', '.join(f'{x:.4f}' for x in v['last_four_val_kl'])} |")
        conv_line.append(f"{fam_}/{spec} {v['status']}")
    for spec, v in best[fam_]["arms"].items():
        if v["phase"] == 1:
            line = (f"{FAM[fam_]} {spec}: the reported checkpoint is its PHASE-ONE checkpoint (step {v['step']}"
                    + (", run 3's own best-val file" if fam_ == "28kc" else "") + "): the continuation never went below it"
                    + ("; 28kc - 28k1p is exactly 0 for this seed (the same file in the same batch)" if fam_ == "28kc" else ""))
            out.append(f"- {line}"); verdict.append(f"- {line}")
    out.append("")
if conv_line:
    nc = [c for c in conv_line if "CONVERGED" not in c or "NOT" in c]
    verdict.append(f"- CONVERGED: {sum(1 for c in conv_line if c.endswith(' CONVERGED'))} of {len(conv_line)} arms; "
                   + ("not converged / diverged: " + ", ".join(nc) if nc else "every arm converged"))

# ---- main evaluation (one batch)
emap = os.path.join(args.root, "split", "eval_qid_dhash.json")
near_q = None
if os.path.exists(emap):
    em = json.load(open(emap))["sets"]
    near_q = {ds: {q for q, v in em[ds].items() if v["d_train"] <= args.near} for ds in em}
out += ["## Main evaluation (InfographicVQA val first 2,000; DocVQA val every 2nd, first 2,000; one batch)", ""]
cells, gap, c_vs_t, cont_cells, x4 = {}, {}, {}, {}, {}
for ds in MAIN:
    cur = load(os.path.join(args.root, "eval", f"rung{R}", f"preds_{ds}.jsonl"))
    if cur is None:
        out.append(f"- {ds}: no evaluation file"); continue
    S, st = cur["S"], cur["S"]["stock"]
    full = len(cur["q"]) == 2000
    out += [f"### {ds}: n = {len(cur['q'])}{'' if full else ' (PARTIAL)'}, stock-{R} {st.mean():.4f}", ""]
    nx = load(os.path.join(args.run2, "stock_next", f"b{NEXT[R]}", f"preds_{ds}.jsonl"))
    nxp = pair(cur, nx) if nx is not None else None
    fm = {}
    for a in ARCHS:
        for pre in ("28kc", "4kc", "28k1p", "4k1p"):
            m, rows, excl = fam(S, pre, a)
            if m is None and pre in ("4kc", "4k1p") and not any(k.startswith(pre + "/") for k in S):
                continue   # family not in this batch (listed in missing_rows.txt / by the DATA HELPS line)
            if m is None:
                out.append(f"- {NAME[a]} {FAM[pre]}: " + (f"NOT EVALUABLE (diverged {excl})" if excl else "rows missing")); continue
            fm[(pre, a)] = (m, rows)
            sl, spr = seedline(rows, st)
            nc = not_conv(pre, a) if pre in ("28kc", "4kc") else []
            out.append(f"- {NAME[a]} {FAM[pre]} (seeds {len(rows)}{f', excluded diverged {excl}' if excl else ''}"
                       f"{f', NOT CONVERGED: {nc}' if nc else ''}): gain {fmt(m - st)}; seed gains {sl} (spread {spr:.4f})")
            if nxp is not None:
                ok, keep, Sn, note = nxp
                if ok:
                    r_, rlo, rhi = ratio_ci((m - st)[keep], Sn["stock"] - st[keep])
                    gap[(pre, a, ds)] = (r_, ci(m - st)[1], len(rows) == 3)
                    out.append(f"  - gap closed (stock-{NEXT[R]} {Sn['stock'].mean():.4f}): {100 * r_:.1f}% [{100 * rlo:.1f}%, {100 * rhi:.1f}%]")
                else:
                    out.append(f"  - gap closed: not evaluable, next-budget stock row not pairable ({note})")
        if ("28kc", a) in fm and ("4kc", a) in fm:
            (m28, r28), (m4, r4) = fm[("28kc", a)], fm[("4kc", a)]
            dd = m28 - m4   # = gain(28k converged) - gain(4k converged): same batch, the stock row cancels
            per_seed = ", ".join(f"s{s} {float((r28[s] - r4[s]).mean()):+.4f}" for s in SEEDS if s in r28 and s in r4)
            out.append(f"  - {NAME[a]} 28k converged minus 4k converged (same batch, paired): {fmt(dd)}; per-seed differences {per_seed}")
            cells[(a, ds)] = {"lo": ci(dd)[1], "seeds_ok": len(r28) == 3 and len(r4) == 3, "full": full,
                              "nc": not_conv("28kc", a) + [f"4k {x}" for x in not_conv("4kc", a)]}
            if near_q is not None:
                keep = np.array([q not in near_q.get(ds, set()) for q in cur["q"]])
                out.append(f"  - sensitivity: without the {int((~keep).sum())} questions whose image is within {args.near} bits of a training "
                           f"image: {fmt(dd[keep])}")
                cells[(a, ds)]["lo_sens"] = ci(dd[keep])[1]
        if ("28kc", a) in fm and ("28k1p", a) in fm:   # CONTINUATION HELPS quantity
            (mc_, rc_), (m1_, r1_) = fm[("28kc", a)], fm[("28k1p", a)]
            d1 = mc_ - m1_
            per_seed = ", ".join(f"s{s} {float((rc_[s] - r1_[s]).mean()):+.4f}" for s in SEEDS if s in rc_ and s in r1_)
            out.append(f"  - {NAME[a]} 28k converged minus 28k one pass (same batch, paired): {fmt(d1)}; per-seed differences {per_seed}")
            cont_cells[(a, ds)] = {"lo": ci(d1)[1], "seeds_ok": len(rc_) == 3 and len(r1_) == 3, "full": full, "nc": not_conv("28kc", a)}
            if near_q is not None:
                keep = np.array([q not in near_q.get(ds, set()) for q in cur["q"]])
                out.append(f"  - sensitivity: without the {int((~keep).sum())} near-duplicate questions: {fmt(d1[keep])}")
                cont_cells[(a, ds)]["lo_sens"] = ci(d1[keep])[1]
        if ("28kc", a) in fm and ("4k1p", a) in fm:
            out.append(f"  - {NAME[a]} 28k converged minus 4k one pass (more data and training to convergence versus the original 4k recipe; "
                       f"reported without a verdict; same batch, paired): {fmt(fm[('28kc', a)][0] - fm[('4k1p', a)][0])}")
            x4[(a, ds)] = ci(fm[("28kc", a)][0] - fm[("4k1p", a)][0])
    if ("28kc", "conv") in fm and ("28kc", "attn") in fm:
        (mc, rc), (ma, ra) = fm[("28kc", "conv")], fm[("28kc", "attn")]
        d = mc - ma
        m_, lo, hi = ci(d)
        spr = max(seedline(rc, st)[1], seedline(ra, st)[1])
        holds = (lo > 0 or hi < 0)
        c_vs_t[ds] = (m_, lo, hi, spr, holds and abs(m_) > spr)
        out.append(f"- CNN minus Transformer at 28k converged (same batch): {fmt(d)}; larger seed spread {spr:.4f} -> "
                   + (("difference holds (CI excludes 0" + (", above the seed spread)" if abs(m_) > spr else ", but not above the seed spread)"))
                      if holds else "no difference claimed (CI includes 0)"))
    out.append("")

k = [cont_cells.get(("conv", ds)) for ds in MAIN]
if all(k) and all(x["seeds_ok"] and x["full"] for x in k):
    ch = all(x["lo"] > 0 for x in k)
    nc = sorted(set(k[0]["nc"]) | set(k[1]["nc"]))
    verdict.append(f"- Rung {R}: {'CONTINUATION HELPS: training to convergence improves accuracy over one pass at this rung' if ch else 'training to convergence does not improve accuracy over one pass at this rung'} "
                   f"(CNN 28k converged minus 28k one pass, same batch, CI lower bounds: InfographicVQA {k[0]['lo']:+.4f}, DocVQA {k[1]['lo']:+.4f})"
                   + (f"; NOTE: uses NOT-CONVERGED arms {nc}" if nc else "; every arm used converged"))
    if near_q is None:
        verdict.append("  - sensitivity: NOT RUN (eval_qid_dhash.json missing)")
    elif all("lo_sens" in x for x in k):
        hs = all(x["lo_sens"] > 0 for x in k)
        verdict.append(f"  - sensitivity (near-duplicate questions removed): {'same verdict' if hs == ch else 'VERDICT WOULD CHANGE'} "
                       f"(lower bounds {k[0]['lo_sens']:+.4f} / {k[1]['lo_sens']:+.4f})")
    t = [cont_cells.get(("attn", ds)) for ds in MAIN]
    if all(t):
        verdict.append(f"  - Transformer, reported without a verdict: 28k converged - 28k one pass CI lower bounds {t[0]['lo']:+.4f} / {t[1]['lo']:+.4f}"
                       + (f" (not converged: {sorted(set(t[0]['nc']) | set(t[1]['nc']))})" if t[0]["nc"] or t[1]["nc"] else ""))
else:
    why = ("CNN 28k-converged or one-pass rows missing in the batch" if not all(k) else
           "fewer than 3 usable seeds" if not all(x["seeds_ok"] for x in k) else "question set is not the full 2,000 per set")
    verdict.append(f"- Rung {R}: CONTINUATION HELPS rule NOT EVALUABLE ({why})")
for (a, ds), (m_, lo, hi) in sorted(x4.items()):
    verdict.append(f"- (no verdict) {NAME[a]} 28k converged minus 4k one pass, {ds} (more data and training to convergence versus the original "
                   f"4k recipe): {m_:+.4f} [{lo:+.4f}, {hi:+.4f}]")
c = [cells.get(("conv", ds)) for ds in MAIN]
has_4kc = "4kc" in best or bool(cells)
if not has_4kc:
    verdict.append(f"- Rung {R}: DATA HELPS (converged, data-only) NOT EVALUABLE: no 4k control in this launch")
elif all(c) and all(x["seeds_ok"] and x["full"] for x in c):
    helps = all(x["lo"] > 0 for x in c)
    nc = sorted(set(c[0]["nc"]) | set(c[1]["nc"]))
    verdict.append(f"- Rung {R}: {'DATA HELPS: more data helps at this rung (28k vs 4k, both trained by the same two-phase procedure)' if helps else 'more data does not help at this rung'} "
                   f"(CNN 28k converged minus 4k converged, same batch, CI lower bounds: InfographicVQA {c[0]['lo']:+.4f}, DocVQA {c[1]['lo']:+.4f})"
                   + (f"; NOTE: uses NOT-CONVERGED arms {nc}" if nc else "; every arm used converged"))
    if near_q is None:
        verdict.append("  - sensitivity: NOT RUN (eval_qid_dhash.json missing)")
    elif all("lo_sens" in x for x in c):
        hs = all(x["lo_sens"] > 0 for x in c)
        verdict.append(f"  - sensitivity (near-duplicate questions removed): {'same verdict' if hs == helps else 'VERDICT WOULD CHANGE'} "
                       f"(lower bounds {c[0]['lo_sens']:+.4f} / {c[1]['lo_sens']:+.4f})")
    t = [cells.get(("attn", ds)) for ds in MAIN]
    if all(t):
        verdict.append(f"  - Transformer, reported without a verdict: 28k converged - 4k converged CI lower bounds {t[0]['lo']:+.4f} / {t[1]['lo']:+.4f}"
                       + (f" (not converged: {sorted(set(t[0]['nc']) | set(t[1]['nc']))})" if t[0]["nc"] or t[1]["nc"] else ""))
else:
    why = ("CNN 28k-converged or 4k-converged rows missing in the batch" if not all(c) else
           "fewer than 3 usable seeds" if not all(x["seeds_ok"] for x in c) else "question set is not the full 2,000 per set")
    verdict.append(f"- Rung {R}: DATA HELPS rule NOT EVALUABLE ({why})")
for ds, (m_, lo, hi, spr, holds) in c_vs_t.items():
    verdict.append(f"- CNN vs Transformer at 28k converged, {ds}: {m_:+.4f} [{lo:+.4f}, {hi:+.4f}], seed spread {spr:.4f} -> "
                   + ("difference holds (CI excludes 0 and exceeds the seed spread)" if holds else "no difference claimed"))
levels = []
for pre in ("28kc", "4kc", "28k1p", "4k1p"):
    for a in ARCHS:
        if all((pre, a, ds) in gap for ds in MAIN):
            share = min(gap[(pre, a, ds)][0] for ds in MAIN)
            sig = all(gap[(pre, a, ds)][1] > 0 for ds in MAIN)
            full3 = all(gap[(pre, a, ds)][2] for ds in MAIN)
            lev = ("STRONG" if share >= 0.5 and sig else "MODERATE" if share >= 1 / 3 and sig else "small") if full3 else "not evaluable (< 3 seeds)"
            if pre == "28kc": levels.append(lev)
            verdict.append(f"- Gap closed, {NAME[a]} {FAM[pre]}{'' if pre == '28kc' else ' (information)'}: InfographicVQA "
                           f"{100 * gap[(pre, a, 'InfographicVQA')][0]:.1f}%, DocVQA {100 * gap[(pre, a, 'DocVQA')][0]:.1f}%, gain CIs exclude 0: {sig} -> {lev}")
if levels:
    verdict.append(f"- Gap-closed rule (run 2's, unchanged; 28k converged families): "
                   f"{'STRONG' if 'STRONG' in levels else 'MODERATE' if 'MODERATE' in levels else 'neither STRONG nor MODERATE'}")
verdict.append("- Run 3's one-pass rows (28k1p) are reported as 'one pass, cosine'; their verdicts are run 3's (its own rule, its own summary).")


def transfer_block(sets, title):
    blk, any_ = [f"## {title}", ""], False
    for ds in sets:
        cur = load(os.path.join(args.root, "transfer", f"rung{R}", f"preds_{ds}.jsonl"))
        if cur is None: continue
        any_ = True
        S, st = cur["S"], cur["S"]["stock"]
        blk += [f"### {ds}: n = {len(cur['q'])}, stock-{R} {st.mean():.4f}", ""]
        for a in ARCHS:
            ms = {}
            for pre in ("28kc", "4kc", "28k1p"):
                m, rows, excl = fam(S, pre, a)
                if m is None:
                    if excl: blk.append(f"- {NAME[a]} {FAM[pre]}: NOT EVALUABLE (all seeds diverged: {excl})")
                    continue
                ms[pre] = m
                sl, spr = seedline(rows, st)
                blk.append(f"- {NAME[a]} {FAM[pre]} (seeds {len(rows)}): gain {fmt(m - st)}; seed gains {sl} (spread {spr:.4f})")
            if "28kc" in ms and "4kc" in ms:
                blk.append(f"  - 28k converged minus 4k converged (same batch): {fmt(ms['28kc'] - ms['4kc'])}")
            if "28kc" in ms and "28k1p" in ms:
                blk.append(f"  - 28k converged minus 28k one pass (same batch): {fmt(ms['28kc'] - ms['28k1p'])}")
        blk.append("")
    return blk if any_ else []


out += transfer_block(UNSEEN, "Never trained on (OCRBench, AI2D, MMStar, POPE): reported without a verdict")
out += transfer_block(FAMILY_TRAINED, "Trained-on family (train split in the mix): ChartQA test, TextVQA val")
out += ["Leakage: same split as run 3 (scripts/88, held-out by image, 4-bit near-duplicate guard against the eight evaluation sets and "
        "the held-out images); the 28k checkpoints are leak-checked only against the eight evaluation sets of this run; do not evaluate "
        "them on other benchmarks without a new check.", ""]
text = "\n".join(["# Verdicts (rules fixed before results)", ""] + (verdict or ["- nothing evaluable yet"]) + [""] + out) + "\n"
open(args.out or os.path.join(args.root, "summary.md"), "w").write(text)
print(text)
