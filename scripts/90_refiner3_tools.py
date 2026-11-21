"""Refiner run 3 (2026-11-21) helpers for the pipeline. CPU only (torch.load of small checkpoints), no model.

  select        --dir CK/rung140_t560
                best-val checkpoint per arm = lowest FINITE held-out validation KL in val_log.jsonl (a tie goes to the
                earlier step; the evaluation sets are never read). val_log must hold exactly the validation steps listed
                in summary.json, ending at the final step. Copies <spec>_step<N>.pt to best/<spec>_best.pt and writes
                best/best.json, with diverged: true and the first non-finite step for any arm that produced a non-finite
                training or validation KL. Checks that each copied checkpoint's stored val_kl and step equal the log's.
  resume_check  --a DIR_INTERRUPTED --b DIR_REFERENCE
                resume self-test, independent of GPU run-to-run repeatability (two runs already differ after the first
                optimiser step: bf16, non-deterministic kernels). FAIL only on: (a) steps / rows (samples, idx_first,
                idx_last) / lr schedule / validation steps not identical; (b) no "state_hash_ok" for every resume in the
                resumed run's summary.json (scripts/89 recomputes a sha256 over parameters, optimiser states, row cursor and
                step right after loading resume.pt and asserts it equals the one recorded when resume.pt was written);
                (c) per arm ||w_resumed - w_reference||_2 > 0.5 x ||w_reference - w_init||_2; (d) non-finite values.
                KL differences are information, printed before and after the interruption; soft guard: fail only if the
                largest difference after the resume is > 5 x the largest before it AND > 0.2.
  project       cost projection against the pipeline's real hard stop (the deadline file), including the pod time
                already used (from the billed-start estimate) and every remaining job: training + validation passes
                (with the teacher-cache cap applied), the 4k reference validation pass, main evaluation (all 19 rows,
                steady s/question and per-set start-up measured in the dry run), transfer evaluation, model loads, stop grace and
                a safety margin; progress of an interrupted run is subtracted (--ck_full resume.json, --res preds files).
                Exit code 1 if the remaining work does not fit before the deadline, 3 on a projection error.
"""
import argparse, glob, json, math, os, re, shutil, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["select", "resume_check", "project"])
ap.add_argument("--dir")
ap.add_argument("--a")
ap.add_argument("--b")
ap.add_argument("--dry")
ap.add_argument("--split")
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--val_every", type=int, default=200)
ap.add_argument("--deadline", help="file with the hard-stop epoch (pipeline)")
ap.add_argument("--billed_start", help="file with the billed-start epoch estimate (pipeline)")
ap.add_argument("--now", type=float, default=None)
ap.add_argument("--eval_logs", nargs="*", default=[], help="KIND:RUNG=PATH, KIND main|transfer: scripts/40 --time_log files of the dry evaluation")
ap.add_argument("--ck_full", help="checkpoint folder of the full run (resume.json per rung, written by scripts/89 with resume.pt: rows already consumed)")
ap.add_argument("--res", help="results folder of the full run (preds files: questions already evaluated)")
ap.add_argument("--transfer_sets", default="OCRBench AI2D MMStar POPE")
ap.add_argument("--preflight", help="scripts/93 rows output (wall time reported)")
ap.add_argument("--skip", default="", help="finished jobs: train140 train280 eval140 eval280 transfer")
ap.add_argument("--load_h", type=float, default=0.06, help="model load + dataset start per GPU job")
ap.add_argument("--stop_grace_h", type=float, default=0.25)
ap.add_argument("--margin_h", type=float, default=0.75)
ap.add_argument("--price", type=float, default=0.72)
ap.add_argument("--out")
args = ap.parse_args()
TOL_ABS, TOL_REL = 1e-3, 2e-2
WEIGHT_L2_LIMIT = 0.5   # GPU backward is not bitwise repeatable; Adam's early steps amplify that element-wise, not in L2
NQ = {"OCRBench": 1000, "AI2D": 1544, "MMStar": 1500, "POPE": 1800, "ChartQA": 1250, "TextVQA": 1667}   # run 2's strided subsets


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def close(x, y):
    return (math.isnan(x) and math.isnan(y)) or abs(x - y) <= TOL_ABS + TOL_REL * abs(y)


if args.cmd == "select":
    import torch
    vl = jl(os.path.join(args.dir, "val_log.jsonl"))
    sm = json.load(open(os.path.join(args.dir, "summary.json")))
    steps = [r["step"] for r in vl]
    assert steps == sm["val_steps"], f"validation points {steps} != expected {sm['val_steps']}"
    assert steps[-1] == sm["steps"], f"last validation point {steps[-1]} is not the final step {sm['steps']}"
    specs = list(vl[0]["val_kl"])
    os.makedirs(os.path.join(args.dir, "best"), exist_ok=True)
    out = {"rule": "lowest finite held-out validation KL (training-split hold-out); tie -> earlier step", "val_steps": steps, "arms": {}}
    for spec in specs:
        fin = [(r["val_kl"][spec], r["step"]) for r in vl if math.isfinite(r["val_kl"][spec])]
        nonfin = [r["step"] for r in vl if not math.isfinite(r["val_kl"][spec])]
        div_step = sm.get("diverged", {}).get(spec)
        if nonfin: div_step = min([s for s in (div_step,) if s is not None] + nonfin)
        assert fin, f"{spec}: no finite validation KL"
        v, s = min(fin)
        src = os.path.join(args.dir, f"{spec.replace(':', '_')}_step{s:05d}.pt")
        ck = torch.load(src, map_location="cpu", weights_only=False)
        assert ck["spec"] == spec and ck["step"] == s and abs(ck["val_kl"] - v) < 1e-9, (src, ck["step"], ck["val_kl"], v)
        dst = os.path.join(args.dir, "best", f"{spec.replace(':', '_')}_best.pt")
        shutil.copyfile(src, dst)
        out["arms"][spec] = {"step": s, "val_kl": v, "final_step": steps[-1], "final_val_kl": vl[-1]["val_kl"][spec],
                             "step0_val_kl": vl[0]["val_kl"][spec], "diverged": div_step is not None, "diverged_step": div_step,
                             "file": dst}
        if div_step is not None: print(f"DIVERGED: {spec} (first non-finite KL at step {div_step})")
    json.dump(out, open(os.path.join(args.dir, "best", "best.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))

elif args.cmd == "resume_check":
    import torch
    ok = True

    def bad(msg):
        global ok
        ok = False; print("FAIL:", msg)
    fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
    ta, tb = jl(os.path.join(args.a, "train_log.jsonl")), jl(os.path.join(args.b, "train_log.jsonl"))
    va, vb = jl(os.path.join(args.a, "val_log.jsonl")), jl(os.path.join(args.b, "val_log.jsonl"))
    # (a) identical steps, rows and lr schedule (deterministic, independent of GPU repeatability)
    key = lambda r: (r["step"], r["samples"], r["idx_first"], r["idx_last"])
    sa, sb = [r["step"] for r in ta], [r["step"] for r in tb]
    print(f"steps: interrupted+resumed {sa}; reference {sb}")
    if sa != list(range(1, len(sa) + 1)) or sa != sb: bad("optimiser steps differ, repeat or skip")
    if [key(r) for r in ta] != [key(r) for r in tb]: bad("rows per step (samples / idx_first / idx_last) differ")
    if len(ta) != len(tb) or any(abs(x["lr"] - y["lr"]) > 1e-12 for x, y in zip(ta, tb)): bad("lr schedule differs")
    if [r["step"] for r in va] != [r["step"] for r in vb]: bad("validation steps differ")
    # (b) exact-restore evidence written by scripts/89 at resume time
    sm = json.load(open(os.path.join(args.a, "summary.json")))
    rf = sm.get("resumed_from", [])
    print(f"resumed_from: {rf}")
    if not rf: bad("run A did not resume")
    elif not all(e.get("state_hash_ok") is True for e in rf): bad("no 'resume state hash OK' evidence for every resume")
    # (d) non-finite values
    for nm, rows, fld in (("A train", ta, "kl"), ("B train", tb, "kl"), ("A val", va, "val_kl"), ("B val", vb, "val_kl")):
        if not all(fin(v) for r in rows for v in r[fld].values()): bad(f"non-finite KL in {nm}")
    # information: KL differences before and after the interruption (two GPU runs are not bitwise repeatable)
    r0 = rf[0]["step"] if rf else 0
    dk = [(x["step"], max(abs(x["kl"][s] - y["kl"][s]) for s in y["kl"])) for x, y in zip(ta, tb)]
    dv = [(x["step"], max(abs(x["val_kl"][s] - y["val_kl"][s]) for s in y["val_kl"])) for x, y in zip(va, vb)]
    pre = max([d for st_, d in dk if st_ <= r0] + [d for st_, d in dv if st_ <= r0] + [0.0])
    post = max([d for st_, d in dk if st_ > r0] + [d for st_, d in dv if st_ > r0] + [0.0])
    print("training KL |A - B| per step: " + ", ".join(f"{st_}{'*' if st_ > r0 else ''} {d:.2e}" for st_, d in dk) + f" (* = after the resume at step {r0})")
    print("validation KL |A - B| per point: " + ", ".join(f"{st_} {d:.2e}" for st_, d in dv))
    print(f"largest KL difference before the interruption {pre:.3e}, after it {post:.3e} (information; soft guard: fail only if "
          f"after > 5 x before AND after > 0.2)")
    if post > 5 * pre and post > 0.2: bad("KL differences after the resume are far larger than before it (soft guard)")
    # (c) weights: relative L2 per arm; (d) non-finite weights
    for pa in sorted(glob.glob(os.path.join(args.a, "*_final.pt"))):
        name = os.path.basename(pa)
        pb, p0 = os.path.join(args.b, name), os.path.join(args.b, name.replace("_final.pt", "_step00000.pt"))
        A, B, W0 = (torch.load(p, map_location="cpu", weights_only=False)["state_dict"] for p in (pa, pb, p0))
        if not all(torch.isfinite(X[k]).all() for X in (A, B) for k in B): bad(f"{name}: non-finite weights"); continue
        l2 = lambda X, Y: math.sqrt(sum(float((X[k].float() - Y[k].float()).pow(2).sum()) for k in B))
        mx = lambda X, Y: max(float((X[k].float() - Y[k].float()).abs().max()) for k in B)
        d, moved = l2(A, B), l2(B, W0)
        r = d / moved if moved > 0 else float("inf")
        print(f"{name}: ||w_resumed - w_reference||_2 / ||w_reference - w_init||_2 = {r:.4f} (limit {WEIGHT_L2_LIMIT}); "
              f"max-element ratio {mx(A, B) / max(mx(B, W0), 1e-30):.4f} (information only)")
        if not r <= WEIGHT_L2_LIMIT: bad(f"{name}: resumed weights differ from the reference by more than {WEIGHT_L2_LIMIT} x the training movement (L2)")
    print("RESUME CHECK PASSED" if ok else "RESUME CHECK FAILED")
    sys.exit(0 if ok else 1)

else:   # project (exit 0 = fits, 1 = over the hard stop, 3 = projection error)
    import traceback

    def nlines(p):
        return sum(1 for l in open(p) if l.strip()) if os.path.exists(p) else 0

    def timing(p):
        """scripts/40 --time_log -> {set: (steady s/question from the 2nd question on, start-up s incl. the 1st question, n)}"""
        ev = jl(p)
        out = {}
        for ds in dict.fromkeys(e["ds"] for e in ev):
            mine = [e for e in ev if e["ds"] == ds]
            i0 = max(i for i, e in enumerate(mine) if e["event"] == "start")   # last run of this set only
            st, q = mine[i0]["t"], [e["t"] for e in mine[i0 + 1:] if e["event"] == "q"]
            assert len(q) >= 5, f"too few timed questions for {ds} in {p} (last run)"
            out[ds] = ((q[-1] - q[0]) / (len(q) - 1), q[0] - st, len(q))
        return out

    def project():
        now = args.now or time.time()
        deadline = float(open(args.deadline).read().split()[0])
        billed = float(open(args.billed_start).read().split()[0])
        skip = set(args.skip.split())
        rep = json.load(open(os.path.join(args.split, "split_report.json")))
        n_train, n_val = rep["train_rows"], rep["val_rows"]
        lines, need = [], {}
        tim = {k: timing(p) for k, p in (spec.split("=", 1) for spec in args.eval_logs)}
        jobs = 0
        for rung, teacher in ((140, 560), (280, 1120)):
            s = json.load(open(os.path.join(args.dry, f"rung{rung}_t{teacher}", "summary.json")))
            sps = s["samples_per_s"]
            f = n_val / max(s["val_used"], 1)
            first = s["val_pass_first_s"] * f
            cached = (s["val_pass_cached_mean_s"] or s["val_pass_first_s"]) * f
            cache_full = s.get("teacher_cache_gb_full_val_estimate", s["teacher_cache_gb"] * f)
            cap = s.get("teacher_cache_cap_gb", 6.0)
            if cache_full > cap:   # B6: rows beyond the cap are recomputed (teacher forward) on every pass
                cached += (1 - cap / cache_full) * (first - cached)
            sched = int(n_train * (1 - s["train_skipped_long_answer"] / max(s["train_rows_listed"], 1))) // args.accum * args.accum
            k = max(1, round(sched / args.accum / args.val_every))
            # P1: progress of an interrupted run (rows consumed per the training log)
            rj = os.path.join(args.ck_full, f"rung{rung}_t{teacher}", "resume.json") if args.ck_full else ""
            done = json.load(open(rj))["n_used"] if rj and os.path.exists(rj) else 0   # rows in the resume state (89 writes it with resume.pt)
            frac = min(1.0, done / max(sched, 1))
            if f"train{rung}" in skip: frac = 1.0
            h_train = (1 - frac) * sched / sps / 3600
            # fresh: step-0 pass (uncached) + k cached passes + the 4k reference pass; after a restart the teacher cache is empty,
            # so the first remaining pass is uncached again
            h_val = 0.0 if frac >= 1 else ((first + k * cached if done == 0 else (first - cached) + (1 - frac) * k * cached) + cached) / 3600
            jobs += frac < 1
            tm = tim.get(f"main:{rung}", {})
            assert tm or f"eval{rung}" in skip, f"no main-evaluation timing for rung {rung} (--eval_logs main:{rung}=TIMELOG)"
            h_eval = 0.0
            if f"eval{rung}" not in skip:
                for ds in ("InfographicVQA", "DocVQA"):
                    left = max(0, 2000 - nlines(os.path.join(args.res or "", "eval", f"rung{rung}", f"preds_{ds}.jsonl")))
                    rate, start, _ = tm[ds]
                    h_eval += (left * rate + start) / 3600
                jobs += 1
            tt = tim.get(f"transfer:{rung}", {})
            h_tr = 0.0
            if "transfer" not in skip and args.transfer_sets.split():
                assert tt, f"no transfer timing for rung {rung}"
                mr = sum(v[0] for v in tt.values()) / len(tt); ms = sum(v[1] for v in tt.values()) / len(tt)
                for ds in args.transfer_sets.split():
                    left = max(0, NQ[ds] - nlines(os.path.join(args.res or "", "transfer", f"rung{rung}", f"preds_{ds}.jsonl")))
                    rate, start, _ = tt.get(ds, (mr, ms, 0))
                    h_tr += (left * rate + start) / 3600
                jobs += 1
            need[rung] = {"train": h_train, "val": h_val, "eval": h_eval, "transfer": h_tr}
            lines.append(f"rung {rung}: dry {s['samples_used']} rows at {sps} samples/s (six arms, training only), peak {s['peak_gb']} GB; "
                         f"validation {s['val_used']} rows: first {s['val_pass_first_s']} s, cached {s['val_pass_cached_mean_s']} s; teacher cache "
                         f"{s['teacher_cache_gb']} GB in the dry run -> {cache_full:.2f} GB for {n_val} rows (cap {cap} GB"
                         f"{', EXCEEDED: uncached share recomputed every pass' if cache_full > cap else ''})")
            lines.append("  evaluation timing (steady s/question from the 2nd question on; start-up incl. the 1st question): main 19 rows "
                         + ", ".join(f"{d} {v[0]:.2f} s/q + {v[1]:.0f} s (n {v[2]})" for d, v in tm.items()) + "; transfer 7 rows "
                         + ", ".join(f"{d} {v[0]:.2f} s/q + {v[1]:.0f} s (n {v[2]})" for d, v in tt.items()))
            lines.append(f"  remaining: training {h_train:.2f} h ({100 * frac:.0f}% of {sched} rows done) + validation {h_val:.2f} h + "
                         f"main eval {h_eval:.2f} h + transfer {h_tr:.2f} h")
        work = sum(sum(v.values()) for v in need.values())
        total_need = work + jobs * args.load_h + 0.05 + args.stop_grace_h + args.margin_h
        avail = (deadline - now) / 3600
        spent = (now - billed) / 3600
        pre = json.load(open(args.preflight)) if args.preflight and os.path.exists(args.preflight) else None
        if pre: lines.append(f"preflight (CPU, every row, 4 budgets): {pre['wall_s']} s on {pre['workers']} workers, {pre['failures']} failures")
        lines.append(f"pod time used so far ~ {spent:.2f} h (since the billed-start estimate) ~ ${spent * args.price:.2f}")
        lines.append(f"remaining work {work:.2f} h + {jobs} model loads x {args.load_h} h + summary 0.05 h + stop grace {args.stop_grace_h} h "
                     f"+ margin {args.margin_h} h = {total_need:.2f} h; time left before the hard stop {avail:.2f} h "
                     f"(deadline {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(deadline))}, cost at the deadline "
                     f"${(deadline - billed) / 3600 * args.price:.2f})")
        fits = total_need <= avail
        lines.append(f"projected total ~ ${(spent + total_need) * args.price:.2f}; " + (
            f"FITS (margin {avail - total_need:.2f} h)" if fits else
            f"OVER by {total_need - avail:.2f} h; without the transfer evaluation: "
            f"{'fits' if total_need - sum(v['transfer'] for v in need.values()) - 2 * args.load_h <= avail else 'still over'}"))
        print("\n".join(lines))
        if args.out:
            json.dump({"lines": lines, "need": need, "total_need_h": total_need, "available_h": avail, "spent_h": spent, "fits": fits,
                       "now": now, "deadline": deadline}, open(args.out, "w"), indent=1)
        return fits

    try:
        fits = project()
    except Exception:
        print("PROJECTION ERROR (not a cost verdict):\n" + traceback.format_exc(), flush=True)
        sys.exit(3)
    sys.exit(0 if fits else 1)
