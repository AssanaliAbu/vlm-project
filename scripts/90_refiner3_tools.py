"""Refiner run 3 (2026-11-21) helpers for the pipeline. CPU only (torch.load of small checkpoints), no model.

  select        --dir CK/rung140_t560
                best-val checkpoint per arm = lowest FINITE held-out validation KL in val_log.jsonl (a tie goes to the
                earlier step; the evaluation sets are never read). val_log must hold exactly the validation steps listed
                in summary.json, ending at the final step. Copies <spec>_step<N>.pt to best/<spec>_best.pt and writes
                best/best.json, with diverged: true and the first non-finite step for any arm that produced a non-finite
                training or validation KL. Checks that each copied checkpoint's stored val_kl and step equal the log's.
  resume_check  --a DIR_INTERRUPTED --b DIR_REFERENCE
                resume self-test: same optimiser steps, once each, with the same rows (idx_first / idx_last, samples) and
                the same lr; per-step training KL and every validation KL agree within |d| <= 1e-3 + 2e-2 x |value|
                (GPU kernels are not bitwise deterministic; a repeated or skipped row changes the per-step KL by far more);
                per arm, max |w_resumed - w_reference| <= 0.2 x max |w_reference - w_init| (w_init = the step-0 checkpoint).
  project       cost projection against the pipeline's real hard stop (the deadline file), including the pod time
                already used (from the billed-start estimate) and every remaining job: training + validation passes
                (with the teacher-cache cap applied), the 4k reference validation pass, main evaluation (all 19 rows,
                s/question measured in the dry run), transfer evaluation, model loads, stop grace and a safety margin.
                Exit code 1 if the remaining work does not fit before the deadline.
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
ap.add_argument("--eval_logs", nargs="*", default=[], help="KIND:RUNG=PATH, KIND main|transfer: scripts/40 logs of the dry evaluation")
ap.add_argument("--transfer_sets", default="OCRBench AI2D MMStar POPE")
ap.add_argument("--preflight", help="scripts/93 rows output (wall time reported)")
ap.add_argument("--skip", default="", help="finished jobs: train140 train280 eval140 eval280 transfer")
ap.add_argument("--load_h", type=float, default=0.06, help="model load + dataset start per GPU job")
ap.add_argument("--stop_grace_h", type=float, default=0.25)
ap.add_argument("--margin_h", type=float, default=0.25)
ap.add_argument("--price", type=float, default=0.72)
ap.add_argument("--out")
args = ap.parse_args()
TOL_ABS, TOL_REL = 1e-3, 2e-2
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
    ta, tb = jl(os.path.join(args.a, "train_log.jsonl")), jl(os.path.join(args.b, "train_log.jsonl"))
    key = lambda r: (r["step"], r["samples"], r["idx_first"], r["idx_last"])
    sa, sb = [r["step"] for r in ta], [r["step"] for r in tb]
    print(f"steps: interrupted+resumed {sa}; reference {sb}")
    if sa != list(range(1, len(sa) + 1)) or sa != sb: bad("optimiser steps differ, repeat or skip")
    if [key(r) for r in ta] != [key(r) for r in tb]: bad("rows per step differ")
    if any(abs(x["lr"] - y["lr"]) > 1e-12 for x, y in zip(ta, tb)): bad("lr per step differs")
    dk = max((abs(x["kl"][s] - y["kl"][s]) for x, y in zip(ta, tb) for s in y["kl"]), default=0.0)
    if not all(close(x["kl"][s], y["kl"][s]) for x, y in zip(ta, tb) for s in y["kl"]): bad("per-step training KL differs beyond tolerance")
    va, vb = jl(os.path.join(args.a, "val_log.jsonl")), jl(os.path.join(args.b, "val_log.jsonl"))
    print(f"validation steps: {[r['step'] for r in va]} vs {[r['step'] for r in vb]}")
    if [r["step"] for r in va] != [r["step"] for r in vb]: bad("validation steps differ")
    dv = max((abs(x["val_kl"][s] - y["val_kl"][s]) for x, y in zip(va, vb) for s in y["val_kl"]), default=0.0)
    if not all(close(x["val_kl"][s], y["val_kl"][s]) for x, y in zip(va, vb) for s in y["val_kl"]): bad("validation KL differs beyond tolerance")
    print(f"tolerance |d| <= {TOL_ABS} + {TOL_REL} x |value|: max |d| training KL {dk:.2e}, validation KL {dv:.2e}")
    sm = json.load(open(os.path.join(args.a, "summary.json")))
    print(f"resumed_from: {sm['resumed_from']}")
    if not sm["resumed_from"]: bad("run A did not resume")
    for pa in sorted(glob.glob(os.path.join(args.a, "*_final.pt"))):
        name = os.path.basename(pa)
        pb, p0 = os.path.join(args.b, name), os.path.join(args.b, name.replace("_final.pt", "_step00000.pt"))
        A, B, W0 = (torch.load(p, map_location="cpu", weights_only=False)["state_dict"] for p in (pa, pb, p0))
        d = max(float((A[k].float() - B[k].float()).abs().max()) for k in B)
        moved = max(float((B[k].float() - W0[k].float()).abs().max()) for k in B)
        print(f"{name}: max |w_resumed - w_reference| {d:.3e}; max |w_reference - w_init| {moved:.3e}; ratio {d / max(moved, 1e-30):.3f} (limit 0.2)")
        if moved == 0 or d > 0.2 * moved: bad(f"{name}: resumed weights differ from the reference by more than 0.2 x the training movement")
    print("RESUME CHECK PASSED" if ok else "RESUME CHECK FAILED")
    sys.exit(0 if ok else 1)

else:   # project
    now = args.now or time.time()
    deadline = float(open(args.deadline).read().split()[0])
    billed = float(open(args.billed_start).read().split()[0])
    skip = set(args.skip.split())
    rep = json.load(open(os.path.join(args.split, "split_report.json")))
    n_train, n_val = rep["train_rows"], rep["val_rows"]
    lines, need = [], {}
    spq = {}
    for spec in args.eval_logs:
        k, p = spec.split("=", 1)
        txt = open(p).read() if os.path.exists(p) else ""
        m = re.findall(r"DONE (\d+) new questions in (\d+)s", txt)
        assert m and int(m[-1][0]) > 0, f"no timing in {p}"
        spq[k] = int(m[-1][1]) / int(m[-1][0])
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
        steps = int(n_train * (1 - s["train_skipped_long_answer"] / max(s["train_rows_listed"], 1))) // args.accum
        k = max(1, round(steps / args.val_every))
        h_train = 0 if f"train{rung}" in skip else n_train / sps / 3600
        h_val = 0 if f"train{rung}" in skip else (first + k * cached + cached) / 3600   # + one 4k-reference pass (6 arms)
        q_main = spq.get(f"main:{rung}")
        assert q_main is not None or f"eval{rung}" in skip, f"no main-evaluation timing for rung {rung} (--eval_logs main:{rung}=LOG)"
        q_main = q_main or 0.0
        h_eval = 0 if f"eval{rung}" in skip else 4000 * q_main / 3600
        tq = sum(NQ[x] for x in args.transfer_sets.split())
        h_tr = 0 if "transfer" in skip or not tq else tq * spq.get(f"transfer:{rung}", 0) / 3600
        need[rung] = {"train": h_train, "val": h_val, "eval": h_eval, "transfer": h_tr}
        lines.append(f"rung {rung}: dry {s['samples_used']} rows at {sps} samples/s (six arms, training only), peak {s['peak_gb']} GB; "
                     f"validation {s['val_used']} rows: first {s['val_pass_first_s']} s, cached {s['val_pass_cached_mean_s']} s; teacher cache "
                     f"{s['teacher_cache_gb']} GB in the dry run -> {cache_full:.2f} GB for {n_val} rows (cap {cap} GB"
                     f"{', EXCEEDED: uncached share recomputed every pass' if cache_full > cap else ''}); "
                     f"main eval {q_main:.2f} s/question (19 rows); transfer {spq.get(f'transfer:{rung}', 0):.2f} s/question (7 rows)")
        lines.append(f"  remaining: training {h_train:.2f} h ({n_train} rows) + validation {h_val:.2f} h ({k + 2} passes of {n_val} rows incl. "
                     f"the 4k reference pass) + main eval {h_eval:.2f} h + transfer {h_tr:.2f} h")
    jobs = sum(1 for r in (140, 280) for j in ("train", "eval") if f"{j}{r}" not in skip) + (0 if "transfer" in skip else 2)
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
    sys.exit(0 if fits else 1)
