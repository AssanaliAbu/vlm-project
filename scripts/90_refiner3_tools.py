"""Refiner run 3 (2026-11-21) helpers for the pipeline. CPU only (torch.load of small checkpoints), no model.

  select        --dir CK/rung140_t560
                best-val checkpoint per arm = lowest held-out validation KL in val_log.jsonl (a tie goes to
                the earlier step; the evaluation sets are never read). Copies <spec>_step<N>.pt to
                best/<spec>_best.pt and writes best/best.json. Checks that each copied checkpoint's
                stored val_kl and step equal the log's.
  resume_check  --a DIR_INTERRUPTED --b DIR_REFERENCE
                the resume self-test: the interrupted-then-resumed run and the uninterrupted run must
                have the same optimiser steps, once each, with the same rows (idx_first / idx_last,
                samples) and the same validation steps; their final weights are compared (reported;
                fails only on a gross difference, max |dw| > 5% of max |w|: GPU kernels need not be
                bitwise deterministic).
  project       --dry DIR (with rung140_t560/summary.json, rung280_t1120/summary.json) --split SPLIT_DIR
                cost projection of the full run from the dry run (samples/s and validation-pass times),
                with the evaluation-time estimates given on the command line.
"""
import argparse, glob, json, os, shutil, sys

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["select", "resume_check", "project"])
ap.add_argument("--dir")
ap.add_argument("--a")
ap.add_argument("--b")
ap.add_argument("--dry")
ap.add_argument("--split")
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--val_every", type=int, default=200)
ap.add_argument("--eval_h", type=float, default=2.0, help="main evaluation, both rungs (estimate)")
ap.add_argument("--transfer_h", type=float, default=1.3, help="transfer evaluation, both rungs (estimate)")
ap.add_argument("--overhead_h", type=float, default=0.5, help="model loads, summaries, stop grace")
ap.add_argument("--spent_h", type=float, default=0.0, help="pod hours already used (setup, selftest, dry run)")
ap.add_argument("--price", type=float, default=0.72)
ap.add_argument("--cap", type=float, default=13.0)
ap.add_argument("--out")
args = ap.parse_args()


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


if args.cmd == "select":
    import torch
    vl = jl(os.path.join(args.dir, "val_log.jsonl"))
    steps = [r["step"] for r in vl]
    assert len(steps) == len(set(steps)), f"duplicate validation steps {steps}"
    specs = list(vl[0]["val_kl"])
    os.makedirs(os.path.join(args.dir, "best"), exist_ok=True)
    out = {"rule": "lowest held-out validation KL (training-split hold-out); tie -> earlier step", "val_steps": steps, "arms": {}}
    for spec in specs:
        v, s = min((r["val_kl"][spec], r["step"]) for r in vl)
        src = os.path.join(args.dir, f"{spec.replace(':', '_')}_step{s:05d}.pt")
        ck = torch.load(src, map_location="cpu", weights_only=False)
        assert ck["spec"] == spec and ck["step"] == s and abs(ck["val_kl"] - v) < 1e-9, (src, ck["step"], ck["val_kl"], v)
        dst = os.path.join(args.dir, "best", f"{spec.replace(':', '_')}_best.pt")
        shutil.copyfile(src, dst)
        out["arms"][spec] = {"step": s, "val_kl": v, "final_step": steps[-1], "final_val_kl": vl[-1]["val_kl"][spec],
                             "step0_val_kl": vl[0]["val_kl"][spec], "file": dst}
    json.dump(out, open(os.path.join(args.dir, "best", "best.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))

elif args.cmd == "resume_check":
    import torch
    ok = True
    ta, tb = jl(os.path.join(args.a, "train_log.jsonl")), jl(os.path.join(args.b, "train_log.jsonl"))
    key = lambda r: (r["step"], r["samples"], r["idx_first"], r["idx_last"])
    sa, sb = [r["step"] for r in ta], [r["step"] for r in tb]
    print(f"steps: interrupted+resumed {sa}; reference {sb}")
    if sa != list(range(1, len(sa) + 1)) or sa != sb: ok = False; print("FAIL: optimiser steps differ, repeat or skip")
    if [key(r) for r in ta] != [key(r) for r in tb]: ok = False; print("FAIL: rows per step differ")
    va, vb = [r["step"] for r in jl(os.path.join(args.a, "val_log.jsonl"))], [r["step"] for r in jl(os.path.join(args.b, "val_log.jsonl"))]
    print(f"validation steps: {va} vs {vb}")
    if va != vb: ok = False; print("FAIL: validation steps differ")
    sm = json.load(open(os.path.join(args.a, "summary.json")))
    print(f"resumed_from: {sm['resumed_from']}")
    if not sm["resumed_from"]: ok = False; print("FAIL: run A did not resume")
    for pa in sorted(glob.glob(os.path.join(args.a, "*_final.pt"))):
        pb = os.path.join(args.b, os.path.basename(pa))
        A, B = torch.load(pa, map_location="cpu", weights_only=False), torch.load(pb, map_location="cpu", weights_only=False)
        d = max(float((A["state_dict"][k].float() - B["state_dict"][k].float()).abs().max()) for k in A["state_dict"])
        m = max(float(B["state_dict"][k].float().abs().max()) for k in B["state_dict"])
        kl = [abs(x["kl"][A["spec"]] - y["kl"][A["spec"]]) for x, y in zip(ta, tb)]
        print(f"{os.path.basename(pa)}: final weights max |dw| {d:.3e} (max |w| {m:.3e}); per-step train KL max |d| {max(kl):.3e}")
        if d > 0.05 * m: ok = False; print("FAIL: weights differ grossly")
    print("RESUME CHECK PASSED" if ok else "RESUME CHECK FAILED")
    sys.exit(0 if ok else 1)

else:   # project
    rep = json.load(open(os.path.join(args.split, "split_report.json")))
    n_train, n_val = rep["train_rows"], rep["val_rows"]
    lines, hours = [], {}
    for rung, teacher in ((140, 560), (280, 1120)):
        s = json.load(open(os.path.join(args.dry, f"rung{rung}_t{teacher}", "summary.json")))
        sps = s["samples_per_s"]
        f = n_val / max(s["val_used"], 1)
        first = s["val_pass_first_s"] * f
        cached = (s["val_pass_cached_mean_s"] or s["val_pass_first_s"]) * f
        steps = int(n_train * (1 - s["train_skipped_long_answer"] / max(s["train_rows_listed"], 1))) // args.accum
        k = max(1, round(steps / args.val_every))
        h_train, h_val = n_train / sps / 3600, (first + k * cached) / 3600
        hours[rung] = h_train + h_val
        lines.append(f"rung {rung}: dry run {s['samples_used']} rows at {sps} samples/s (six arms, training only), peak {s['peak_gb']} GB; "
                     f"validation pass {s['val_used']} rows: first {s['val_pass_first_s']} s, cached {s['val_pass_cached_mean_s']} s "
                     f"-> full run {n_train} rows ~ {h_train:.2f} h + {k + 1} validation passes of {n_val} rows ~ {h_val:.2f} h")
    tot = sum(hours.values()) + args.eval_h + args.transfer_h + args.overhead_h + args.spent_h
    usd = tot * args.price
    lines.append(f"total ~ {tot:.2f} h (training+validation {sum(hours.values()):.2f}, main eval {args.eval_h}, transfer {args.transfer_h}, "
                 f"overhead {args.overhead_h}, already spent {args.spent_h}) x ${args.price}/hr ~ ${usd:.2f} (hard stop ${args.cap})")
    lines.append("WITHIN CAP" if usd <= args.cap else
                 f"OVER CAP: without the transfer evaluation ~ ${(tot - args.transfer_h) * args.price:.2f}")
    print("\n".join(lines))
    if args.out:
        json.dump({"lines": lines, "hours": hours, "total_h": tot, "usd": usd, "cap": args.cap}, open(args.out, "w"), indent=1)
