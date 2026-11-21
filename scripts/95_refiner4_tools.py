"""Refiner run 4 (2026-11-21) helpers for the pipeline (rule: notes/decisions.md, "Refiner run 4 rule (coordinator): train
to convergence"). CPU only; torch is imported only by select / resume_check (small checkpoints), never a model.

  select          --dir CONT --phase1 P1
                  reported checkpoint per arm = lowest finite held-out validation KL over the whole two-phase procedure:
                  phase one's best (P1/best/best.json + P1/best/<spec>_best.pt, written by scripts/90 select; run 3's for the
                  28k side) and every continuation validation point of CONT/val_log.jsonl (kind "point"); a tie goes to the
                  earlier step (phase one first). The evaluation sets are never read. Copies the file to
                  CONT/best/<spec>_best.pt and writes CONT/best/best.json with the arm's status (CONVERGED / NOT CONVERGED at
                  cap / DIVERGED), stop step, halvings and passes seen (from CONT/summary.json). Checks each copied
                  checkpoint's stored spec, step and val_kl against the log. Refuses a summary whose plateau settings are not
                  the rule's (rel 0.005, patience 4, halvings 3, no per-arm test thresholds) unless --allow_test_plateau.
  resume_check    --a CONT_INTERRUPTED --b CONT_REFERENCE --init P1/resume.pt
                  continuation resume self-test: FAIL on (a) steps / rows (samples, pass, position, idx of every row) / per-arm
                  lr / set of training arms per step / validation steps / plateau events and states (lr, halvings, stopped,
                  stop step and reason) not identical; (b) no state_hash_ok for every resume and for the phase-one load;
                  (c) per arm ||w_a - w_b|| > 0.5 x ||w_b - w_init|| (w_init = the phase-one weights); (d) non-finite
                  values. KL differences are information (soft guard as scripts/90: fail only if after > 5 x before and > 0.2).
  selftest_check  --a CONT --forced conv:0,attn:0 [--c CONT_4K --c_p1 P1_4K --c_full_epochs E]
                  the self-test's behavioural checks: phase-one load hash verified; a resume inside a continuation pass
                  (pass >= 2, 0 < position < rows per pass) with its state hash verified; the forced arms halved three times
                  and STOPPED (patience exhausted) before the end, taking no training step and no validation after their stop,
                  while at least one other arm continued to the cap; lr per step = ramp, then cont_lr / 2^halvings; the
                  continuation-start validation check applied; every continuation pass consumed exactly the rows of
                  random.Random(pass) order (no row repeated or skipped within a pass). 4k two-phase mode (--c): phase one is
                  one cosine pass over the first N rows; the continuation started from its resume.pt and ended at the step cap
                  int(E x steps per pass of the full training file) after more than one pass.
  stage_r3        --ckdir outputs/ckpt_refiner3/full/rung140_t560 --resdir outputs/results/refiner_run3/train/rung140_t560 --out STAGE
                  (laptop, before an upload; reads run 3's files, never writes them) assembles the R3 input folder of
                  run_refiner4.sh: resume.pt, train_log.jsonl, val_log.jsonl (checkpoint folder), summary.json and best/best.json
                  (checkpoint folder, else results folder; identical if both exist), best/<spec>_best.pt (checkpoint folder's
                  best/, else the step checkpoint best.json names, checked against its stored step and val_kl), then SHA256SUMS.
                  Refuses an --out inside run 3's folders (--ckdir, --resdir, outputs/ckpt_refiner3, outputs/results/refiner_run3,
                  /workspace/ckpt_r3, /workspace/results_r3).
                  Verifies the resume.pt the way scripts/89 --init_from will: one complete pass (step = summary steps, rows =
                  scheduled rows), the recorded state hash recomputed from rebuilt arms, the final lr of every arm.
  project         cost projection of the remaining run-4 work at one rung for PART 28k / 4k / both: worst case (every arm runs
                  to the cap: 4 continuation passes of the 28k file; the 4k continuation runs the same number of steps) and a
                  typical case (each continuation stops after --typical_frac of its cap); training from the dry run's
                  samples/s, validation passes (continuation-start pass uncached, then cached; teacher-cache cap applied),
                  main evaluation (19 rows) and transfer evaluation (13 rows) from the dry evaluation timing, model loads,
                  summary, stop grace and margin; progress already made (resume.json, prediction files) is subtracted.
                  Stopped arms make later passes cheaper; that saving is not counted. The cap is int(--cap_passes x steps per
                  28k pass) (CAP_PASSES, float). Also writes reserve_h: the time after training (select, main evaluation,
                  transfer, their model loads, summary, stop grace, margin) that the trainer's time guard keeps free.
                  Exit 0 = the worst case fits before the hard stop, 1 = it does not, 3 = projection error.
"""
import argparse, glob, hashlib, json, math, os, shutil, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from merger.plateau import pass_order  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["select", "resume_check", "selftest_check", "project", "stage_r3"])
ap.add_argument("--ckdir"); ap.add_argument("--resdir")
ap.add_argument("--dir"); ap.add_argument("--phase1")
ap.add_argument("--a"); ap.add_argument("--b"); ap.add_argument("--init")
ap.add_argument("--forced", default="conv:0,attn:0")
ap.add_argument("--halvings", type=int, default=3)
ap.add_argument("--c"); ap.add_argument("--c_p1"); ap.add_argument("--c_full_epochs", type=float, default=None)
# project
ap.add_argument("--part", choices=["28k", "4k", "both"])
ap.add_argument("--rung", type=int)
ap.add_argument("--dry", help="dry cosine run folder (summary.json): samples/s and validation pass times")
ap.add_argument("--dry_cont", default=None, help="optional dry 28k continuation folder (summary.json): full-set validation pass times")
ap.add_argument("--split"); ap.add_argument("--preflight")
ap.add_argument("--ck", help="checkpoint root of the run (28k/, 4k_p1/, 4k/ with resume.json / summary.json)")
ap.add_argument("--res", help="results folder of the run (eval/, transfer/ prediction files)")
ap.add_argument("--eval_logs", nargs="*", default=[], help="main=TIMELOG transfer=TIMELOG (scripts/40 --time_log of the dry evaluation)")
ap.add_argument("--transfer_sets", default="OCRBench AI2D MMStar POPE")
ap.add_argument("--deadline"); ap.add_argument("--billed_start"); ap.add_argument("--now", type=float, default=None)
ap.add_argument("--cap_passes", type=float, default=3.0, help="CAP_PASSES: continuation step cap = int(CAP_PASSES x steps per 28k pass)")
ap.add_argument("--typical_passes", type=float, default=2.0, help="typical case: each continuation stops after this many passes' worth of steps")
ap.add_argument("--allow_test_plateau", action="store_true", help="select: accept self-test plateau settings (tests only)")
ap.add_argument("--n_base", type=int, default=4000)
ap.add_argument("--accum", type=int, default=8); ap.add_argument("--val_every", type=int, default=200)
ap.add_argument("--skip", default="", help="finished jobs: train28k train4k_p1 train4k eval transfer")
ap.add_argument("--load_h", type=float, default=0.06); ap.add_argument("--stop_grace_h", type=float, default=0.25)
ap.add_argument("--margin_h", type=float, default=0.75); ap.add_argument("--price", type=float, default=0.72)
ap.add_argument("--out")
args = ap.parse_args()
WEIGHT_L2_LIMIT = 0.5
NQ = {"OCRBench": 1000, "AI2D": 1544, "MMStar": 1500, "POPE": 1800, "ChartQA": 1250, "TextVQA": 1667}   # run 2's strided subsets


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


ok = True


def bad(msg):
    global ok
    ok = False; print("FAIL:", msg, flush=True)


REAL_PLATEAU = {"rel": 0.005, "patience": 4, "halvings": 3, "rel_arm_selftest": {}}


def assert_real_plateau(sm, where):
    got = sm.get("plateau")
    assert got == REAL_PLATEAU, f"{where}: plateau settings {got} are not the rule's {REAL_PLATEAU} (self-test settings?)"


if args.cmd == "select":
    import torch
    sm = json.load(open(os.path.join(args.dir, "summary.json")))
    if not args.allow_test_plateau: assert_real_plateau(sm, args.dir)
    vl = [r for r in jl(os.path.join(args.dir, "val_log.jsonl")) if r.get("kind") == "point"]
    steps = [r["step"] for r in vl]
    assert steps == sm["val_steps"], f"continuation validation points {steps} != summary {sm['val_steps']}"
    assert not steps or steps[-1] <= sm["final_step"], (steps[-1], sm["final_step"])
    p1 = json.load(open(os.path.join(args.phase1, "best", "best.json")))
    os.makedirs(os.path.join(args.dir, "best"), exist_ok=True)
    out = {"rule": "lowest finite held-out validation KL over phase one (its best-val checkpoint) and every continuation point; "
                   "tie -> earlier step (phase one first); evaluation sets never read",
           "phase1": os.path.abspath(args.phase1), "init_step": sm["init_step"], "final_step": sm["final_step"],
           "end_reason": sm["end_reason"], "arms": {}}
    for spec, pa in sm["per_arm"].items():
        cand = []
        b1 = p1["arms"].get(spec)
        if b1 and fin(b1.get("val_kl")):
            cand.append((b1["val_kl"], b1["step"], 1))
        cand += [(r["val_kl"][spec], r["step"], 2) for r in vl if spec in r["val_kl"] and fin(r["val_kl"][spec])]
        assert cand, f"{spec}: no finite validation KL in either phase"
        v, s, ph = min(cand)
        nm = spec.replace(":", "_")
        src = os.path.join(args.phase1, "best", f"{nm}_best.pt") if ph == 1 else os.path.join(args.dir, f"{nm}_step{s:05d}.pt")
        ck = torch.load(src, map_location="cpu", weights_only=False)
        assert ck["spec"] == spec and ck["step"] == s and abs(ck["val_kl"] - v) < 1e-9, (src, ck["spec"], ck["step"], ck["val_kl"], v)
        dst = os.path.join(args.dir, "best", f"{nm}_best.pt")
        shutil.copyfile(src, dst)
        div = pa["stop_reason"] == "diverged" or bool(b1 and b1.get("diverged"))
        out["arms"][spec] = {"step": s, "val_kl": v, "phase": ph, "source": os.path.abspath(src), "file": dst, "sha256": sha_file(dst),
                             "status": pa["status"], "converged": pa["status"] == "CONVERGED", "stop_reason": pa["stop_reason"],
                             "stop_step": pa["stop_step"], "halvings": pa["halvings"], "halve_steps": pa["halve_steps"],
                             "passes_seen": pa["passes_seen"], "last_four_val_kl": pa["last_four_val_kl"],
                             "phase1_best": b1 and {"step": b1["step"], "val_kl": b1["val_kl"]}, "diverged": div,
                             "diverged_step": pa.get("diverged_step") or (b1 or {}).get("diverged_step")}
        print(f"{spec}: best {v:.6f} at step {s} (phase {ph}); {pa['status']}, stop {pa['stop_step']}, halvings {pa['halvings']}")
    json.dump(out, open(os.path.join(args.dir, "best", "best.json"), "w"), indent=1)

elif args.cmd == "resume_check":
    import torch
    ta, tb = jl(os.path.join(args.a, "train_log.jsonl")), jl(os.path.join(args.b, "train_log.jsonl"))
    va = [r for r in jl(os.path.join(args.a, "val_log.jsonl")) if r.get("kind") == "point"]
    vb = [r for r in jl(os.path.join(args.b, "val_log.jsonl")) if r.get("kind") == "point"]
    sa_, sb_ = json.load(open(os.path.join(args.a, "summary.json"))), json.load(open(os.path.join(args.b, "summary.json")))
    key = lambda r: (r["step"], r["samples"], r["pass"], r["pos"], tuple(r["idx"]))
    print(f"steps: interrupted+resumed {[r['step'] for r in ta]}; reference {[r['step'] for r in tb]}")
    S0 = sa_["init_step"]
    if [r["step"] for r in ta] != list(range(S0 + 1, S0 + 1 + len(ta))) or len(ta) != len(tb): bad("optimiser steps differ, repeat or skip")
    if [key(r) for r in ta] != [key(r) for r in tb]: bad("rows per step (samples / pass / position / idx) differ")
    for x, y in zip(ta, tb):
        if set(x["lr"]) != set(y["lr"]) or any(abs(x["lr"][k] - y["lr"][k]) > 1e-12 for k in y["lr"]): bad(f"lr differs at step {x['step']}"); break
    for x, y in zip(ta, tb):
        if set(x["kl"]) != set(y["kl"]): bad(f"training arms differ at step {x['step']}"); break
    if [r["step"] for r in va] != [r["step"] for r in vb]: bad("validation steps differ")
    DEC = ("lr", "halvings", "halve_steps", "stopped", "stop_reason", "stop_step", "bad")
    for x, y in zip(va, vb):
        if x["events"] != y["events"]: bad(f"plateau events differ at step {x['step']}: {x['events']} vs {y['events']}")
        for s_ in y["plateau"]:
            if any(x["plateau"][s_][k] != y["plateau"][s_][k] for k in DEC): bad(f"plateau state of {s_} differs at step {x['step']}")
    for nm, sm in (("A", sa_), ("B", sb_)):
        if not sm["init_from"].get("state_hash_ok"): bad(f"run {nm}: no phase-one state hash evidence")
    rf = sa_.get("resumed_from", [])
    print(f"resumed_from: {rf}")
    if not rf: bad("run A did not resume")
    elif not all(e.get("state_hash_ok") is True for e in rf): bad("no 'resume state hash OK' evidence for every resume")
    if sa_["per_arm"] and {k: v["stop_step"] for k, v in sa_["per_arm"].items()} != {k: v["stop_step"] for k, v in sb_["per_arm"].items()}:
        bad("stop steps differ")
    for nm, rows, fld in (("A train", ta, "kl"), ("B train", tb, "kl"), ("A val", va, "val_kl"), ("B val", vb, "val_kl")):
        if not all(fin(v) for r in rows for v in r[fld].values()): bad(f"non-finite KL in {nm}")
    r0 = rf[0]["step"] if rf else 0
    dk = [(x["step"], max([abs(x["kl"][s] - y["kl"][s]) for s in y["kl"]] + [0.0])) for x, y in zip(ta, tb)]
    dv = [(x["step"], max([abs(x["val_kl"][s] - y["val_kl"][s]) for s in y["val_kl"]] + [0.0])) for x, y in zip(va, vb)]
    pre = max([d for s, d in dk + dv if s <= r0] + [0.0]); post = max([d for s, d in dk + dv if s > r0] + [0.0])
    print("training KL |A - B| per step: " + ", ".join(f"{s}{'*' if s > r0 else ''} {d:.2e}" for s, d in dk) + f" (* = after the resume at step {r0})")
    print(f"largest KL difference before the interruption {pre:.3e}, after it {post:.3e} (information; soft guard)")
    if post > 5 * pre and post > 0.2: bad("KL differences after the resume are far larger than before it (soft guard)")
    ini = torch.load(args.init, map_location="cpu", weights_only=False)
    W0 = {x["spec"]: x["state_dict"] for x in ini["arms"]}
    for pa in sorted(glob.glob(os.path.join(args.a, "*_final.pt"))):
        name = os.path.basename(pa)
        A = torch.load(pa, map_location="cpu", weights_only=False); B = torch.load(os.path.join(args.b, name), map_location="cpu", weights_only=False)
        a_, b_, w0 = A["state_dict"], B["state_dict"], W0[A["spec"]]
        if A["step"] != B["step"]: bad(f"{name}: final step {A['step']} vs {B['step']}")
        if not all(torch.isfinite(X[k]).all() for X in (a_, b_) for k in b_): bad(f"{name}: non-finite weights"); continue
        l2 = lambda X, Y: math.sqrt(sum(float((X[k].float() - Y[k].float()).pow(2).sum()) for k in b_))
        d, moved = l2(a_, b_), l2(b_, w0)
        r = d / moved if moved > 0 else (0.0 if d == 0 else float("inf"))
        print(f"{name}: ||w_resumed - w_reference||_2 / ||w_reference - w_phase_one||_2 = {r:.4f} (limit {WEIGHT_L2_LIMIT})")
        if not r <= WEIGHT_L2_LIMIT: bad(f"{name}: resumed weights differ from the reference by more than {WEIGHT_L2_LIMIT} x the movement")
    print("RESUME CHECK PASSED" if ok else "RESUME CHECK FAILED")
    sys.exit(0 if ok else 1)

elif args.cmd == "selftest_check":
    sm = json.load(open(os.path.join(args.a, "summary.json")))
    plan = json.load(open(os.path.join(args.a, "plan.json")))
    tl = jl(os.path.join(args.a, "train_log.jsonl"))
    vall = jl(os.path.join(args.a, "val_log.jsonl"))
    vl = [r for r in vall if r.get("kind") == "point"]
    S0, final, nps, U = sm["init_step"], sm["final_step"], plan["rows_per_pass"], plan["usable_rows"]
    forced = [s for s in args.forced.split(",") if s]
    pa = sm["per_arm"]
    if not sm["init_from"].get("state_hash_ok"): bad("phase-one load: no state hash evidence")
    rf = sm.get("resumed_from", [])
    if not rf or not all(e.get("state_hash_ok") for e in rf): bad("no verified resume")
    elif not (rf[0]["pass"] >= 2 and 0 < rf[0]["pos"] < nps): bad(f"the resume is not inside a continuation pass: {rf[0]}")
    else: print(f"resume inside continuation pass {rf[0]['pass']} at position {rf[0]['pos']} of {nps} (permutation seed {rf[0]['perm_seed']}), hash OK")
    cs = sm["checks"].get("continuation_start", {})
    if not cs.get("applied") or cs.get("max_rel_diff") is None or cs["max_rel_diff"] > cs["tol"]: bad(f"continuation-start check not applied / failed: {cs}")
    for s in forced:
        p = pa[s]
        if not (p["halvings"] == args.halvings and p["stop_reason"] == "converged" and p["stop_step"] < final):
            bad(f"forced arm {s}: halvings {p['halvings']}, reason {p['stop_reason']}, stop {p['stop_step']} (final {final})")
        after = [r["step"] for r in tl if r["step"] > p["stop_step"] and s in r["kl"]]
        if after: bad(f"{s} trained after its stop at {p['stop_step']}: steps {after[:5]}")
        vafter = [r["step"] for r in vl if r["step"] > p["stop_step"] and s in r["val_kl"]]
        if vafter: bad(f"{s} validated after its stop: {vafter}")
        if len(p["halve_steps"]) != args.halvings: bad(f"{s}: halve steps {p['halve_steps']}")
    others = [s for s in pa if s not in forced]
    cont = [s for s in others if pa[s]["stop_reason"] == "cap" and pa[s]["stop_step"] == final]
    if not cont: bad("no other arm continued to the cap")
    for s in cont:
        missing = [r["step"] for r in tl if s not in r["kl"]]
        if missing: bad(f"{s} missing from training steps {missing[:5]}")
    # the validation point forced at the cap off the grid: logged and checkpointed, plateau rule NOT applied
    ve = plan["val_every"]
    offg = [r for r in vl if (r["step"] - S0) % ve != 0]
    if not offg: bad("no off-grid validation point at the cap (the self-test cap must be off the grid)")
    for r in offg:
        prev = [x for x in vl if x["step"] < r["step"]]
        if r.get("rule_applied") is not False or r.get("events") or not prev or r["plateau"] != prev[-1]["plateau"]:
            bad(f"off-grid point {r['step']} changed the plateau state or applied the rule")
        missing = [s for s in r["val_kl"] if not os.path.exists(os.path.join(args.a, f"{s.replace(':', '_')}_step{r['step']:05d}.pt"))]
        if missing: bad(f"off-grid point {r['step']}: no checkpoint for {missing}")
    if offg: print(f"off-grid cap point(s) {[r['step'] for r in offg]}: logged and checkpointed, rule not applied (forced by {offg[-1].get('forced_by')})")
    print(f"forced arms {forced}: " + "; ".join(f"{s} halved at {pa[s]['halve_steps']}, stopped at {pa[s]['stop_step']}" for s in forced)
          + f"; continued to the cap ({final}): {cont}")
    # learning rate: ramp, then cont_lr / 2^(halvings so far)
    lr_from, lr_to, ramp = sm["lr_from"], sm["cont_lr"], sm["cont_ramp"]
    for s in pa:
        hs = pa[s]["halve_steps"]
        for r in tl:
            if s not in r["lr"]: continue
            j = r["step"] - 1 - S0
            target = lr_to / 2 ** sum(1 for h in hs if h < r["step"])
            want = target if ramp <= 0 or j >= ramp else lr_from + (target - lr_from) * (j + 1) / ramp
            if abs(r["lr"][s] - want) > 1e-12 * max(1.0, want) + 1e-15:
                bad(f"{s}: lr {r['lr'][s]} at step {r['step']}, expected {want}"); break
    # passes: exact row order, no repeat or skip within a pass
    usable = plan["usable_idx"]
    by_pass = {}
    for r in tl: by_pass.setdefault(r["pass"], []).extend(r["idx"])
    for p, got in sorted(by_pass.items()):
        want = [usable[i] for i in pass_order(p, U)][:nps]
        if got != want[:len(got)]: bad(f"pass {p}: rows differ from random.Random({p}) order")
        if len(set(got)) != len(got): bad(f"pass {p}: a row is repeated")
        if p < max(by_pass) and len(got) != nps: bad(f"pass {p}: {len(got)} rows consumed, expected {nps}")
    print(f"passes {sorted(by_pass)}: rows per pass {[len(v) for _, v in sorted(by_pass.items())]} (rows per pass {nps}); order = random.Random(pass)")
    if len(by_pass) < 2: bad("fewer than two continuation passes")
    if args.c:
        sc = json.load(open(os.path.join(args.c, "summary.json")))
        s1 = json.load(open(os.path.join(args.c_p1, "summary.json")))
        tlc = jl(os.path.join(args.c, "train_log.jsonl"))
        n = s1["train_rows_listed"]
        if str(s1.get("schedule", "")).startswith("plateau") or s1["steps"] != s1["train_usable"] // s1["accum"]: bad("4k phase one is not one cosine pass")
        if sc["train_rows_listed"] != n: bad(f"4k continuation uses {sc['train_rows_listed']} rows, phase one {n}")
        if os.path.realpath(sc["init_from"]["path"]) != os.path.realpath(os.path.join(args.c_p1, "resume.pt")): bad("4k continuation not started from its phase one")
        if not sc["init_from"].get("state_hash_ok"): bad("4k continuation: no phase-one hash evidence")
        want_cap = int(args.c_full_epochs * sc["steps_per_pass_full_train"]) if args.c_full_epochs is not None else None
        if sc["cap_kind"] != "step cap" or (want_cap is not None and sc["cap"] != want_cap): bad(f"4k cap {sc['cap']} ({sc['cap_kind']}), expected {want_cap}")
        if sc["end_reason"] not in ("step cap", "all arms stopped"): bad(f"4k end reason {sc['end_reason']}")
        if max(r["pass"] for r in tlc) < 3: bad("4k continuation did not reach a second continuation pass")
        print(f"4k two-phase mode: phase one {s1['steps']} cosine steps on {n} rows; continuation cap {sc['cap']} = int({args.c_full_epochs} x "
              f"{sc['steps_per_pass_full_train']}) steps, end '{sc['end_reason']}', passes {sorted({r['pass'] for r in tlc})}")
    print("SELFTEST CHECK PASSED" if ok else "SELFTEST CHECK FAILED")
    sys.exit(0 if ok else 1)

elif args.cmd == "stage_r3":
    import torch
    from merger.refiner import build_refiner
    from merger.resume_hash import state_hash
    out = args.out
    REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    r3dirs = [d for d in (args.ckdir, args.resdir, os.path.join(REPO, "outputs", "ckpt_refiner3"), os.path.join(REPO, "outputs", "results", "refiner_run3"),
                          "/workspace/ckpt_r3", "/workspace/results_r3") if d]
    ro = os.path.realpath(out)
    for d in r3dirs:
        rd = os.path.realpath(d)
        assert not (ro == rd or ro.startswith(rd + os.sep)), f"--out {out} is inside run 3's folder {d} (read only)"
    os.makedirs(os.path.join(out, "best"), exist_ok=True)
    pick = lambda name: next((os.path.join(d, name) for d in (args.ckdir, args.resdir) if d and os.path.exists(os.path.join(d, name))), None)
    for name in ("resume.pt", "train_log.jsonl", "val_log.jsonl"):
        shutil.copyfile(os.path.join(args.ckdir, name), os.path.join(out, name))
    for name in ("summary.json", os.path.join("best", "best.json")):
        cands = [os.path.join(d, name) for d in (args.ckdir, args.resdir) if d and os.path.exists(os.path.join(d, name))]
        assert cands, f"{name} not found"
        assert len({sha_file(c) for c in cands}) == 1, f"{name} differs between {cands}"
        shutil.copyfile(cands[0], os.path.join(out, name))
    sm = json.load(open(os.path.join(out, "summary.json"))); bj = json.load(open(os.path.join(out, "best", "best.json")))
    for spec, v in bj["arms"].items():
        nm = spec.replace(":", "_")
        src = os.path.join(args.ckdir, "best", f"{nm}_best.pt")
        if not os.path.exists(src): src = os.path.join(args.ckdir, f"{nm}_step{v['step']:05d}.pt")
        ck = torch.load(src, map_location="cpu", weights_only=False)
        assert ck["spec"] == spec and ck["step"] == v["step"] and abs(ck["val_kl"] - v["val_kl"]) < 1e-9, (src, ck["step"], v)
        shutil.copyfile(src, os.path.join(out, "best", f"{nm}_best.pt"))
    st = torch.load(os.path.join(out, "resume.pt"), map_location="cpu", weights_only=False)
    assert st["step"] == sm["steps"] and st["n_used"] == sm["train_scheduled"] == st["fingerprint"]["n_sched"], "resume.pt is not the end of the pass"
    arms, lrs = [], {}
    for x in st["arms"]:
        m = build_refiner(x["spec"].split(":")[0]); m.load_state_dict(x["state_dict"])
        o_ = torch.optim.AdamW(list(m.parameters()), lr=1e-3, weight_decay=0.0, betas=(0.9, 0.98)); o_.load_state_dict(x["opt"])
        arms.append({"spec": x["spec"], "m": m, "opt": o_}); lrs[x["spec"]] = o_.param_groups[0]["lr"]
    got = state_hash(arms, st["n_used"], st["step"])
    assert got == st["state_sha256"], f"state hash mismatch {got} vs {st['state_sha256']}"
    names = ["resume.pt", "train_log.jsonl", "val_log.jsonl", "summary.json", "best/best.json"] + sorted(
        f"best/{os.path.basename(p)}" for p in glob.glob(os.path.join(out, "best", "*_best.pt")))
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for nm in names: f.write(f"{sha_file(os.path.join(out, nm))}  {nm}\n")
    print(f"staged {len(names)} files in {out}: step {st['step']}, rows {st['n_used']}, state hash OK ({got[:16]}), final lr {lrs}, "
          f"fingerprint {json.dumps({k: st['fingerprint'][k] for k in ('rung', 'teacher', 'arms', 'train_sha256', 'val_sha256', 'max_train', 'val_n')})}")

else:   # project
    import traceback

    def nlines(p):
        return sum(1 for l in open(p) if l.strip()) if os.path.exists(p) else 0

    def timing(p):   # identical to scripts/90's
        ev = jl(p)
        out = {}
        for ds in dict.fromkeys(e["ds"] for e in ev):
            mine = [e for e in ev if e["ds"] == ds]
            i0 = max(i for i, e in enumerate(mine) if e["event"] == "start")
            st, q = mine[i0]["t"], [e["t"] for e in mine[i0 + 1:] if e["event"] == "q"]
            assert len(q) >= 5, f"too few timed questions for {ds} in {p} (last run)"
            out[ds] = ((q[-1] - q[0]) / (len(q) - 1), q[0] - st, len(q))
        return out

    def rj(path):
        return json.load(open(path)) if path and os.path.exists(path) else None

    def project():
        now = args.now or time.time()
        deadline = float(open(args.deadline).read().split()[0]); billed = float(open(args.billed_start).read().split()[0])
        skip = set(args.skip.split())
        R, T = args.rung, 4 * args.rung
        rep = json.load(open(os.path.join(args.split, "split_report.json")))
        pre = json.load(open(args.preflight))
        long_tr = pre["long_answers"]["train"]
        train_idx = [json.loads(l)["idx"] for l in open(os.path.join(args.split, "train.jsonl"))] if os.path.exists(os.path.join(args.split, "train.jsonl")) else None
        base = set(train_idx[:args.n_base]) if train_idx else set(range(args.n_base))
        U28 = rep["train_rows"] - len(long_tr); S28 = U28 // args.accum
        U4 = args.n_base - sum(1 for i in long_tr if i in base); S4 = U4 // args.accum
        CAPS = int(args.cap_passes * S28)
        d = json.load(open(os.path.join(args.dry, "summary.json")))
        sps = d["samples_per_s"]
        f = rep["val_rows"] / max(d["val_used"], 1)
        first, cached = d["val_pass_first_s"] * f, (d["val_pass_cached_mean_s"] or d["val_pass_first_s"]) * f
        cache_full = d.get("teacher_cache_gb_full_val_estimate", d["teacher_cache_gb"] * f); cap_gb = d.get("teacher_cache_cap_gb", 6.0)
        if cache_full > cap_gb: cached += (1 - cap_gb / cache_full) * (first - cached)
        src = f"dry cosine run ({d['samples_used']} rows, {d['val_used']} held-out rows scaled to {rep['val_rows']})"
        dc = rj(os.path.join(args.dry_cont, "summary.json")) if args.dry_cont else None
        if dc and dc.get("val_rows_listed") == rep["val_rows"] and dc.get("val_pass_start_s") and dc.get("val_pass_cached_mean_s"):
            first, cached = dc["val_pass_start_s"], dc["val_pass_cached_mean_s"]; src = "dry 28k continuation (full held-out set)"
        lines = [f"rung {R}: training {sps} samples/s (six arms, dry run); validation pass (all {rep['val_rows']} held-out rows, from the {src}): "
                 f"uncached {first:.0f} s, cached {cached:.0f} s; teacher cache {cache_full:.2f} GB (cap {cap_gb} GB)",
                 f"  28k file: {U28} usable rows -> {S28} steps per pass; continuation cap CAP_PASSES {args.cap_passes} = {CAPS} steps; "
                 f"4k: {U4} usable rows -> {S4} steps per pass (phase one), continuation cap {CAPS} steps (= the 28k cap)"]

        def cont_h(done, steps, fresh):
            """hours for the rest of a continuation of `steps` steps of which `done` are done."""
            rem = max(0, steps - done)
            tr = rem * args.accum / sps / 3600
            va = (first + math.ceil(rem / args.val_every) * cached) if fresh else ((first - cached) + math.ceil(rem / args.val_every) * cached)
            return tr, (va / 3600 if rem > 0 or fresh else 0.0)

        need = {"worst": {}, "typical": {}}
        jobs = 0
        parts = ["28k", "4k"] if args.part == "both" else [args.part]
        for case in ("worst", "typical"):
            cap = CAPS if case == "worst" else min(CAPS, int(args.typical_passes * S28))
            if "28k" in parts and "train28k" not in skip:
                r = rj(os.path.join(args.ck or "", "28k", f"rung{R}_t{T}", "resume.json"))
                done = (r["step"] - r["init_step"]) if r else 0
                tr, va = cont_h(done, cap, r is None)
                need[case]["28k continuation"] = tr + va
                if case == "worst": jobs += 1
            if "4k" in parts:
                if "train4k_p1" not in skip:
                    r = rj(os.path.join(args.ck or "", "4k_p1", f"rung{R}_t{T}", "resume.json"))
                    fr = min(1.0, (r["n_used"] / max(r["n_sched"], 1)) if r else 0.0)
                    k = max(1, round(S4 / args.val_every))
                    va = 0.0 if fr >= 1 else ((first + k * cached) if not r else ((first - cached) + (1 - fr) * k * cached))
                    need[case]["4k phase one"] = (1 - fr) * S4 * args.accum / sps / 3600 + va / 3600
                    if case == "worst": jobs += fr < 1
                if "train4k" not in skip:
                    r = rj(os.path.join(args.ck or "", "4k", f"rung{R}_t{T}", "resume.json"))
                    done = (r["step"] - r["init_step"]) if r else 0
                    tr, va = cont_h(done, cap, r is None)
                    need[case]["4k continuation"] = tr + va
                    if case == "worst": jobs += 1
            tim = dict(spec.split("=", 1) for spec in args.eval_logs)
            if "eval" not in skip:
                tm = timing(tim["main"])
                h = 0.0
                for ds in ("InfographicVQA", "DocVQA"):
                    left = max(0, 2000 - nlines(os.path.join(args.res or "", "eval", f"rung{R}", f"preds_{ds}.jsonl")))
                    h += (left * tm[ds][0] + tm[ds][1]) / 3600
                need[case]["main evaluation (19 rows)"] = h
                if case == "worst": jobs += 1
            if "transfer" not in skip and args.transfer_sets.split():
                tt = timing(tim["transfer"])
                mr = sum(v[0] for v in tt.values()) / len(tt); ms = sum(v[1] for v in tt.values()) / len(tt)
                h = 0.0
                for ds in args.transfer_sets.split():
                    left = max(0, NQ[ds] - nlines(os.path.join(args.res or "", "transfer", f"rung{R}", f"preds_{ds}.jsonl")))
                    rate, start, _ = tt.get(ds, (mr, ms, 0))
                    h += (left * rate + start) / 3600
                need[case]["transfer evaluation (13 rows)"] = h
                if case == "worst": jobs += 1
        over = jobs * args.load_h + 0.05 + args.stop_grace_h + args.margin_h
        # reserve kept by the trainer's time guard: everything after training (select, main evaluation, transfer, their model
        # loads, summary, stop grace, margin)
        ev_keys = [k for k in need["worst"] if k.startswith(("main evaluation", "transfer evaluation"))]
        reserve = sum(need["worst"][k] for k in ev_keys) + len(ev_keys) * args.load_h + 0.02 + 0.05 + args.stop_grace_h + args.margin_h
        avail, spent = (deadline - now) / 3600, (now - billed) / 3600
        tot = {c: sum(v.values()) + over for c, v in need.items()}
        for c in ("worst", "typical"):
            lines.append(f"  {c} case ({'every arm to the cap' if c == 'worst' else f'each continuation stops after {args.typical_passes:g} passes of steps'}): "
                         + ", ".join(f"{k} {v:.2f} h" for k, v in need[c].items()) + f" + overhead {over:.2f} h = {tot[c]:.2f} h "
                         f"-> projected total ~ ${(spent + tot[c]) * args.price:.2f}")
        lines.append(f"time-guard reserve after training (select, evaluation, transfer, loads, summary, stop grace, margin): {reserve:.2f} h")
        lines.append(f"pod time used so far ~ {spent:.2f} h ~ ${spent * args.price:.2f}; time left before the hard stop {avail:.2f} h (deadline "
                     f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(deadline))}, cost at the deadline ${(deadline - billed) / 3600 * args.price:.2f})")
        fits = tot["worst"] <= avail
        lines.append("WORST CASE " + (f"FITS (margin {avail - tot['worst']:.2f} h)" if fits else f"OVER by {tot['worst'] - avail:.2f} h")
                     + f"; typical case {'fits' if tot['typical'] <= avail else 'is also over'}. Stopped arms make later passes cheaper (not counted).")
        print("\n".join(lines))
        if args.out:
            json.dump({"lines": lines, "need": need, "total_h": tot, "available_h": avail, "spent_h": spent, "fits_worst": fits, "now": now,
                       "deadline": deadline, "reserve_h": reserve, "steps_per_pass_28k": S28, "steps_per_pass_4k": S4, "cap_steps": CAPS}, open(args.out, "w"), indent=1)
        return fits

    try:
        fits = project()
    except Exception:
        print("PROJECTION ERROR (not a cost verdict):\n" + traceback.format_exc(), flush=True)
        sys.exit(3)
    sys.exit(0 if fits else 1)
