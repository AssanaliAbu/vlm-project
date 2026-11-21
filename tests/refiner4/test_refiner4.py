"""Refiner run 4 CPU tests (2026-11-21; no GPU, no Gemma: tests/refiner4/fake_gemma.py stands in for the model).

  1. plateau state machine on synthetic validation sequences (improving; plateau -> halving -> recovery; plateau -> stop at
     lr / 8; non-finite; threshold edge), pass order, cursor, ramp, best-so-far initialisation;
  2. state_hash_ext covers the plateau state, per-arm lr, stopped flags, cursor fields;
  3. end to end through scripts/89 with the fake model: cosine phase one, continuation with forced halvings and stops,
     interrupted inside a continuation pass and resumed (hash), uninterrupted reference -> scripts/95 resume_check and
     selftest_check (passes: no row repeated or skipped, exact random.Random(pass) order); 4k two-phase mode with the
     full-file step cap; select over both phases; refusal on a tampered resume.pt and on a fingerprint mismatch; an arm
     diverging (NaN weights in the phase-one state) stops while the others continue; the cosine path still runs;
  4. projection arithmetic (worst / typical) against a hand computation;
  5. summary on synthetic prediction files (DATA HELPS true / false, missing rows, not-converged note);
  6. figure rendering (PYTHONNOUSERSITE=1 matplotlib), watcher launch-state parsing, py_compile / bash -n.
Usage: python3 tests/refiner4/test_refiner4.py [WORKDIR]
"""
import glob, hashlib, json, math, os, py_compile, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src")); sys.path.insert(0, HERE)
from merger.plateau import Plateau, cursor, init_best, pass_order, ramp_lr  # noqa: E402
import make_synth  # noqa: E402

W = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="r4test_")
ARMS = "conv:0 conv:1 conv:2 attn:0 attn:1 attn:2".split()
RT = "rung140_t560"
N_OK = 0


def check(cond, msg):
    global N_OK
    assert cond, msg
    N_OK += 1


def run(cmd, expect=0, env=None):
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env)
    if p.returncode != expect:
        print(p.stdout[-4000:], p.stderr[-4000:])
        raise AssertionError(f"exit {p.returncode} != {expect}: {' '.join(cmd)}")
    return p.stdout + p.stderr


# ---------------------------------------------------------------- 1. state machine
def test_plateau():
    p = Plateau(3e-4, best=1.0, best_step=0)
    for i, v in enumerate([0.9, 0.8, 0.7]): check(p.update(v, 200 * (i + 1)) == "improved", "improving")
    check(p.best == 0.7 and p.bad == 0 and p.lr == 3e-4, "improving state")
    # threshold edge: exactly (1 - 0.005) x best is NOT an improvement; just below is
    q = Plateau(1e-3, best=1.0, best_step=0)
    check(q.update(0.995, 1) == "no_improve" and q.update(0.99499, 2) == "improved", "threshold edge")
    # plateau -> halving -> recovery
    p = Plateau(3e-4, best=1.0, best_step=0)
    ev = [p.update(v, s) for s, v in zip(range(1, 5), [0.999, 1.0, 0.998, 0.997])]
    check(ev == ["no_improve"] * 3 + ["halved"] and p.lr == 1.5e-4 and p.halvings == 1 and p.bad == 0, f"first halving {ev}")
    check(p.update(0.9, 5) == "improved" and p.bad == 0 and p.halvings == 1 and p.lr == 1.5e-4, "recovery keeps the halved lr")
    # plateau -> stop after the third halving's patience
    p = Plateau(3e-4, best=1.0, best_step=0)
    evs = [p.update(1.0, s) for s in range(1, 17)]
    check(evs.count("halved") == 3 and evs[-1] == "stopped" and evs[:-1].count("stopped") == 0, f"stop sequence {evs}")
    check(p.stopped and p.stop_reason == "converged" and p.stop_step == 16 and abs(p.lr - 3.75e-5) < 1e-18 and p.halve_steps == [4, 8, 12], "stop state")
    try:
        p.update(0.5, 17); check(False, "update after stop must fail")
    except AssertionError as e:
        check("stopped" in str(e), "update after stop refused")
    # an improvement between halvings resets the counter only
    p = Plateau(3e-4, best=1.0, best_step=0)
    seq = [1.0] * 4 + [1.0] * 3 + [0.5] + [0.5] * 4 + [0.5] * 4 + [0.5] * 4
    evs = [p.update(v, s) for s, v in enumerate(seq, 1)]
    check(evs.count("halved") == 3 and evs[-1] == "stopped" and p.stop_step == len(seq), f"interleaved {evs}")
    # non-finite
    for bad in (float("nan"), float("inf"), None):
        p = Plateau(3e-4, best=1.0, best_step=0)
        check(p.update(bad, 7) == "diverged" and p.stopped and p.stop_reason == "diverged" and p.stop_step == 7, f"non-finite {bad}")
    # state round trip
    p = Plateau(3e-4, best=1.0, best_step=0); [p.update(1.0, s) for s in range(1, 6)]
    q = Plateau(1.0).load(json.loads(json.dumps(p.state())))
    check(q.state() == p.state(), "state round trip")
    # best so far from a history (non-finite ignored, tie -> earlier)
    h = [{"step": 0, "val_kl": {"a": 2.0}}, {"step": 5, "val_kl": {"a": float("nan")}}, {"step": 9, "val_kl": {"a": 1.0}}, {"step": 12, "val_kl": {"a": 1.0}}]
    check(init_best(h, "a") == (1.0, 9) and init_best(h, "b") == (None, None), "init_best")
    # pass order / cursor / ramp
    check(pass_order(1, 10) == list(range(10)) and pass_order(2, 10) == pass_order(2, 10) != pass_order(3, 10), "pass order")
    check(sorted(pass_order(5, 101)) == list(range(101)), "permutation")
    check(cursor(0, 24) == (2, 0, 2) and cursor(23, 24) == (2, 23, 2) and cursor(24, 24) == (3, 0, 3) and cursor(50, 24) == (4, 2, 4), "cursor")
    check(abs(ramp_lr(0, 1e-4, 3e-4, 50) - (1e-4 + 2e-4 / 50)) < 1e-18 and ramp_lr(49, 1e-4, 3e-4, 50) == 3e-4 and ramp_lr(60, 1e-4, 1.5e-4, 50) == 1.5e-4
          and ramp_lr(0, 1e-4, 3e-4, 0) == 3e-4, "ramp")


# ---------------------------------------------------------------- 2. hash
def test_hash():
    import torch
    from merger.refiner import build_refiner
    from merger.resume_hash import state_hash, state_hash_ext
    torch.manual_seed(0)
    m = build_refiner("conv"); opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    arms = [{"spec": "conv:0", "m": m, "opt": opt}]
    p = Plateau(3e-4, best=1.0, best_step=0)
    ex = lambda pl, **k: dict({"plateau": {"conv:0": pl.state()}, "opt_steps": {"conv:0": 3}, "pass": 2, "pos": 8, "perm_seed": 2, "diverged": {}}, **k)
    h0 = state_hash_ext(arms, 10, 3, ex(p))
    check(h0 == state_hash_ext(arms, 10, 3, ex(Plateau(1.0).load(json.loads(json.dumps(p.state()))))), "hash stable through JSON")
    q = Plateau(1.0).load(p.state()); q.lr = 1.5e-4
    check(state_hash_ext(arms, 10, 3, ex(q)) != h0, "lr change caught")
    q = Plateau(1.0).load(p.state()); q.bad = 1
    check(state_hash_ext(arms, 10, 3, ex(q)) != h0, "counter change caught")
    q = Plateau(1.0).load(p.state()); q.stopped = True
    check(state_hash_ext(arms, 10, 3, ex(q)) != h0, "stopped flag caught")
    check(state_hash_ext(arms, 10, 3, ex(p, pos=9)) != h0 and state_hash_ext(arms, 10, 3, ex(p, perm_seed=3)) != h0, "cursor fields caught")
    check(state_hash_ext(arms, 11, 3, ex(p)) != h0, "row cursor caught")
    check(state_hash(arms, 10, 3) == state_hash(arms, 10, 3), "run-3 hash unchanged")


# ---------------------------------------------------------------- 3. end to end with the fake model
def t89(*a):
    return [sys.executable, os.path.join(HERE, "fake_gemma.py"), "scripts/89_train_refiners3.py", "--mix", f"{W}/mix", "--split", f"{W}/split",
            "--rung", "140", "--arms", *ARMS, "--chunk", "6", "--val_n", "8", "--val_every", "2", *a]


def tools(*a, expect=0):
    return run([sys.executable, "scripts/95_refiner4_tools.py", *a], expect=expect)


FORCE = ["--schedule", "plateau", "--max_steps", "13", "--cont_ramp", "2", "--plateau_patience", "1", "--plateau_rel", "-1",
         "--plateau_rel_arm", "conv:0=0.99", "attn:0=0.99"]


def test_end_to_end():
    make_synth.build(W)
    run(t89("--max_train", "32", "--check_cache", "1", "--out", f"{W}/p1"))
    p1 = json.load(open(f"{W}/p1/{RT}/summary.json")); S0 = p1["steps"]
    check(S0 == 3, f"phase one steps {S0}")
    init = f"{W}/p1/{RT}/resume.pt"
    sha_before = hashlib.sha256(open(init, "rb").read()).hexdigest()
    run(t89("--max_train", "32", *FORCE, "--init_from", init, "--out", f"{W}/a", "--stop_after_steps", str(S0 + S0 + 2)), expect=3)
    out = run(t89("--max_train", "32", *FORCE, "--init_from", init, "--out", f"{W}/a"))
    check("[resume] resume state hash OK" in out and "pass 3, position 16" in out, "resume inside pass 3")
    run(t89("--max_train", "32", *FORCE, "--init_from", init, "--out", f"{W}/b"))
    check(hashlib.sha256(open(init, "rb").read()).hexdigest() == sha_before, "phase-one file unchanged (read only)")
    o = tools("resume_check", "--a", f"{W}/a/{RT}", "--b", f"{W}/b/{RT}", "--init", init)
    check("RESUME CHECK PASSED" in o, "resume check")
    # 4k two-phase mode
    run(t89("--max_train", "17", "--out", f"{W}/c1"))
    run(t89("--max_train", "17", "--schedule", "plateau", "--init_from", f"{W}/c1/{RT}/resume.pt", "--max_epochs", "0",
            "--step_cap_full_epochs", "2.5", "--out", f"{W}/c2"))
    o = tools("selftest_check", "--a", f"{W}/a/{RT}", "--c", f"{W}/c2/{RT}", "--c_p1", f"{W}/c1/{RT}", "--c_full_epochs", "2.5")
    check("SELFTEST CHECK PASSED" in o, "selftest check")
    sc = json.load(open(f"{W}/c2/{RT}/summary.json"))
    check(sc["cap"] == int(2.5 * 4) and sc["end_reason"] == "step cap" and all(v["status"] == "NOT CONVERGED at cap" for v in sc["per_arm"].values()),
          "4k cap and status")
    # selftest_check must FAIL a run without forced stops (no arm halved / stopped)
    o = tools("selftest_check", "--a", f"{W}/c2/{RT}", expect=1)
    check("SELFTEST CHECK FAILED" in o, "selftest check rejects a run without forced stops")
    # select over both phases
    run([sys.executable, "scripts/90_refiner3_tools.py", "select", "--dir", f"{W}/p1/{RT}"])
    o = tools("select", "--dir", f"{W}/a/{RT}", "--phase1", f"{W}/p1/{RT}", expect=1)
    check("not the rule's" in o, "select refuses self-test plateau settings")
    tools("select", "--dir", f"{W}/a/{RT}", "--phase1", f"{W}/p1/{RT}", "--allow_test_plateau")
    sa_ = json.load(open(f"{W}/a/{RT}/summary.json"))
    vla = [json.loads(l) for l in open(f"{W}/a/{RT}/val_log.jsonl")]
    capp = [r for r in vla if r.get("kind") == "point" and r["step"] == sa_["final_step"]]
    check(sa_["final_step"] == S0 + 13 and capp and capp[0]["rule_applied"] is False and capp[0]["forced_by"] == "cap" and capp[0]["events"] == {},
          "off-grid cap point: rule not applied")
    bj = json.load(open(f"{W}/a/{RT}/best/best.json"))
    sa = json.load(open(f"{W}/a/{RT}/summary.json"))
    vl = [r for r in map(json.loads, open(f"{W}/a/{RT}/val_log.jsonl")) if r.get("kind") == "point"]
    p1b = json.load(open(f"{W}/p1/{RT}/best/best.json"))
    for spec, v in bj["arms"].items():
        cand = [(p1b["arms"][spec]["val_kl"], p1b["arms"][spec]["step"])] + [(r["val_kl"][spec], r["step"]) for r in vl if spec in r["val_kl"]]
        check((v["val_kl"], v["step"]) == min(cand), f"select {spec}")
        check(v["status"] == sa["per_arm"][spec]["status"], "status copied")
    check(bj["arms"]["conv:0"]["status"] == "CONVERGED" and bj["arms"]["conv:1"]["status"] == "NOT CONVERGED at cap", "statuses")
    # staging of a phase-one folder for upload (run 3's on the laptop): files, best checkpoints, hash check, SHA256SUMS
    o = tools("stage_r3", "--ckdir", f"{W}/p1/{RT}", "--out", f"{W}/stage/{RT}")
    check("state hash OK" in o, "stage_r3 hash")
    run(["bash", "-c", f"cd {W}/stage/{RT} && sha256sum -c --quiet SHA256SUMS"])
    check(len(open(f"{W}/stage/{RT}/SHA256SUMS").read().splitlines()) == 11, "stage_r3 lists 11 files")
    # tampered continuation resume.pt: plateau lr changed -> hash mismatch, refused
    import torch
    shutil.copytree(f"{W}/a", f"{W}/t", dirs_exist_ok=True)
    os.remove(f"{W}/t/{RT}/summary.json")
    good = torch.load(f"{W}/t/{RT}/resume.pt", weights_only=False)
    for what, edit in (("plateau lr", lambda st: st["plateau"]["conv:1"].__setitem__("lr", st["plateau"]["conv:1"]["lr"] * 1.0000001)),
                       ("row count", lambda st: st["arms"][2].__setitem__("n", st["arms"][2]["n"] + 1)),
                       ("ramp-start lr", lambda st: st.__setitem__("lr_from", st["lr_from"] * 1.0000001))):
        st = torch.load(f"{W}/t/{RT}/resume.pt.orig", weights_only=False) if os.path.exists(f"{W}/t/{RT}/resume.pt.orig") else good
        if not os.path.exists(f"{W}/t/{RT}/resume.pt.orig"): torch.save(good, f"{W}/t/{RT}/resume.pt.orig")
        edit(st); torch.save(st, f"{W}/t/{RT}/resume.pt")
        o = run(t89("--max_train", "32", *FORCE, "--init_from", init, "--out", f"{W}/t"), expect=1)
        check("resume state hash mismatch" in o, f"tampered resume refused ({what})")
    # stage_r3 refuses an output inside the phase-one folder
    o = tools("stage_r3", "--ckdir", f"{W}/p1/{RT}", "--out", f"{W}/p1/{RT}/stage", expect=1)
    check("read only" in o, "stage_r3 refuses an output inside the phase-one folder")
    # time guard: (i) deadline already too close -> no training step, arms NOT CONVERGED at time cap
    open(f"{W}/deadline_past", "w").write(str(int(__import__("time").time()) + 30))
    run(t89("--max_train", "32", "--schedule", "plateau", "--max_steps", "200", "--init_from", init, "--out", f"{W}/tg0",
            "--deadline_file", f"{W}/deadline_past", "--reserve_s", "0"))
    s0 = json.load(open(f"{W}/tg0/{RT}/summary.json"))
    check(s0["end_reason"] == "time cap" and s0["final_step"] == S0 and all(v["status"] == "NOT CONVERGED at time cap" for v in s0["per_arm"].values())
          and s0["checks"]["time_guard"]["fired_at_step"] == S0, f"time guard before the first step: {s0['end_reason']}")
    # (ii) guard fires during training: a rule-free final point, then evaluation can proceed (select works)
    open(f"{W}/deadline_soon", "w").write(str(int(__import__("time").time()) + 95))
    out = run(t89("--max_train", "32", "--schedule", "plateau", "--max_steps", "400", "--init_from", init, "--out", f"{W}/tg1",
                  "--deadline_file", f"{W}/deadline_soon", "--reserve_s", "0"))
    s1 = json.load(open(f"{W}/tg1/{RT}/summary.json"))
    v1 = [json.loads(l) for l in open(f"{W}/tg1/{RT}/val_log.jsonl")]
    fs = s1["checks"]["time_guard"]["fired_at_step"]
    check("TIME GUARD" in out and s1["end_reason"] == "time cap" and S0 < fs < S0 + 400 and s1["final_step"] == fs
          and any(v["status"] == "NOT CONVERGED at time cap" for v in s1["per_arm"].values())
          and all((v["status"] == "NOT CONVERGED at time cap" and v["stop_step"] == fs and len(v["last_four_val_kl"]) >= 1)
                  or (v["status"] == "CONVERGED" and v["halvings"] == 3 and v["stop_step"] <= fs) for v in s1["per_arm"].values()),
          f"time guard during training (fired at {fs}; arms that met the real plateau rule before it may be CONVERGED)")
    lastp = [r for r in v1 if r.get("kind") == "point"][-1]
    check(lastp["step"] == fs and (lastp.get("rule_applied") is False and lastp.get("forced_by") == "time guard" or (fs - S0) % 2 == 0),
          "time-guard point is rule-free (unless it fell on a grid point)")
    tools("select", "--dir", f"{W}/tg1/{RT}", "--phase1", f"{W}/p1/{RT}")
    check(all(os.path.exists(f"{W}/tg1/{RT}/{s.replace(':', '_')}_final.pt") for s in ARMS), "final checkpoints at the time cap")
    # fingerprint mismatch: other --max_train than the phase one
    o = run(t89("--max_train", "24", *FORCE, "--init_from", init, "--out", f"{W}/f"), expect=1)
    check("another configuration" in o, "fingerprint mismatch refused")
    # out folder = phase-one folder refused
    o = run(t89("--max_train", "32", *FORCE, "--init_from", init, "--out", f"{W}/p1"), expect=1)
    check("read only" in o, "phase-one folder protected")
    # divergence: NaN in one arm's weights in a re-hashed copy of the phase-one state -> that arm stops, others continue
    from merger.refiner import build_refiner
    from merger.resume_hash import state_hash
    st = torch.load(init, weights_only=False)
    arm = next(x for x in st["arms"] if x["spec"] == "conv:2")
    k0 = next(k for k in arm["state_dict"] if arm["state_dict"][k].dtype.is_floating_point)
    arm["state_dict"][k0] = arm["state_dict"][k0].clone(); arm["state_dict"][k0].view(-1)[0] = float("nan")
    arms = []
    for x in st["arms"]:
        m = build_refiner(x["spec"].split(":")[0]); m.load_state_dict(x["state_dict"])
        o_ = torch.optim.AdamW(list(m.parameters()), lr=1e-3, weight_decay=0.0, betas=(0.9, 0.98)); o_.load_state_dict(x["opt"])
        arms.append({"spec": x["spec"], "m": m, "opt": o_})
    st["state_sha256"] = state_hash(arms, st["n_used"], st["step"])
    os.makedirs(f"{W}/nan_p1/{RT}", exist_ok=True); torch.save(st, f"{W}/nan_p1/{RT}/resume.pt")
    run(t89("--max_train", "32", "--schedule", "plateau", "--max_epochs", "2", "--init_from", f"{W}/nan_p1/{RT}/resume.pt", "--out", f"{W}/nan"))
    sn = json.load(open(f"{W}/nan/{RT}/summary.json"))
    tl = [json.loads(l) for l in open(f"{W}/nan/{RT}/train_log.jsonl")]
    check(sn["per_arm"]["conv:2"]["status"] == "DIVERGED" and sn["per_arm"]["conv:2"]["stop_step"] == S0 + 1, f"diverged arm {sn['per_arm']['conv:2']}")
    check(all("conv:2" not in r["lr"] for r in tl) and all("conv:2" not in r["kl"] for r in tl[1:]), "diverged arm took no step")
    check(all(sn["per_arm"][s]["stop_reason"] == "cap" for s in ARMS if s != "conv:2"), "the others continued to the cap")
    check(sn["per_arm"]["conv:2"]["opt_steps"] == S0, "no optimiser step on the non-finite step")


# ---------------------------------------------------------------- 4. projection arithmetic
def test_projection():
    P = f"{W}/proj"; os.makedirs(f"{P}/dry", exist_ok=True); os.makedirs(f"{P}/split", exist_ok=True)
    json.dump({"samples_per_s": 2.0, "val_used": 250, "val_pass_first_s": 10.0, "val_pass_cached_mean_s": 5.0, "teacher_cache_gb": 0.1,
               "teacher_cache_cap_gb": 6.0, "samples_used": 1000}, open(f"{P}/dry/summary.json", "w"))
    json.dump({"train_rows": 1600, "val_rows": 1000}, open(f"{P}/split/split_report.json", "w"))
    json.dump({"long_answers": {"train": [], "val": []}}, open(f"{P}/pre.json", "w"))
    with open(f"{P}/tmain.jsonl", "w") as f:
        for ds in ("InfographicVQA", "DocVQA"):
            f.write(json.dumps({"ds": ds, "event": "start", "t": 0.0}) + "\n")
            for i in range(1, 11): f.write(json.dumps({"ds": ds, "event": "q", "t": float(i)}) + "\n")
    with open(f"{P}/ttr.jsonl", "w") as f:
        for ds in ("OCRBench", "AI2D", "MMStar", "POPE"):
            f.write(json.dumps({"ds": ds, "event": "start", "t": 0.0}) + "\n")
            for i in range(10): f.write(json.dumps({"ds": ds, "event": "q", "t": 1.0 + 0.5 * i}) + "\n")
    now = 1_000_000.0
    open(f"{P}/deadline", "w").write(str(int(now + 5 * 3600))); open(f"{P}/billed", "w").write(str(int(now - 3600)))
    base = ["project", "--rung", "140", "--dry", f"{P}/dry", "--split", f"{P}/split", "--preflight", f"{P}/pre.json", "--ck", f"{P}/ck",
            "--res", f"{P}/res", "--deadline", f"{P}/deadline", "--billed_start", f"{P}/billed", "--now", str(now), "--n_base", "400",
            "--eval_logs", f"main={P}/tmain.jsonl", f"transfer={P}/ttr.jsonl"]
    run([sys.executable, "scripts/95_refiner4_tools.py", *base, "--part", "both", "--cap_passes", "4", "--out", f"{P}/o.json"], expect=1)
    o = json.load(open(f"{P}/o.json"))
    first, cached = 40.0, 20.0
    cont = lambda steps: steps * 8 / 2.0 / 3600 + (first + math.ceil(steps / 200) * cached) / 3600
    p1 = 50 * 8 / 2.0 / 3600 + (first + 1 * cached) / 3600
    ev = (2 * (2000 * 1.0 + 1.0)) / 3600
    tr = (5844 * 0.5 + 4 * 1.0) / 3600
    over = 5 * 0.06 + 0.05 + 0.25 + 0.75
    worst = 2 * cont(800) + p1 + ev + tr + over
    typical = 2 * cont(400) + p1 + ev + tr + over
    check(o["steps_per_pass_28k"] == 200 and o["steps_per_pass_4k"] == 50 and o["cap_steps"] == 800, "projection steps")
    check(abs(o["total_h"]["worst"] - worst) < 1e-9 and abs(o["total_h"]["typical"] - typical) < 1e-9, f"projection totals {o['total_h']} vs {worst}, {typical}")
    check(o["fits_worst"] is False and abs(o["available_h"] - 5.0) < 1e-9 and abs(o["spent_h"] - 1.0) < 1e-9, "projection verdict")
    check(abs(o["reserve_h"] - (ev + tr + 2 * 0.06 + 0.02 + 0.05 + 0.25 + 0.75)) < 1e-9, f"time-guard reserve {o['reserve_h']}")
    # CAP_PASSES as a float: 1.5 passes of 200 steps = 300 steps
    run([sys.executable, "scripts/95_refiner4_tools.py", *base, "--part", "28k", "--cap_passes", "1.5", "--out", f"{P}/o3.json"])
    o3 = json.load(open(f"{P}/o3.json"))
    check(o3["cap_steps"] == 300 and abs(o3["total_h"]["worst"] - (cont(300) + ev + tr + 3 * 0.06 + 0.05 + 0.25 + 0.75)) < 1e-9, "float CAP_PASSES")
    # a 28k continuation half done: only the rest is projected (uncached restart pass counted)
    os.makedirs(f"{P}/ck/28k/{RT}", exist_ok=True)
    json.dump({"step": 3000 + 400, "init_step": 3000, "n_used": 0, "n_sched": 1}, open(f"{P}/ck/28k/{RT}/resume.json", "w"))
    run([sys.executable, "scripts/95_refiner4_tools.py", *base, "--part", "28k", "--cap_passes", "4", "--skip", "eval transfer", "--out", f"{P}/o2.json"])
    o2 = json.load(open(f"{P}/o2.json"))
    w2 = 400 * 8 / 2.0 / 3600 + ((first - cached) + 2 * cached) / 3600 + 1 * 0.06 + 0.05 + 0.25 + 0.75
    check(abs(o2["total_h"]["worst"] - w2) < 1e-9 and o2["fits_worst"] is True, f"projection with progress {o2['total_h']} vs {w2}")


# ---------------------------------------------------------------- 5. summary on synthetic predictions
def test_summary():
    import numpy as np
    for helps in (True, False):
        root = f"{W}/sum_{int(helps)}"
        shutil.rmtree(root, ignore_errors=True)
        for sub, src, p1 in (("28k", f"{W}/a/{RT}", f"{W}/p1/{RT}"), ("4k", f"{W}/c2/{RT}", f"{W}/c1/{RT}")):
            o = f"{root}/train/{sub}/{RT}"; os.makedirs(f"{o}/best", exist_ok=True); os.makedirs(f"{o}/phase1", exist_ok=True)
            for fn in ("summary.json", "train_log.jsonl", "val_log.jsonl", "plan.json"): shutil.copy(f"{src}/{fn}", o)
            if not os.path.exists(f"{src}/best/best.json"):
                run([sys.executable, "scripts/90_refiner3_tools.py", "select", "--dir", p1])
                tools("select", "--dir", src, "--phase1", p1, "--allow_test_plateau")
            shutil.copy(f"{src}/best/best.json", f"{o}/best/")
            for fn in ("summary.json", "train_log.jsonl", "val_log.jsonl"): shutil.copy(f"{p1}/{fn}", f"{o}/phase1/")
            shutil.copy(f"{p1}/best/best.json", f"{o}/phase1/best.json")
        rng = np.random.default_rng(1)
        os.makedirs(f"{root}/eval/rung140", exist_ok=True)
        for ds in ("InfographicVQA", "DocVQA"):
            with open(f"{root}/eval/rung140/preds_{ds}.jsonl", "w") as f:
                for q in range(2000):
                    stock = float(rng.random() < 0.5)
                    rows = {"stock": {"pred": "a", "score": stock}}
                    for pre, p_up in (("28kc", 0.30 if helps else 0.10), ("4kc", 0.10), ("28k1p", 0.15)):
                        for a in ("conv", "attn"):
                            for s in (0, 1, 2):
                                sc = 1.0 if (stock == 1.0 or rng.random() < p_up) else 0.0
                                rows[f"{pre}/{a}:{s}"] = {"pred": "b", "score": sc}
                    f.write(json.dumps({"ds": ds, "qid": str(q), "answers": ["a"], "rows": rows}) + "\n")
        open(f"{root}/missing_rows.txt", "w").write("")
        txt = run([sys.executable, "scripts/96_refiner4_summary.py", "--root", root, "--rung", "140", "--run2", f"{W}/no_run2", "--allow_test_plateau"])
        if helps:
            check("DATA HELPS: more data helps at this rung" in txt, "summary DATA HELPS")
        else:
            check("more data does not help at this rung" in txt, "summary no help")
        check("NOT-CONVERGED arms" in txt and "CNN vs Transformer at 28k converged" in txt and "one pass, cosine" in txt, "summary notes")
        check("| conv:0 | CONVERGED |" in txt and "NOT CONVERGED at cap" in txt, "convergence table")
    # missing family -> not evaluable, missing rows listed
    root = f"{W}/sum_1"
    for ds in ("InfographicVQA", "DocVQA"):
        recs = [json.loads(l) for l in open(f"{root}/eval/rung140/preds_{ds}.jsonl")]
        with open(f"{root}/eval/rung140/preds_{ds}.jsonl", "w") as f:
            for r in recs:
                r["rows"] = {k: v for k, v in r["rows"].items() if not k.startswith("4kc/")}
                f.write(json.dumps(r) + "\n")
    open(f"{root}/missing_rows.txt", "w").write("4kc (4k converged): no six checkpoints at X\n")
    txt = run([sys.executable, "scripts/96_refiner4_summary.py", "--root", root, "--rung", "140", "--run2", f"{W}/no_run2", "--allow_test_plateau"])
    check("DATA HELPS rule NOT EVALUABLE" in txt and "Evaluation rows MISSING" in txt, "summary with a missing family")
    o = run([sys.executable, "scripts/96_refiner4_summary.py", "--root", root, "--rung", "140", "--run2", f"{W}/no_run2"], expect=1)
    check("not the rule's" in o, "summary refuses self-test plateau settings")
    # PART=28k launch: families 28kc, 28k1p, 4k1p; no 4k control; one arm reported at its phase-one checkpoint
    for cont_helps in (True, False):
        root = f"{W}/sum28_{int(cont_helps)}"
        shutil.rmtree(root, ignore_errors=True)
        shutil.copytree(f"{W}/sum_1/train/28k", f"{root}/train/28k")
        bj = json.load(open(f"{root}/train/28k/{RT}/best/best.json"))
        p1b = json.load(open(f"{root}/train/28k/{RT}/phase1/best.json"))
        bj["arms"]["conv:2"].update(phase=1, step=p1b["arms"]["conv:2"]["step"], val_kl=p1b["arms"]["conv:2"]["val_kl"])
        json.dump(bj, open(f"{root}/train/28k/{RT}/best/best.json", "w"))
        rng = np.random.default_rng(2)
        os.makedirs(f"{root}/eval/rung140", exist_ok=True)
        for ds in ("InfographicVQA", "DocVQA"):
            with open(f"{root}/eval/rung140/preds_{ds}.jsonl", "w") as f:
                for q in range(2000):
                    stock = float(rng.random() < 0.5)
                    rows = {"stock": {"pred": "a", "score": stock}}
                    one = {}
                    for a in ("conv", "attn"):
                        for s_ in (0, 1, 2):
                            one[(a, s_)] = 1.0 if (stock == 1.0 or rng.random() < 0.10) else 0.0
                            rows[f"28k1p/{a}:{s_}"] = {"pred": "b", "score": one[(a, s_)]}
                            rows[f"4k1p/{a}:{s_}"] = {"pred": "c", "score": 1.0 if (stock == 1.0 or rng.random() < 0.05) else 0.0}
                            up = 1.0 if (one[(a, s_)] == 1.0 or (cont_helps and rng.random() < 0.25)) else 0.0
                            rows[f"28kc/{a}:{s_}"] = {"pred": "d", "score": one[(a, s_)] if (a, s_) == ("conv", 2) else up}
                    f.write(json.dumps({"ds": ds, "qid": str(q), "answers": ["a"], "rows": rows}) + "\n")
        txt = run([sys.executable, "scripts/96_refiner4_summary.py", "--root", root, "--rung", "140", "--run2", f"{W}/no_run2", "--allow_test_plateau"])
        want = ("CONTINUATION HELPS: training to convergence improves accuracy over one pass at this rung" if cont_helps
                else "training to convergence does not improve accuracy over one pass at this rung")
        check(want in txt, f"CONTINUATION verdict ({cont_helps})")
        check("DATA HELPS (converged, data-only) NOT EVALUABLE: no 4k control in this launch" in txt, "DATA HELPS not evaluable without 4k control")
        check("more data and training to convergence versus the original 4k recipe" in txt, "28kc - 4k1p reported")
        check("conv:2: the reported checkpoint is its PHASE-ONE checkpoint" in txt and "exactly 0 for this seed" in txt, "phase-one checkpoint line")
        check(" s2 +0.0000" in txt.split("CNN 28k converged minus 28k one pass")[0] or "s2 +0.0000" in txt, "seed 2 difference is exactly 0")


# ---------------------------------------------------------------- 6. figure, watcher, compile
def test_figure_and_shell():
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    out = run(["python3", "scripts/97_refiner4_figures.py", "--root", f"{W}/sum_0", "--rung", "140", "--out", f"{W}/fig.png"], env=env)
    check(os.path.getsize(f"{W}/fig.png") > 20000, "figure written")
    lg = f"{W}/pl.log"
    open(lg, "w").write("REFINER4 LAUNCH 1-1 (a)\n[t] REFINER4 DONE (FAILED)\nREFINER4 LAUNCH 2-2 (b)\n[t] start train_28k\n")
    st = lambda: run(["bash", "scripts/watch_refiner4.sh", "--launch-state", lg]).split()
    check(st() == ["2-2", "none"], "stale DONE of an earlier launch ignored")
    open(lg, "a").write("[t] REFINER4 DONE (FAILED)\n"); check(st() == ["2-2", "failed"], "failure of the current launch")
    open(lg, "a").write("REFINER4 LAUNCH 3-3 (c)\n[t] REFINER4 DONE\n"); check(st() == ["3-3", "ok"], "success of the current launch")
    for f in ("scripts/run_refiner4.sh", "scripts/watch_refiner4.sh"): run(["bash", "-n", f])
    # hard-stop timer: started with the deadline as its last argument; a live timer with another deadline is replaced
    import time as _t
    T_ = f"{W}/timer"; os.makedirs(f"{T_}/res", exist_ok=True)
    env = dict(os.environ, GIT_COMMIT="x", RUNG="280", PART="28k", CAP_USD="1", RES=f"{T_}/res", CK=f"{T_}/ck", DATA=f"{T_}/d", R4_TIMER_TEST="1")
    pg = lambda: subprocess.run(["pgrep", "-af", "refiner4-hard-stop-[t]imer-rung280"], capture_output=True, text=True).stdout.strip().splitlines()
    try:
        open(f"{T_}/res/deadline_epoch", "w").write(str(int(_t.time()) + 5000))
        o1 = run(["bash", "scripts/run_refiner4.sh"], env=env)
        d1 = pg()
        open(f"{T_}/res/deadline_epoch", "w").write(str(int(_t.time()) + 6000))
        o2 = run(["bash", "scripts/run_refiner4.sh"], env=env)
        d2 = pg()
        o3 = run(["bash", "scripts/run_refiner4.sh"], env=env)
        check("timer started" in o1 and len(d1) == 1 and "killing it" in o2 and len(d2) == 1 and d1 != d2 and d2[0].endswith(open(f"{T_}/res/deadline_epoch").read().strip())
              and "already alive" in o3, f"timer replacement: {d1} {d2}")
    finally:
        subprocess.run(["pkill", "-f", "refiner4-hard-stop-[t]imer-rung280"])
    for f in ("scripts/89_train_refiners3.py", "scripts/95_refiner4_tools.py", "scripts/96_refiner4_summary.py", "scripts/97_refiner4_figures.py",
              "src/merger/plateau.py", "src/merger/resume_hash.py", "tests/refiner4/fake_gemma.py", "tests/refiner4/make_synth.py"):
        py_compile.compile(os.path.join(REPO, f), doraise=True)
    check(True, "compile")


if __name__ == "__main__":
    for t in (test_plateau, test_hash, test_end_to_end, test_projection, test_summary, test_figure_and_shell):
        t(); print(f"{t.__name__}: ok ({N_OK} checks so far)", flush=True)
    print(f"ALL REFINER-4 TESTS PASSED ({N_OK} checks; work dir {W})")
