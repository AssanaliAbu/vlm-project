"""Refiner run 3 (2026-11-21): one pass over the 28k mix with a held-out validation KL, resumable.

Same mechanics as scripts/42_train_refiners2.py (unchanged; run 2 depends on it), token-only arms:
Student = stock tokens at budget R + refiner residual (src/merger/refiner.py, `conv` / `attn`).
Teacher = the same frozen model at the teacher budget (default 4R), stock processing.
Loss    = KL(teacher || student) on the teacher-forced answer tokens (answers of at most 24 tokens).
All arms train in one process and share the teacher pass and the ViT pass; each arm has its own
module, optimiser and clipping. The seed fixes the module's initialisation; the data order is the
order of the training manifest (scripts/88). Gemma's KV-shared layers 24..41 run on the last L + 1
positions only (src/merger/run2.py::SuffixLayers), checked against the full forward on the first sample.

Optimiser and schedule = run 1 / run 2 (scripts/36, 42): AdamW(lr 1e-3, betas (0.9, 0.98), no weight
decay), accumulation 8, gradient clipping 1.0 per arm, linear warm-up over --warmup optimiser steps,
then cosine from lr to 0.1 x lr over the pass (progress = rows consumed / rows scheduled). Run 1 used
20 warm-up steps of 499; the default here scales that like run 2's planned Run B: round(20 x rows / 4000).
Rows scheduled = the usable rows rounded down to a multiple of --accum (the < accum rows of the tail
would never reach an optimiser step; run 1 consumed them without a step, here they are not consumed).

Validation: KL of every arm on the held-out rows (scripts/88 val.jsonl), at step 0, at K roughly evenly
spaced steps (K = round(steps / --val_every)), the last one being the final step; written to
val_log.jsonl; a checkpoint per arm at every validation point (<spec>_step<NNNNN>.pt) plus <spec>_final.pt.
The teacher's logits on the held-out rows are cached on the CPU in their own dtype after the first pass
(lossless; --val_cache_gb caps the memory), so later passes run the students only.

Training loss: train_log.jsonl, one record per optimiser step (mean KL per arm over that step's rows,
lr, first / last manifest idx of the step's rows).

Resume: resume.pt (all arms' weights + optimiser states, rows consumed, step, validation points done)
is written atomically at every validation point and every --ckpt_every_min minutes, always at an
optimiser-step boundary (no partial accumulation). A restart with the same arguments continues from
it: no row is repeated or skipped (the logs are truncated to the resumed step). --stop_after_steps N
exits with code 3 after writing resume.pt at step N (resume self-test).

Hard rules: Gemma fully frozen (asserted; trainable counts printed); step 0 = stock (asserted on the
first sample, and the step-0 validation KL of every arm must equal the stock row's); non-thinking
prompts; max_soft_tokens explicit on every processor call; processor calls serialised by a lock
(the producer threads share one processor, whose defaults are mutated per call: CLAUDE.md rule 6).

Usage: python scripts/89_train_refiners3.py --mix /workspace/data/mix_32k --split /workspace/data/r3_split \
           --rung 140 --arms conv:0 conv:1 conv:2 attn:0 attn:1 attn:2 --out /workspace/ckpt_r3/full
"""
import argparse, glob, hashlib, json, math, os, queue, sys, threading, time, traceback

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from merger.mixed import Injector  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.refiner import build_refiner, needs_patches, parse_arm  # noqa: E402
from merger.run2 import SuffixLayers  # noqa: E402
from merger.resume_hash import state_hash  # noqa: E402

MID = "google/gemma-4-E4B-it"
SUFFIX = "\nAnswer the question using a single word or phrase."
BUDGETS = (70, 140, 280, 560, 1120)
MAX_ANS = 24

ap = argparse.ArgumentParser()
ap.add_argument("--mix", required=True, help="mix folder: manifest.jsonl, dedup_report.json, images/")
ap.add_argument("--split", required=True, help="scripts/88 output: train.jsonl, val.jsonl, split_report.json")
ap.add_argument("--rung", type=int, default=140, choices=[140, 280])
ap.add_argument("--teacher", type=int, default=None, help="teacher budget; default 4 x rung")
ap.add_argument("--arms", nargs="+", required=True)
ap.add_argument("--max_train", type=int, default=0, help="use only the first N training rows (dry run); 0 = all")
ap.add_argument("--val_n", type=int, default=0, help="use only the first N held-out rows; 0 = all")
ap.add_argument("--val_every", type=int, default=200, help="about this many optimiser steps between validation points")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=None, help="warm-up steps; default round(20 x training rows / 4000)")
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--chunk", type=int, default=6, help="student rows per forward/backward pass (training)")
ap.add_argument("--val_chunk", type=int, default=0, help="student rows per forward pass (validation); 0 = all")
ap.add_argument("--out", required=True)
ap.add_argument("--ckpt_every_min", type=float, default=15)
ap.add_argument("--suffix", type=int, default=1)
ap.add_argument("--resume", type=int, default=1)
ap.add_argument("--stop_after_steps", type=int, default=0)
ap.add_argument("--val_cache_gb", type=float, default=6.0)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--check_cache", type=int, default=0, help="self-test: repeat the step-0 validation pass from the teacher cache "
                "and assert it equals the uncached pass within 1e-4")
ap.add_argument("--ref_ckpts", nargs="*", default=[], help="globs of reference checkpoints (4k arms) whose held-out validation KL "
                "is computed once at the end (val_ref.json)")
ap.add_argument("--queue_timeout", type=float, default=900, help="seconds without a prepared row before the run fails loudly")
args = ap.parse_args()
if args.threads: torch.set_num_threads(args.threads)
R = args.rung
TEACH = args.teacher or 4 * R
assert TEACH in BUDGETS and TEACH > R, TEACH
out_dir = os.path.join(args.out, f"rung{R}_t{TEACH}"); os.makedirs(out_dir, exist_ok=True)
GIT = os.environ.get("GIT_COMMIT", "unknown")


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---- data (rules 3 / 4): mix manifest, its dedup report, the scripts/88 split
report = json.load(open(os.path.join(args.mix, "dedup_report.json")))
mix_sha = sha_file(os.path.join(args.mix, "manifest.jsonl"))
assert mix_sha == report["manifest_sha256"], "manifest changed since it was built"
split = json.load(open(os.path.join(args.split, "split_report.json")))
assert split["manifest_sha256"] == mix_sha, "split was made from another manifest"
train_sha, val_sha = sha_file(os.path.join(args.split, "train.jsonl")), sha_file(os.path.join(args.split, "val.jsonl"))
assert train_sha == split["train_sha256"] and val_sha == split["val_sha256"], "split files changed"
train_rows = [json.loads(l) for l in open(os.path.join(args.split, "train.jsonl"))]
val_rows = [json.loads(l) for l in open(os.path.join(args.split, "val.jsonl"))]
assert {r["dhash"] for r in train_rows}.isdisjoint({r["dhash"] for r in val_rows}), "train / val share an image"
if args.max_train: train_rows = train_rows[:args.max_train]
if args.val_n: val_rows = val_rows[:args.val_n]

proc = AutoProcessor.from_pretrained(MID)
tok = proc.tokenizer
PROC_LOCK = threading.Lock()


def answer_ids(row):
    return tok(row["answer"] + "<turn|>", add_special_tokens=False)["input_ids"]


def usable(rows):
    keep, skip = [], 0
    for r in rows:
        a = answer_ids(r)
        if len(a) > MAX_ANS: skip += 1
        else: keep.append((r, a))
    return keep, skip


train_items, n_skip_train = usable(train_rows)
val_items, n_skip_val = usable(val_rows)
n_steps = len(train_items) // args.accum
n_sched = n_steps * args.accum
WARMUP = args.warmup if args.warmup is not None else round(20 * len(train_rows) / 4000)
K = max(1, round(n_steps / args.val_every))
VAL_STEPS = sorted({0} | {round(i * n_steps / K) for i in range(1, K + 1)})
assert VAL_STEPS[-1] == n_steps and n_steps > 0
print(f"[rule 3/4] mix {args.mix}: sha256 {mix_sha[:16]} ({report['eval_hashes']} eval hashes de-duplicated); split {args.split}: "
      f"train sha {train_sha[:16]} ({len(train_rows)} rows listed, {n_skip_train} answers > {MAX_ANS} tokens skipped, "
      f"{len(train_items)} usable, {n_sched} scheduled = {n_steps} steps x {args.accum}, tail {len(train_items) - n_sched} not consumed); "
      f"val sha {val_sha[:16]} ({len(val_rows)} rows, {n_skip_val} skipped, {len(val_items)} used); warm-up {WARMUP} steps; "
      f"validation at steps {VAL_STEPS}", flush=True)

model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
model.requires_grad_(False)
core, vt, lm = model.model, model.model.vision_tower, model.model.language_model
inj, sfx = Injector(model), SuffixLayers(lm)
assert [n for n, p in model.named_parameters() if p.requires_grad] == [], "Gemma must be frozen"

arms = []
for spec in args.arms:
    arch, seed, excl = parse_arm(spec)
    assert excl is None, "run 3 has no leave-one-out arms"
    torch.manual_seed(seed)
    m = build_refiner(arch).cuda().train()
    assert not needs_patches(m), "run 3 arms are token-only"
    params = list(m.parameters())
    arms.append({"spec": spec, "arch": arch, "seed": seed, "m": m, "params": params,
                 "opt": torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.98)),
                 "n": 0, "kl": 0.0, "kl_n": 0, "n_params": sum(p.numel() for p in params)})
assert len({a["spec"] for a in arms}) == len(arms)
print(f"[rule 1] Gemma fully frozen ({sum(p.numel() for p in model.parameters()):,} frozen parameters, 0 trainable); "
      "trainable per arm: " + ", ".join(f"{a['spec']} {a['n_params']:,}" for a in arms), flush=True)
print(f"[run] student budget {R}, teacher budget {TEACH}, suffix pass {bool(args.suffix)}, lr {args.lr}, accum {args.accum}, "
      f"chunk {args.chunk}", flush=True)


def batch(img, q, a_ids, budget):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]}]
    with PROC_LOCK:
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        b = proc(text=[prompt], images=[[img]], max_soft_tokens=budget, pooling_kernel_size=3, return_tensors="pt")
    a = torch.tensor([a_ids])
    b["input_ids"] = torch.cat([b["input_ids"], a], 1)
    b["attention_mask"] = torch.cat([b["attention_mask"], torch.ones_like(a)], 1)
    if "mm_token_type_ids" in b:
        b["mm_token_type_ids"] = torch.cat([b["mm_token_type_ids"], torch.zeros_like(a)], 1)
    return b


def load_img(row):
    return Image.open(os.path.join(args.mix, row["image"])).convert("RGB")


def train_producer(q_out, start):
    try:
        for pos in range(start, n_sched):
            row, a_ids = train_items[pos]
            img = load_img(row)
            q_out.put((pos, row, a_ids, batch(img, row["question"], a_ids, R), batch(img, row["question"], a_ids, TEACH)))
        q_out.put(None)
    except BaseException:
        q_out.put(("ERROR", traceback.format_exc()))


def qget(q, what):
    """Next item of a producer queue; re-raises a producer's exception; fails loudly on a stall."""
    try:
        it = q.get(timeout=args.queue_timeout)
    except queue.Empty:
        raise RuntimeError(f"{what}: no item for {args.queue_timeout} s (producer stalled)")
    if isinstance(it, tuple) and len(it) == 2 and it[0] == "ERROR":
        raise RuntimeError(f"{what} producer failed:\n{it[1]}")
    return it


tcache, tcache_bytes = {}, 0


def val_producer(q_out):
    try:
        for row, a_ids in val_items:
            img = load_img(row)
            tb = None if row["idx"] in tcache else batch(img, row["question"], a_ids, TEACH)
            q_out.put((row, a_ids, batch(img, row["question"], a_ids, R), tb))
        q_out.put(None)
    except BaseException:
        q_out.put(("ERROR", traceback.format_exc()))


def fwd_raw(b, L):
    if args.suffix:
        with sfx(L + 1):
            return model(**b, logits_to_keep=L + 1).logits[:, :-1]
    return model(**b, logits_to_keep=L + 1).logits[:, :-1]


def students(sb, T, w, h, L, mods, suffix=True):
    """Logits [len(mods), L, V] (fp32) of the student rows; mods[i] is a refiner or None (stock tokens)."""
    grid = T.reshape(h, w, -1)
    toks = torch.stack([grid.float() if m is None else m(grid) for m in mods]).reshape(len(mods), h * w, -1)
    feats = core.embed_vision(inputs_embeds=toks.to(T.dtype))
    kw = {k: sb[k].repeat(len(mods), 1) for k in ("input_ids", "attention_mask", "mm_token_type_ids") if k in sb}
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        if suffix and args.suffix:
            with sfx(L + 1):
                out = model(**kw, pixel_values=sb["pixel_values"], image_position_ids=sb["image_position_ids"], logits_to_keep=L + 1)
        else:
            out = model(**kw, pixel_values=sb["pixel_values"], image_position_ids=sb["image_position_ids"], logits_to_keep=L + 1)
        return out.logits[:, :-1].float()
    finally:
        inj.feats = None


def kl_rows(t_logp, s_logits):
    """KL(teacher || student) per student row, mean over the answer positions. t_logp [1, L, V] log-probs."""
    return F.kl_div(F.log_softmax(s_logits, -1), t_logp.expand_as(s_logits), log_target=True, reduction="none").sum(-1).mean(-1)


def lr_at(step, progress):   # identical to scripts/36 and 42
    if step < WARMUP:
        return args.lr * (step + 1) / WARMUP
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


def save_arm_ckpts(tag, step, val_kl):
    for a in arms:
        torch.save({"spec": a["spec"], "arch": a["arch"], "seed": a["seed"], "excl": None, "rung": R, "teacher": TEACH,
                    "state_dict": a["m"].state_dict(), "step": step, "samples": n_used, "val_kl": (val_kl or {}).get(a["spec"]),
                    "mix_sha256": mix_sha, "train_sha256": train_sha, "val_sha256": val_sha, "git": GIT},
                   os.path.join(out_dir, f"{a['spec'].replace(':', '_')}_{tag}.pt"))


FINGERPRINT = {"rung": R, "teacher": TEACH, "arms": [a["spec"] for a in arms], "train_sha256": train_sha, "val_sha256": val_sha,
               "max_train": args.max_train, "val_n": args.val_n, "n_sched": n_sched, "accum": args.accum, "lr": args.lr,
               "warmup": WARMUP, "val_steps": VAL_STEPS, "suffix": args.suffix}
RESUME = os.path.join(out_dir, "resume.pt")
REF_PATHS = sorted(p for g in args.ref_ckpts for p in glob.glob(g))
if args.ref_ckpts:   # T2: exactly 3 CNN + 3 Transformer reference checkpoints of this rung
    _ref = [torch.load(p, map_location="cpu", weights_only=False) for p in REF_PATHS]
    _specs = sorted(c["spec"] for c in _ref)
    assert _specs == sorted(f"{a}:{s}" for a in ("conv", "attn") for s in (0, 1, 2)) and all(c["rung"] == R for c in _ref), \
        f"--ref_ckpts must match exactly conv:0-2 and attn:0-2 of rung {R}; got {_specs} from {REF_PATHS}"
    del _ref


def save_resume():
    sh = state_hash(arms, n_used, step)   # exact-restore evidence: recomputed from the restored objects on resume
    st = {"state_sha256": sh, "fingerprint": FINGERPRINT, "n_used": n_used, "step": step, "val_done": val_done, "val_hist": val_hist, "checks": checks,
          "src_count": src_count, "resumed_from": resumed_from, "diverged": diverged, "git": GIT,
          "arms": [{"spec": a["spec"], "state_dict": a["m"].state_dict(), "opt": a["opt"].state_dict(), "n": a["n"]} for a in arms]}
    tmp = RESUME + ".tmp"
    torch.save(st, tmp); os.replace(tmp, RESUME)
    with open(RESUME + ".json.tmp", "w") as f:   # small mirror for the cost projection (scripts/90), written right after resume.pt
        json.dump({"n_used": n_used, "step": step, "state_sha256": sh, "n_sched": n_sched, "val_done": val_done, "restarts": len(resumed_from),
                   "time": time.time()}, f)
    os.replace(RESUME + ".json.tmp", os.path.join(out_dir, "resume.json"))


def trim_log(path, keep):
    if not os.path.exists(path): return
    recs = [json.loads(l) for l in open(path) if l.strip()]
    with open(path, "w") as f:
        for r in recs:
            if keep(r): f.write(json.dumps(r) + "\n")


@torch.no_grad()
def run_val(mods):
    """One pass over the held-out rows: mean KL(teacher || student) per entry of mods (refiner or None = stock)."""
    global tcache_bytes
    for m in mods:
        if m is not None: m.eval()
    t_start, sums, n, hits = time.time(), [0.0] * len(mods), 0, 0
    vc = args.val_chunk or len(mods)
    vq = queue.Queue(maxsize=8)
    threading.Thread(target=val_producer, args=(vq,), daemon=True).start()
    while True:
        it = qget(vq, "validation")
        if it is None: break
        row, a_ids, sb, tb = it
        L, key = len(a_ids), row["idx"]
        sb = sb.to("cuda")
        if key in tcache:
            t_logits = tcache[key].to("cuda", non_blocking=True); hits += 1
        else:
            if tb is None:   # cache entry disappeared (cannot happen; defensive)
                tb = batch(load_img(row), row["question"], a_ids, TEACH)
            t_logits = fwd_raw(tb.to("cuda"), L)
            nb = t_logits.numel() * t_logits.element_size()
            if tcache_bytes + nb <= args.val_cache_gb * 2**30:
                tcache[key] = t_logits.cpu(); tcache_bytes += nb
        t_logp = F.log_softmax(t_logits.float(), -1)
        w, h = token_grid(sb["image_position_ids"][0], 3)
        T = vt(pixel_values=sb["pixel_values"], pixel_position_ids=sb["image_position_ids"]).last_hidden_state
        assert T.numel() == w * h * T.shape[-1], (T.shape, w, h)
        kls = []
        for c in range(0, len(mods), vc):
            kls += kl_rows(t_logp, students(sb, T, w, h, L, mods[c:c + vc])).tolist()
        for i, v in enumerate(kls): sums[i] += v
        n += 1
    for m in mods:
        if m is not None: m.train()
    return [v / n for v in sums], n, hits, round(time.time() - t_start, 1)


def validate(at_step):
    with_stock = at_step == 0
    mods = ([None] if with_stock else []) + [a["m"] for a in arms]
    vals, n, hits, pass_s = run_val(mods)
    stock = vals.pop(0) if with_stock else None
    rec = {"step": at_step, "samples": n_used, "n_val": n, "val_kl": {a["spec"]: round(v, 6) for a, v in zip(arms, vals)},
           "pass_s": pass_s, "teacher_cache_hits": hits, "teacher_cache_gb": round(tcache_bytes / 2**30, 2)}
    for a, v in zip(arms, vals):
        if not math.isfinite(v) and a["spec"] not in diverged:
            diverged[a["spec"]] = at_step
    if with_stock:
        rec["val_kl_stock"] = round(stock, 6)
        worst = max(abs(v - stock) for v in vals)
        assert worst < 1e-3 * (1 + stock), f"step-0 validation KL of an arm differs from the stock row by {worst}"
        if args.check_cache:   # B3: the cached pass must reproduce the uncached one
            vals2, _, hits2, _ = run_val(mods)
            dmax = max(abs(x - y) for x, y in zip([stock] + vals, vals2))
            checks["teacher_cache"] = {"max_abs_diff_val_kl": dmax, "cache_hits_second_pass": hits2, "rows": n}
            print(f"[cache check] cached vs uncached step-0 validation KL: max |d| {dmax:.2e} ({hits2}/{n} rows from the cache)", flush=True)
            assert hits2 == n and dmax < 1e-4, "cached validation pass differs from the uncached one"
    vlog.write(json.dumps(rec) + "\n"); vlog.flush(); print("[val] " + json.dumps(rec), flush=True)
    return rec


# ---- state (fresh or resumed)
n_used, step, val_done, val_hist, checks, src_count, resumed_from, diverged = 0, 0, [], [], {}, {}, [], {}
if args.resume and os.path.exists(RESUME):
    st = torch.load(RESUME, map_location="cpu", weights_only=False)
    assert st["fingerprint"] == FINGERPRINT, f"resume.pt was written with other arguments: {st['fingerprint']} vs {FINGERPRINT}"
    by = {x["spec"]: x for x in st["arms"]}
    for a in arms:
        a["m"].load_state_dict(by[a["spec"]]["state_dict"]); a["opt"].load_state_dict(by[a["spec"]]["opt"]); a["n"] = by[a["spec"]]["n"]
    n_used, step, val_done, val_hist, checks, src_count = st["n_used"], st["step"], st["val_done"], st["val_hist"], st["checks"], st["src_count"]
    diverged = st.get("diverged", {})
    resumed_from = st["resumed_from"] + [{"step": step, "n_used": n_used, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git": GIT}]
    assert n_used == step * args.accum, "resume state is not at an optimiser-step boundary"
    if step > 0:   # T1: the optimiser state really came back (every parameter, internal step = resumed step)
        for a in arms:
            for prm in a["params"]:
                ost = a["opt"].state.get(prm)
                assert ost and "step" in ost and int(float(ost["step"])) == step, \
                    f"{a['spec']}: optimiser state missing or at step {ost.get('step') if ost else None} after resuming at step {step}"
        print(f"[resume] optimiser states checked: every parameter of every arm has state at step {step}", flush=True)
    got = state_hash(arms, n_used, step)
    assert got == st["state_sha256"], f"resume state hash mismatch: recorded {st['state_sha256']}, restored {got}"
    resumed_from[-1]["state_sha256"] = got; resumed_from[-1]["state_hash_ok"] = True
    print(f"[resume] resume state hash OK ({got[:16]}): parameters, optimiser states, row cursor {n_used} and step {step} restored exactly", flush=True)
    trim_log(os.path.join(out_dir, "train_log.jsonl"), lambda r: r["step"] <= step)
    trim_log(os.path.join(out_dir, "val_log.jsonl"), lambda r: r["step"] in val_done)
    print(f"[resume] from step {step} ({n_used} rows consumed); validation points done {val_done}", flush=True)
else:
    for p in ("train_log.jsonl", "val_log.jsonl"):
        if os.path.exists(os.path.join(out_dir, p)): os.remove(os.path.join(out_dir, p))
log = open(os.path.join(out_dir, "train_log.jsonl"), "a")
vlog = open(os.path.join(out_dir, "val_log.jsonl"), "a")


def at_val_point(s):
    rec = validate(s)
    val_done.append(s); val_hist.append({"step": s, "val_kl": rec["val_kl"], "pass_s": rec["pass_s"]})
    save_arm_ckpts(f"step{s:05d}", s, rec["val_kl"])
    return rec


t0 = time.time(); last_ck = t0; val_time = 0.0; n_start = n_used; stopped = False
win_idx = []
qq = queue.Queue(maxsize=6)
threading.Thread(target=train_producer, args=(qq, n_used), daemon=True).start()
while n_used < n_sched:
    item = qget(qq, "training")
    assert item is not None, "producer ended early"
    pos, row, a_ids, sb, tb = item
    assert pos == n_used, (pos, n_used)
    sb, tb = sb.to("cuda"), tb.to("cuda")
    src, L = row["source"], len(a_ids)
    w, h = token_grid(sb["image_position_ids"][0], 3)
    with torch.no_grad():
        t_logits = fwd_raw(tb, L)
        t_logp = F.log_softmax(t_logits.float(), -1)   # [1, L, V]
        T = vt(pixel_values=sb["pixel_values"], pixel_position_ids=sb["image_position_ids"]).last_hidden_state
        assert T.numel() == w * h * T.shape[-1], (T.shape, w, h)
        if step == 0 and n_used == 0 and "step0" not in checks:
            if args.suffix:   # suffix pass vs full forward (teacher, and the stock row + two arms at step 0)
                t_full = model(**tb, logits_to_keep=L + 1).logits[:, :-1].float()
                t_sfx = t_logits.float()
                kt = float(kl_rows(F.log_softmax(t_full, -1), t_sfx).max()); at = float((t_full.argmax(-1) == t_sfx.argmax(-1)).float().mean())
                s_full = students(sb, T, w, h, L, [None] + [a["m"] for a in arms[:2]], suffix=False)
                s_sfx = students(sb, T, w, h, L, [None] + [a["m"] for a in arms[:2]], suffix=True)
                ks = float(max(kl_rows(F.log_softmax(s_full[i:i + 1], -1), s_sfx[i:i + 1]).item() for i in range(len(s_full))))
                as_ = float((s_full.argmax(-1) == s_sfx.argmax(-1)).float().mean())
                checks["suffix_vs_full"] = {"teacher_kl": kt, "teacher_argmax_agree": at, "student_kl": ks, "student_argmax_agree": as_,
                                            "teacher_max_abs_dlogit": float((t_full - t_sfx).abs().max()),
                                            "student_max_abs_dlogit": float((s_full - s_sfx).abs().max())}
                print(f"[suffix check] {json.dumps(checks['suffix_vs_full'])}", flush=True)
                assert kt < 0.05 and ks < 0.05 and at >= 0.75 and as_ >= 0.75, "suffix pass differs from the full forward"
            # rule 2: at step 0 every student equals the stock model at budget R
            ref = model(**sb, logits_to_keep=L + 1).logits[:, :-1].float()
            s0 = students(sb, T, w, h, L, [None] + [a["m"] for a in arms])
            d_inj, d_arm = float((s0[0] - ref[0]).abs().max()), float((s0[1:] - s0[:1]).abs().max())
            same = bool((s0[0].argmax(-1) == ref[0].argmax(-1)).all())
            grid = T.reshape(h, w, -1)
            d_tok = max(float((a["m"](grid) - grid.float()).abs().max()) for a in arms)
            checks["step0"] = {"arms_vs_stock_tokens_max_abs": d_tok, "arms_vs_stock_logits_max_abs": d_arm,
                               "batched_injected_vs_untouched_max_abs_dlogit": d_inj, "same_argmax": same,
                               "student_token_grid": [h, w], "teacher_input_len": int(tb["input_ids"].shape[1]),
                               "student_input_len": int(sb["input_ids"].shape[1])}
            print(f"[rule 2] step-0 check: refined tokens vs stock tokens max |d| {d_tok:.3e}; arms vs stock row in the same batch "
                  f"max |dlogit| {d_arm:.6f}; batched injected stock (suffix pass) vs the untouched single call {d_inj:.4f}, "
                  f"same argmax {same}", flush=True)
            assert d_tok == 0.0 and d_arm < 1e-3 and d_inj < 2.0, "step-0 equivalence failed"
            del ref, s0
    if step == 0 and 0 not in val_done:
        tv = time.time(); at_val_point(0); val_time += time.time() - tv; save_resume()
    for c in range(0, len(arms), args.chunk):
        part = arms[c:c + args.chunk]
        s_logits = students(sb, T, w, h, L, [a["m"] for a in part])
        kl = kl_rows(t_logp, s_logits)
        (kl.sum() / args.accum).backward()
        for a, v in zip(part, kl.tolist()):
            a["n"] += 1; a["kl"] += v; a["kl_n"] += 1
        del s_logits, kl
    n_used += 1; src_count[src] = src_count.get(src, 0) + 1; win_idx.append(row["idx"])

    if n_used % args.accum == 0:
        lr = lr_at(step, n_used / n_sched)
        for a in arms:
            for g in a["opt"].param_groups: g["lr"] = lr
            torch.nn.utils.clip_grad_norm_(a["params"], 1.0)
            a["opt"].step(); a["opt"].zero_grad(set_to_none=True)
        step += 1
        el = time.time() - t0 - val_time
        for a in arms:
            if not math.isfinite(a["kl"]) and a["spec"] not in diverged:
                diverged[a["spec"]] = step
                print(f"[DIVERGED] {a['spec']}: non-finite training KL at step {step}", flush=True)
        rec = {"step": step, "samples": n_used, "lr": lr, "kl": {a["spec"]: round(a["kl"] / max(a["kl_n"], 1), 5) for a in arms},
               "idx_first": win_idx[0], "idx_last": win_idx[-1], "train_s": round(el, 1),
               "samples_per_s": round((n_used - n_start) / max(el, 1e-9), 3), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        if step % 25 == 0 or step == n_steps: print(json.dumps(rec), flush=True)
        for a in arms: a["kl"], a["kl_n"] = 0.0, 0
        win_idx = []
        if step in VAL_STEPS:
            tv = time.time(); at_val_point(step); val_time += time.time() - tv
            save_resume(); last_ck = time.time()
        elif time.time() - last_ck > args.ckpt_every_min * 60:
            save_resume(); last_ck = time.time()
        if args.stop_after_steps and step >= args.stop_after_steps and step < n_steps:
            save_resume(); print(f"[stop_after_steps] resume.pt written at step {step}; exiting with code 3", flush=True)
            log.close(); vlog.close(); os._exit(3)

save_arm_ckpts("final", step, val_hist[-1]["val_kl"] if val_hist else None)
el = time.time() - t0
best = {}
for a in arms:
    pts = [(h["val_kl"][a["spec"]], h["step"]) for h in val_hist if math.isfinite(h["val_kl"][a["spec"]])]
    v, s = min(pts) if pts else (None, None)   # lowest finite validation KL; a tie goes to the earlier step
    best[a["spec"]] = {"step": s, "val_kl": v, "final_val_kl": val_hist[-1]["val_kl"][a["spec"]],
                       "diverged": a["spec"] in diverged, "diverged_step": diverged.get(a["spec"])}
# B5: held-out validation KL of the reference (4k) checkpoints, once, with the teacher cache of this process if filled
ref_path = os.path.join(out_dir, "val_ref.json")
if args.ref_ckpts and not os.path.exists(ref_path):
    try:   # T2: a failure here never blocks summary.json, selection or evaluation
        rnames, rmods = [], []
        for pth in REF_PATHS:
            ck = torch.load(pth, map_location="cpu", weights_only=False)
            assert ck["rung"] == R, pth
            m = build_refiner(ck["arch"]).cuda().eval(); m.load_state_dict(ck["state_dict"])
            rnames.append("4k/" + ck["spec"]); rmods.append(m)
        rvals, rn, rhits, rs = run_val(rmods)
        json.dump({"step": step, "n_val": rn, "teacher_cache_hits": rhits, "pass_s": rs, "val_kl": dict(zip(rnames, rvals)),
                   "paths": dict(zip(rnames, REF_PATHS)), "sha256": {nm: sha_file(pth) for nm, pth in zip(rnames, REF_PATHS)}},
                  open(ref_path, "w"), indent=1)
        print(f"[val 4k references] " + ", ".join(f"{nm} {v:.4f}" for nm, v in zip(rnames, rvals)), flush=True)
    except Exception:
        err = traceback.format_exc()
        json.dump({"error": err, "paths": REF_PATHS}, open(os.path.join(out_dir, "val_ref_error.json"), "w"), indent=1)
        print(f"[val 4k references] FAILED (non-fatal, see val_ref_error.json):\n{err}", flush=True)
import datasets as _ds, transformers as _tf, transformers.models.gemma4.modeling_gemma4 as _mg  # noqa: E402
ENV = {"torch": torch.__version__, "transformers": _tf.__version__, "datasets": _ds.__version__,
       "modeling_gemma4_sha256": sha_file(_mg.__file__), "python": sys.version.split()[0]}
cache_full = tcache_bytes / 2**30 * split["val_rows"] / max(len(val_items), 1)
passes = [h["pass_s"] for h in val_hist]
summary = {"rung": R, "teacher_budget": TEACH, "arms": [{k: a[k] for k in ("spec", "arch", "seed", "n_params", "n")} for a in arms],
           "lr": args.lr, "betas": [0.9, 0.98], "weight_decay": 0.0, "clip": 1.0, "warmup": WARMUP, "accum": args.accum, "chunk": args.chunk,
           "schedule": "linear warm-up, then cosine from lr to 0.1 x lr over the scheduled rows (scripts/36 lr_at)",
           "train_rows_listed": len(train_rows), "train_skipped_long_answer": n_skip_train, "train_usable": len(train_items),
           "train_scheduled": n_sched, "train_tail_not_consumed": len(train_items) - n_sched, "steps": n_steps, "samples_used": n_used,
           "val_rows_listed": len(val_rows), "val_skipped_long_answer": n_skip_val, "val_used": len(val_items), "val_steps": VAL_STEPS,
           "val_pass_s": passes, "val_pass_first_s": passes[0] if passes else None,
           "val_pass_cached_mean_s": (sum(passes[1:]) / len(passes[1:])) if len(passes) > 1 else None,
           "teacher_cache_gb": round(tcache_bytes / 2**30, 2), "teacher_cache_gb_full_val_estimate": round(cache_full, 2),
           "teacher_cache_cap_gb": args.val_cache_gb, "teacher_cache_full_fits": cache_full <= args.val_cache_gb,
           "best_val": best, "diverged": diverged, "source_counts": src_count, "env": ENV, "full_val_rows": split["val_rows"],
           "data_manifest_sha256": mix_sha, "train_sha256": train_sha, "val_sha256": val_sha, "mix": args.mix, "split": args.split,
           "elapsed_s_this_session": round(el), "val_s_this_session": round(val_time),
           "samples_per_s": round((n_used - n_start) / max(el - val_time, 1e-9), 3), "suffix_pass": bool(args.suffix),
           "checks": checks, "resumed_from": resumed_from, "git": GIT, "gpu": torch.cuda.get_device_name(0),
           "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
           "loss": f"KL(teacher: stock-{TEACH} || student: stock-{R} tokens + refiner residual), answer tokens, teacher-forced"}
json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
print("DONE", json.dumps(summary), flush=True)
os._exit(0)
