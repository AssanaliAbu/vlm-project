"""Refiner run 2 (2026-11-16): budget-ladder self-distillation with patch-reading arms, larger data
and the 560 rung. Same mechanics as scripts/36_train_refiners.py (which stays unchanged because
logged results depend on it); differences:

  * arms may read the un-pooled ViT patches (pconv, pconvL; src/merger/refiner.py), captured
    from the pooler's input in the same ViT pass (src/merger/run2.py::PatchCapture). On the first
    sample the 3x3 mean of the captured patches, scaled like the pooler, must reproduce the pooled
    tokens (asserted: max per-token relative L2 < 2e-2, min cosine > 0.999);
  * the teacher budget is explicit (--teacher; default 4R). Rung 560 uses teacher 1120 = 2R,
    because 2240 is not a supported budget; the output folder is named rung{R}_t{teacher};
  * --save_at writes extra checkpoints after that many samples (learning curve, mid-schedule);
  * --suffix 1 (default) runs Gemma's KV-shared layers 24..41 on the K = L + 1 positions whose
    logits are read (src/merger/run2.py::SuffixLayers). Same maths as the full forward; checked
    against it on the first sample for the teacher and for the students (KL, argmax);
  * a CPU thread prepares the next samples (processor calls) while the GPU works.

Student = stock tokens at budget R + refiner residual. Teacher = the same frozen model at the
teacher budget, stock processing. Loss = KL(teacher || student) on the teacher-forced answer tokens.
All arms train in one process and share the teacher pass and the ViT pass; each arm has its own
module, optimiser and clipping. "arch:seed:-source" skips one training source. The seed fixes the
module's initialisation; the data order is the manifest order.

Hard rules: Gemma fully frozen (asserted); step 0 = stock (asserted on the first sample).

Usage: python scripts/42_train_refiners2.py --mix /workspace/data/mix_quick --rung 140 \
           --arms conv:0 pconv:0 ... --out /workspace/ckpt_refiner2/runA [--teacher 560] [--save_at 8000 16000]
"""
import argparse, hashlib, json, math, os, queue, sys, threading, time

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from merger.mixed import Injector  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.refiner import apply_refiner, build_refiner, needs_patches, parse_arm  # noqa: E402
from merger.run2 import PatchCapture, SuffixLayers  # noqa: E402

MID = "google/gemma-4-E4B-it"
SUFFIX = "\nAnswer the question using a single word or phrase."
BUDGETS = (70, 140, 280, 560, 1120)

ap = argparse.ArgumentParser()
ap.add_argument("--mix", required=True)
ap.add_argument("--rung", type=int, default=140, choices=[140, 280, 560])
ap.add_argument("--teacher", type=int, default=None, help="teacher budget; default 4 x rung")
ap.add_argument("--arms", nargs="+", required=True)
ap.add_argument("--max_samples", type=int, default=4000)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--chunk", type=int, default=6, help="student rows per forward/backward pass")
ap.add_argument("--out", required=True)
ap.add_argument("--ckpt_every_min", type=float, default=15)
ap.add_argument("--save_at", type=int, nargs="*", default=[])
ap.add_argument("--suffix", type=int, default=1)
args = ap.parse_args()
R = args.rung
TEACH = args.teacher or 4 * R
assert TEACH in BUDGETS and TEACH > R, TEACH
out_dir = os.path.join(args.out, f"rung{R}_t{TEACH}"); os.makedirs(out_dir, exist_ok=True)

proc = AutoProcessor.from_pretrained(MID)
tok = proc.tokenizer
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
model.requires_grad_(False)
core, vt, lm = model.model, model.model.vision_tower, model.model.language_model
inj, cap, sfx = Injector(model), PatchCapture(vt), SuffixLayers(lm)
assert [n for n, p in model.named_parameters() if p.requires_grad] == [], "Gemma must be frozen"

arms = []
for spec in args.arms:
    arch, seed, excl = parse_arm(spec)
    torch.manual_seed(seed)
    m = build_refiner(arch).cuda().train()
    params = list(m.parameters())
    arms.append({"spec": spec, "arch": arch, "seed": seed, "excl": excl, "m": m, "params": params,
                 "opt": torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.98)),
                 "n": 0, "win": 0, "step": 0, "kl": 0.0, "kl_n": 0,
                 "n_params": sum(p.numel() for p in params)})
A = len(arms)
use_P = any(needs_patches(a["m"]) for a in arms)
print(f"[rule 1] Gemma fully frozen ({sum(p.numel() for p in model.parameters()):,} frozen parameters); trainable per arm: "
      + ", ".join(f"{a['spec']} {a['n_params']:,}" for a in arms), flush=True)
print(f"[run] student budget {R}, TEACHER BUDGET {TEACH} ({TEACH // R}x the student), suffix pass {bool(args.suffix)}, "
      f"patch input {use_P}", flush=True)

report = json.load(open(os.path.join(args.mix, "dedup_report.json")))
rows = [json.loads(l) for l in open(os.path.join(args.mix, "manifest.jsonl"))]
mix_sha = hashlib.sha256(open(os.path.join(args.mix, "manifest.jsonl"), "rb").read()).hexdigest()
assert mix_sha == report["manifest_sha256"], "manifest changed since it was built"
print(f"[rule 3/4] mix {args.mix}: {len(rows)} rows, sha256 {mix_sha[:16]}, de-duplicated against "
      f"{report['eval_hashes']} eval hashes", flush=True)


def batch(img, q, a_ids, budget):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    b = proc(text=[prompt], images=[[img]], max_soft_tokens=budget, pooling_kernel_size=3, return_tensors="pt")
    a = torch.tensor([a_ids])
    b["input_ids"] = torch.cat([b["input_ids"], a], 1)
    b["attention_mask"] = torch.cat([b["attention_mask"], torch.ones_like(a)], 1)
    if "mm_token_type_ids" in b:
        b["mm_token_type_ids"] = torch.cat([b["mm_token_type_ids"], torch.zeros_like(a)], 1)
    return b


def producer(q_out):
    n_ok = 0
    for row in rows:
        if n_ok >= args.max_samples: break
        a_ids = tok(row["answer"] + "<turn|>", add_special_tokens=False)["input_ids"]
        if len(a_ids) > 24:
            q_out.put(("skip", row, None, None)); continue
        img = Image.open(os.path.join(args.mix, row["image"])).convert("RGB")
        q_out.put(("ok", row, a_ids, (batch(img, row["question"], a_ids, R), batch(img, row["question"], a_ids, TEACH))))
        n_ok += 1
    q_out.put(None)


def fwd(b, L, **kw):
    if args.suffix:
        with sfx(L + 1):
            return model(**b, logits_to_keep=L + 1, **kw).logits[:, :-1].float()
    return model(**b, logits_to_keep=L + 1, **kw).logits[:, :-1].float()


def student_rows(T, P, w, h, mods):
    grid = T.reshape(h, w, -1)
    return torch.stack([grid.float() if m is None else apply_refiner(m, grid, P) for m in mods]).reshape(len(mods), h * w, -1)


def students(sb, T, P, w, h, L, mods, suffix=True):
    """Logits [len(mods), L, V] of the student rows; mods[i] is a refiner or None (stock tokens)."""
    feats = core.embed_vision(inputs_embeds=student_rows(T, P, w, h, mods).to(T.dtype))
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


def kl_rows(p_logits, q_logits):
    """mean over positions of KL(p || q) per row, from logits."""
    return F.kl_div(F.log_softmax(q_logits, -1), F.log_softmax(p_logits, -1), log_target=True, reduction="none").sum(-1).mean(-1)


def lr_at(step, progress):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


def save(tag):
    for a in arms:
        torch.save({"spec": a["spec"], "arch": a["arch"], "seed": a["seed"], "excl": a["excl"], "rung": R, "teacher": TEACH,
                    "state_dict": a["m"].state_dict(), "step": a["step"], "samples": a["n"], "samples_seen_total": n_used,
                    "mix_sha256": mix_sha, "git": os.environ.get("GIT_COMMIT", "unknown")},
                   os.path.join(out_dir, f"{a['spec'].replace(':', '_')}_{tag}.pt"))


checks = {}
log = open(os.path.join(out_dir, "train_log.jsonl"), "w")
t0 = time.time(); last_ck = t0
n_used = n_skip = 0
src_count, checked = {}, False
save_at = sorted(set(args.save_at))
qq = queue.Queue(maxsize=6)
threading.Thread(target=producer, args=(qq,), daemon=True).start()
while True:
    item = qq.get()
    if item is None: break
    kind, row, a_ids, bt = item
    if kind == "skip":
        n_skip += 1; continue
    sb, tb = (b.to("cuda") for b in bt)
    src, L = row["source"], len(a_ids)
    w, h = token_grid(sb["image_position_ids"][0], 3)
    with torch.no_grad():
        t_logp = F.log_softmax(fwd(tb, L), -1)   # [1, L, V]
        T = vt(pixel_values=sb["pixel_values"], pixel_position_ids=sb["image_position_ids"]).last_hidden_state
        assert T.numel() == w * h * T.shape[-1], (T.shape, w, h)
        P = cap.grid(w, h) if use_P else None
        if not checked:
            # patch reconstruction: mean3x3(P) * sqrt(768) == T (bf16 tolerance)
            Pc = cap.grid(w, h)
            rel, cos = cap.check(Pc, T.reshape(h, w, -1))
            checks["patch_reconstruction"] = {"max_rel_l2": rel, "min_cos": cos, "grid_tokens": [h, w], "grid_patches": list(Pc.shape[:2])}
            print(f"[patch check] mean3x3(P)*sqrt(768) vs pooled T: max per-token rel L2 {rel:.2e}, min cosine {cos:.6f}", flush=True)
            assert rel < 2e-2 and cos > 0.999, "captured patches do not reproduce the pooled tokens"
            # suffix pass vs full forward (teacher, and students at step 0)
            if args.suffix:
                t_full = model(**tb, logits_to_keep=L + 1).logits[:, :-1].float()
                t_sfx = fwd(tb, L)
                kt = float(kl_rows(t_full, t_sfx).max()); at = float((t_full.argmax(-1) == t_sfx.argmax(-1)).float().mean())
                s_full = students(sb, T, P, w, h, L, [None] + [a["m"] for a in arms[:2]], suffix=False)
                s_sfx = students(sb, T, P, w, h, L, [None] + [a["m"] for a in arms[:2]], suffix=True)
                ks = float(kl_rows(s_full, s_sfx).max()); as_ = float((s_full.argmax(-1) == s_sfx.argmax(-1)).float().mean())
                checks["suffix_vs_full"] = {"teacher_kl": kt, "teacher_argmax_agree": at, "student_kl": ks, "student_argmax_agree": as_,
                                            "teacher_max_abs_dlogit": float((t_full - t_sfx).abs().max()), "student_max_abs_dlogit": float((s_full - s_sfx).abs().max())}
                print(f"[suffix check] {json.dumps(checks['suffix_vs_full'])}", flush=True)
                assert kt < 0.05 and ks < 0.05 and at >= 0.75 and as_ >= 0.75, "suffix pass differs from the full forward"
            # rule 2: at step 0 every student equals the stock model at budget R
            ref = model(**sb, logits_to_keep=L + 1).logits[:, :-1].float()
            s0 = students(sb, T, P, w, h, L, [None] + [a["m"] for a in arms])
            d_inj, d_arm = float((s0[0] - ref[0]).abs().max()), float((s0[1:] - s0[:1]).abs().max())
            same = bool((s0[0].argmax(-1) == ref[0].argmax(-1)).all())
            rows0 = student_rows(T, P, w, h, [None] + [a["m"] for a in arms])
            d_tok = float((rows0[1:] - rows0[:1]).abs().max())
            checks["step0"] = {"arms_vs_stock_tokens_max_abs": d_tok, "arms_vs_stock_logits_max_abs": d_arm,
                               "batched_injected_vs_untouched_max_abs_dlogit": d_inj, "same_argmax": same}
            print(f"[rule 2] step-0 check: refined tokens vs stock tokens max |d| {d_tok:.3e}; arms vs stock row in the same batch "
                  f"max |dlogit| {d_arm:.6f}; batched injected stock (suffix pass) vs the untouched single call {d_inj:.4f}, "
                  f"same argmax {same}", flush=True)
            assert d_tok == 0.0 and d_arm < 1e-3 and d_inj < 2.0, "step-0 equivalence failed"
            checked = True
            del ref, s0
    active = [a for a in arms if a["excl"] != src]
    for c in range(0, len(active), args.chunk):
        part = active[c:c + args.chunk]
        s_logits = students(sb, T, P, w, h, L, [a["m"] for a in part])
        kl = F.kl_div(F.log_softmax(s_logits, -1), t_logp.expand_as(s_logits), log_target=True, reduction="none").sum(-1).mean(-1)
        (kl.sum() / args.accum).backward()
        for a, v in zip(part, kl.tolist()):
            a["n"] += 1; a["win"] += 1; a["kl"] += v; a["kl_n"] += 1
        del s_logits, kl
    n_used += 1; src_count[src] = src_count.get(src, 0) + 1

    if n_used % args.accum == 0:
        for a in arms:
            if a["win"] == 0: continue
            for p in a["params"]:
                if p.grad is not None: p.grad.mul_(args.accum / a["win"])
            for g in a["opt"].param_groups: g["lr"] = lr_at(a["step"], n_used / args.max_samples)
            torch.nn.utils.clip_grad_norm_(a["params"], 1.0)
            a["opt"].step(); a["opt"].zero_grad(set_to_none=True); a["step"] += 1; a["win"] = 0
        if (n_used // args.accum) % 5 == 0:
            el = time.time() - t0
            rec = {"samples": n_used, "elapsed_s": round(el), "samples_per_s": round(n_used / el, 3),
                   "kl": {a["spec"]: round(a["kl"] / max(a["kl_n"], 1), 4) for a in arms},
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            for a in arms: a["kl"], a["kl_n"] = 0.0, 0
    if save_at and n_used == save_at[0]:
        save(f"s{n_used}"); save_at.pop(0); print(f"[ckpt] saved s{n_used}", flush=True)
    if time.time() - last_ck > args.ckpt_every_min * 60:
        save("last"); last_ck = time.time()

save("final")
el = time.time() - t0
summary = {"rung": R, "teacher_budget": TEACH, "teacher_over_student": TEACH / R,
           "arms": [{k: a[k] for k in ("spec", "arch", "seed", "excl", "n_params", "n", "step")} for a in arms],
           "lr": args.lr, "warmup": args.warmup, "accum": args.accum, "chunk": args.chunk, "max_samples": args.max_samples,
           "samples_used": n_used, "skipped_long_answer": n_skip, "source_counts": src_count, "data_manifest_sha256": mix_sha,
           "mix": args.mix, "elapsed_s": round(el), "samples_per_s": round(n_used / el, 3), "suffix_pass": bool(args.suffix),
           "checks": checks, "git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0),
           "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
           "loss": f"KL(teacher: stock-{TEACH} || student: stock-{R} tokens + refiner residual), answer tokens, teacher-forced"}
json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
print("DONE", json.dumps(summary), flush=True)
os._exit(0)
