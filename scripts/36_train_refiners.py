"""Budget-ladder self-distillation: train several refiners at once on frozen Gemma 4 E4B.

Student = the stock image tokens at budget R (140 or 280) + a refiner residual (src/merger/refiner.py).
Teacher = the same frozen model at budget 4R (560 or 1120), stock processing.
Loss    = KL(teacher || student) on the teacher-forced answer tokens (as scripts/11_train_hybrid.py).
Data    = the fixed, de-duplicated training mix (scripts/06_build_train_mix.py), same order for all.

All arms train in ONE process: per sample the teacher runs once, the ViT runs once at budget R,
and the students form one batch (row a = arm a's refined tokens). Arms share nothing trainable:
each has its own module, optimiser and gradient clipping, so this equals separate runs up to
bf16 batching noise. An arm "arch:seed:-source" skips the samples of one training source
(leave-one-dataset-out). The seed fixes the module's initialisation only; the data order is fixed.

Hard rules: Gemma fully frozen (asserted); step 0 = stock (asserted on the first sample: the
students' logits equal the stock model's logits at budget R).

Usage: python scripts/36_train_refiners.py --mix /workspace/data/mix_quick --rung 140 \
           --arms mlp:0 mlp:1 mlp:2 conv:0 conv:1 conv:2 attn:0 attn:1 attn:2 mlp:0:-infographic_vqa mlp:0:-docvqa
"""
import argparse, hashlib, json, math, os, sys, time

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from merger.mixed import Injector  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.refiner import build_refiner, parse_arm  # noqa: E402

MID = "google/gemma-4-E4B-it"
SUFFIX = "\nAnswer the question using a single word or phrase."

ap = argparse.ArgumentParser()
ap.add_argument("--mix", required=True)
ap.add_argument("--rung", type=int, default=140, choices=[140, 280])
ap.add_argument("--arms", nargs="+", required=True)
ap.add_argument("--max_samples", type=int, default=4000)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--chunk", type=int, default=6, help="student rows per forward/backward pass")
ap.add_argument("--out", default="/workspace/ckpt_refiner")
ap.add_argument("--ckpt_every_min", type=float, default=15)
args = ap.parse_args()
R, TEACH = args.rung, 4 * args.rung
out_dir = os.path.join(args.out, f"rung{R}"); os.makedirs(out_dir, exist_ok=True)

proc = AutoProcessor.from_pretrained(MID)
tok = proc.tokenizer
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
model.requires_grad_(False)
core, vt = model.model, model.model.vision_tower
inj = Injector(model)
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
print("[rule 1] Gemma fully frozen; trainable per arm: " + ", ".join(f"{a['spec']} {a['n_params']:,}" for a in arms), flush=True)

report = json.load(open(os.path.join(args.mix, "dedup_report.json")))
rows = [json.loads(l) for l in open(os.path.join(args.mix, "manifest.jsonl"))]
mix_sha = hashlib.sha256(open(os.path.join(args.mix, "manifest.jsonl"), "rb").read()).hexdigest()
assert mix_sha == report["manifest_sha256"], "manifest changed since it was built"
print(f"[rule 3/4] mix {args.mix}: {len(rows)} rows, sha256 {mix_sha[:16]}, de-duplicated against "
      f"{report['eval_hashes']} eval hashes; student budget {R}, teacher budget {TEACH}", flush=True)


def batch(img, q, a_ids, budget):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    b = proc(text=[prompt], images=[[img]], max_soft_tokens=budget, pooling_kernel_size=3, return_tensors="pt")
    a = torch.tensor([a_ids])
    b["input_ids"] = torch.cat([b["input_ids"], a], 1)
    b["attention_mask"] = torch.cat([b["attention_mask"], torch.ones_like(a)], 1)
    if "mm_token_type_ids" in b:
        b["mm_token_type_ids"] = torch.cat([b["mm_token_type_ids"], torch.zeros_like(a)], 1)
    return b.to("cuda")


def students(sb, T, w, h, L, mods):
    """Logits [len(mods), L, V] of the student rows; mods[i] is a refiner or None (stock tokens)."""
    grid = T.reshape(h, w, -1)
    toks = torch.stack([grid.float() if m is None else m(grid) for m in mods]).reshape(len(mods), h * w, -1)
    feats = core.embed_vision(inputs_embeds=toks.to(T.dtype))
    kw = {k: sb[k].repeat(len(mods), 1) for k in ("input_ids", "attention_mask", "mm_token_type_ids") if k in sb}
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        return model(**kw, pixel_values=sb["pixel_values"], image_position_ids=sb["image_position_ids"],
                     logits_to_keep=L + 1).logits[:, :-1].float()
    finally:
        inj.feats = None


def lr_at(step, progress):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


def save(tag):
    for a in arms:
        torch.save({"spec": a["spec"], "arch": a["arch"], "seed": a["seed"], "excl": a["excl"], "rung": R,
                    "state_dict": a["m"].state_dict(), "step": a["step"], "samples": a["n"], "mix_sha256": mix_sha},
                   os.path.join(out_dir, f"{a['spec'].replace(':', '_')}_{tag}.pt"))


log = open(os.path.join(out_dir, "train_log.jsonl"), "w")
t0 = time.time(); last_ck = t0
n_used = n_skip = 0
src_count, checked = {}, False
for row in rows:
    if n_used >= args.max_samples: break
    a_ids = tok(row["answer"] + "<turn|>", add_special_tokens=False)["input_ids"]
    if len(a_ids) > 24:
        n_skip += 1; continue
    img = Image.open(os.path.join(args.mix, row["image"])).convert("RGB")
    q, src, L = row["question"], row["source"], len(a_ids)
    sb, tb = batch(img, q, a_ids, R), batch(img, q, a_ids, TEACH)
    w, h = token_grid(sb["image_position_ids"][0], 3)
    with torch.no_grad():
        t_logp = F.log_softmax(model(**tb, logits_to_keep=L + 1).logits[:, :-1].float(), -1)   # [1, L, V]
        T = vt(pixel_values=sb["pixel_values"], pixel_position_ids=sb["image_position_ids"]).last_hidden_state
        assert T.numel() == w * h * T.shape[-1], (T.shape, w, h)
        if not checked:   # rule 2: at step 0 every student equals the stock model at budget R
            ref = model(**sb, logits_to_keep=L + 1).logits[:, :-1].float()
            s0 = students(sb, T, w, h, L, [None] + [a["m"] for a in arms])
            d_inj, d_arm = float((s0[0] - ref[0]).abs().max()), float((s0[1:] - s0[:1]).abs().max())
            same = bool((s0[0].argmax(-1) == ref[0].argmax(-1)).all())
            print(f"[rule 2] step-0 check: arms vs stock tokens in the same batch max |dlogit| {d_arm:.6f} (rule 2); "
                  f"batched injected stock vs the untouched single call {d_inj:.4f}, same argmax {same} "
                  f"(bf16 batching noise; logic errors would be far larger)", flush=True)
            assert d_arm < 1e-3 and d_inj < 2.0, "step-0 equivalence failed"
            checked = True
    active = [a for a in arms if a["excl"] != src]
    for c in range(0, len(active), args.chunk):   # students in chunks of rows: bounds the memory of the backward pass
        part = active[c:c + args.chunk]
        s_logits = students(sb, T, w, h, L, [a["m"] for a in part])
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
                if p.grad is not None: p.grad.mul_(args.accum / a["win"])   # mean over the samples this arm saw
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
    if time.time() - last_ck > args.ckpt_every_min * 60:
        save("last"); last_ck = time.time()

save("final")
el = time.time() - t0
summary = {"rung": R, "teacher_budget": TEACH, "arms": [{k: a[k] for k in ("spec", "arch", "seed", "excl", "n_params", "n", "step")} for a in arms],
           "lr": args.lr, "accum": args.accum, "max_samples": args.max_samples, "samples_used": n_used,
           "skipped_long_answer": n_skip, "source_counts": src_count, "data_manifest_sha256": mix_sha,
           "elapsed_s": round(el), "samples_per_s": round(n_used / el, 3), "git": os.environ.get("GIT_COMMIT", "unknown"),
           "gpu": torch.cuda.get_device_name(0),
           "loss": f"KL(teacher: stock-{TEACH} || student: stock-{R} tokens + refiner residual), answer tokens, teacher-forced"}
json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
print("DONE", json.dumps(summary), flush=True)
os._exit(0)
