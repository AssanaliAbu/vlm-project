"""Hybrid pilot training (2026-11-10): is a high-res residual on top of STOCK-140 worth it?

Student = frozen Gemma on the low-res image (max_soft_tokens=140, 3x3 pool: exactly stock-140)
          + merger residual. Arm H reads the high-res patch grid of the same image (5,040
          patches); control arm Bwide sees only the low-res token (same params, same training).
Teacher = frozen Gemma pooling the high-res patches 3x3 (~520 tokens, about stock-560); its
          ViT output is captured and reused as the residual's high-res source.
Loss, data, schedule, sample budget and seed are the same as scripts/08_train.py (KL on
teacher-forced answer tokens, the fixed deduplicated mix).

Hard rules: Gemma fully frozen (asserted); step 0 = stock-140 (scripts/10_step0_hybrid.py).
Pilot exception to CLAUDE.md "base path is always the k x k average": see notes/decisions.md.

Usage: python scripts/11_train_hybrid.py --arm H --mix /workspace/data/mix_quick --max_samples 4000
"""
import argparse, hashlib, json, math, os, random, sys, time
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from merger.modules import build_merger, n_trainable  # noqa: E402
from merger.patch_gemma import HybridPatch, set_pooling_kernel, token_grid  # noqa: E402

MID = "google/gemma-4-E4B-it"
SUFFIX = "\nAnswer the question using a single word or phrase."

ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="H", help="H (reads high-res patches) or Bwide (control: base token only)")
ap.add_argument("--mix", required=True, help="dir with manifest.jsonl from 06_build_train_mix.py")
ap.add_argument("--max_samples", type=int, default=4000)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=20, help="optimizer steps")
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="/workspace/ckpt_hybrid")
ap.add_argument("--ckpt_every_min", type=float, default=10)
args = ap.parse_args()

random.seed(args.seed); torch.manual_seed(args.seed)
run = f"hyb{args.arm}_quick_s{args.seed}"
out_dir = os.path.join(args.out, run); os.makedirs(out_dir, exist_ok=True)

proc = AutoProcessor.from_pretrained(MID)
tok = proc.tokenizer
img_tok = tok.convert_tokens_to_ids(proc.image_token)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
model.requires_grad_(False)
merger = build_merger(args.arm).cuda().train()
patch = HybridPatch(model, merger)

# hard rule 1: nothing in Gemma trains
gemma_trainable = [n for n, p in model.named_parameters() if p.requires_grad]
assert gemma_trainable == [], f"unexpected trainable Gemma params: {gemma_trainable}"
n_tr = n_trainable(merger)
print(f"[rule 1] Gemma fully frozen; trainable: merger {n_tr:,}", flush=True)

train_params = list(merger.parameters())
opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.98))
report = json.load(open(os.path.join(args.mix, "dedup_report.json")))
mix_rows = [json.loads(l) for l in open(os.path.join(args.mix, "manifest.jsonl"))]
mix_sha = hashlib.sha256(open(os.path.join(args.mix, "manifest.jsonl"), "rb").read()).hexdigest()
assert mix_sha == report["manifest_sha256"], "manifest changed since it was built"
print(f"[rule 3/4] mix {args.mix}: {len(mix_rows)} rows, sha256 {mix_sha[:16]}…, "
      f"deduped against {report['eval_hashes']} eval hashes", flush=True)


def batch(img, q, a_ids, k):
    """k=3: the stock-140 input (student). k=6: same token count, 4x the patches (teacher source)."""
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    b = proc(text=[prompt], images=[[img]], max_soft_tokens=140, pooling_kernel_size=k, return_tensors="pt")
    a = torch.tensor([a_ids])
    b["input_ids"] = torch.cat([b["input_ids"], a], 1)
    b["attention_mask"] = torch.cat([b["attention_mask"], torch.ones_like(a)], 1)
    if "mm_token_type_ids" in b:
        b["mm_token_type_ids"] = torch.cat([b["mm_token_type_ids"], torch.zeros_like(a)], 1)
    return b


def teacher_batch(hb, factor=4):
    """Same pixels, k=3: expand the image-token span 4x (k=6 -> k=3 on a grid divisible by 6)."""
    ids = hb["input_ids"][0]
    pos = (ids == img_tok).nonzero().flatten()
    s, e = int(pos[0]), int(pos[-1]) + 1
    assert e - s == len(pos), "image tokens not contiguous"
    tb = {k: v for k, v in hb.items()}
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key in hb:
            t = hb[key][0]
            tb[key] = torch.cat([t[:s], t[s:s + 1].repeat((e - s) * factor), t[e:]])[None]
    return tb


def lr_at(base, step, progress):
    if step < args.warmup:
        return base * (step + 1) / args.warmup
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


log = open(os.path.join(out_dir, "train_log.jsonl"), "w")
t0 = time.time(); last_ck = t0
n_seen = n_used = n_skip = n_misaligned = step = 0
run_loss, run_n, src_count = 0.0, 0, {}


def save(tag):
    torch.save({"arm": args.arm, "hybrid": True, "state_dict": merger.state_dict(),
                "step": step, "samples": n_used, "mix_sha256": mix_sha},
               os.path.join(out_dir, f"merger_{tag}.pt"))


for row in mix_rows:
    if n_used >= args.max_samples:
        break
    n_seen += 1
    a_ids = tok(row["answer"] + "<turn|>", add_special_tokens=False)["input_ids"]
    if len(a_ids) > 24:  # deterministic, so identical across arms
        n_skip += 1; continue
    img = Image.open(os.path.join(args.mix, row["image"])).convert("RGB")
    q, src = row["question"], row["source"]
    L = len(a_ids)
    hb = batch(img, q, a_ids, 6).to("cuda")
    lb = batch(img, q, a_ids, 3).to("cuda")
    if token_grid(hb["image_position_ids"][0], 6) != token_grid(lb["image_position_ids"][0], 3):
        n_misaligned += 1; continue  # deterministic, so identical across arms
    tb = teacher_batch(hb)

    # teacher: high-res patches pooled 3x3; keep its ViT output as the residual's source
    set_pooling_kernel(model, 3); patch.mode = "capture"
    with torch.no_grad():
        t_logits = model(**tb, logits_to_keep=L + 1).logits[:, :-1].float()
    # student: stock-140 input + merger residual
    patch.mode = "hybrid"
    s_logits = model(**lb, logits_to_keep=L + 1).logits[:, :-1].float()
    patch.mode, patch.hi = "stock", None

    loss = F.kl_div(F.log_softmax(s_logits, -1), F.log_softmax(t_logits, -1), log_target=True,
                    reduction="none").sum(-1).mean()
    (loss / args.accum).backward()
    n_used += 1; run_loss += loss.item(); run_n += 1
    src_count[src] = src_count.get(src, 0) + 1

    if n_used % args.accum == 0:
        progress = n_used / args.max_samples
        for g in opt.param_groups:
            g["lr"] = lr_at(args.lr, step, progress)
        gn = torch.nn.utils.clip_grad_norm_(train_params, 1.0).item()
        opt.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 5 == 0:
            el = time.time() - t0
            rec = {"step": step, "samples": n_used, "kl": run_loss / run_n, "lr": opt.param_groups[0]["lr"],
                   "grad_norm": gn, "elapsed_s": round(el), "samples_per_s": round(n_used / el, 3)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
            run_loss, run_n = 0.0, 0
    if time.time() - last_ck > args.ckpt_every_min * 60:
        save(f"step{step}"); last_ck = time.time()

save("final")
el = time.time() - t0
summary = {"run": run, "arm": args.arm, "hybrid": True, "trainable_params": n_tr, "seed": args.seed,
           "lr": args.lr, "accum": args.accum, "max_samples": args.max_samples, "steps": step,
           "samples_used": n_used, "rows_seen": n_seen, "skipped_long_answer": n_skip,
           "skipped_misaligned_grid": n_misaligned, "source_counts": src_count,
           "data_manifest_sha256": mix_sha, "mix_dir": args.mix, "elapsed_s": round(el),
           "samples_per_s": round(n_used / el, 3), "git": os.environ.get("GIT_COMMIT", "unknown"),
           "loss": "KL(teacher: high-res patches pooled 3x3 || student: stock-140 input + merger "
                   "residual), answer tokens, teacher-forced"}
json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
print("DONE", json.dumps(summary), flush=True)
os._exit(0)
