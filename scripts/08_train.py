"""Quick merger training: self-distillation from the k=3 pool of the same patches.

Teacher = frozen Gemma pooling the patches 3x3 (~520 tokens, about stock-560).
Student = frozen Gemma pooling 6x6 + merger residual (~130 tokens).
The ViT runs once per sample (its output doesn't depend on k; verified), and the cached encoder
output feeds both. Loss = KL(teacher || student) on the answer-token distributions (teacher-forced
on the gold answer). KL-only, so the merger learns to recover what 6x6 pooling loses, not to
copy the train set's answer format (notes/decisions.md).

Hard rules: Gemma frozen (asserted, trainable count printed); the data is a fixed local mix
from train splits, deduplicated against eval-image hashes (scripts/06_build_train_mix.py), read in
the same order for every arm with the same sample budget (rule 3).

Usage: python scripts/08_train.py --arm B --mix /workspace/data/mix_quick --max_samples 4000
"""
import argparse, hashlib, json, math, os, random, sys, time
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from merger.modules import build_merger, n_trainable  # noqa: E402
from merger.patch_gemma import EncoderCache, MergerPatch, TrainableProjector, set_pooling_kernel  # noqa: E402

MID = "google/gemma-4-E4B-it"
SUFFIX = "\nAnswer the question using a single word or phrase."

ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="B", help="merger name, or 'none' for no merger")
ap.add_argument("--train_projector", action="store_true",
                help="also train model.embed_vision (rule 1 amendment 2026-11-06, VisionZip-style)")
ap.add_argument("--proj_lr", type=float, default=1e-4)
ap.add_argument("--mix", required=True, help="dir with manifest.jsonl from 06_build_train_mix.py")
ap.add_argument("--max_samples", type=int, default=4000)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=20, help="optimizer steps")
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="/workspace/ckpt")
ap.add_argument("--ckpt_every_min", type=float, default=10)
args = ap.parse_args()

random.seed(args.seed); torch.manual_seed(args.seed)
run = f"arm{args.arm}{'+P' if args.train_projector else ''}_quick_s{args.seed}"
out_dir = os.path.join(args.out, run); os.makedirs(out_dir, exist_ok=True)

proc = AutoProcessor.from_pretrained(MID)
tok = proc.tokenizer
img_tok = tok.convert_tokens_to_ids(proc.image_token)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
model.requires_grad_(False)
merger = None if args.arm == "none" else build_merger(args.arm).cuda().train()
patch, cache = MergerPatch(model, merger), EncoderCache(model)
proj = None
if args.train_projector:
    proj = TrainableProjector(model.model.embed_vision).cuda()
    with torch.no_grad():  # rule 2: bit-identical to the original at init
        x = torch.randn(64, 768, device="cuda", dtype=torch.bfloat16) * 30
        assert torch.equal(proj(x), proj.orig[0](x)), "TrainableProjector != original at init"
    print("[rule 2] trainable projector bit-identical to original at init", flush=True)
    proj.swap(model, "trainable")
assert merger is not None or proj is not None, "nothing to train"

# hard rule 1 (+ 2026-11-06 amendment): only the merger and, if enabled, embed_vision.weight
gemma_trainable = [n for n, p in model.named_parameters() if p.requires_grad]
allowed = ["model.embed_vision.weight"] if proj is not None else []
assert gemma_trainable == allowed, f"unexpected trainable Gemma params: {gemma_trainable}"
n_merger = n_trainable(merger) if merger is not None else 0
n_proj = proj.weight.numel() if proj is not None else 0
n_tr = n_merger + n_proj
print(f"[rule 1] vision tower + LLM frozen; trainable: merger {n_merger:,} + projector {n_proj:,} "
      f"= {n_tr:,}", flush=True)

groups = []
if merger is not None:
    groups.append({"params": list(merger.parameters()), "lr": args.lr, "base_lr": args.lr})
if proj is not None:
    groups.append({"params": [proj.weight], "lr": args.proj_lr, "base_lr": args.proj_lr})
train_params = [p for g in groups for p in g["params"]]
opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.98))
report = json.load(open(os.path.join(args.mix, "dedup_report.json")))
mix_rows = [json.loads(l) for l in open(os.path.join(args.mix, "manifest.jsonl"))]
mix_sha = hashlib.sha256(open(os.path.join(args.mix, "manifest.jsonl"), "rb").read()).hexdigest()
assert mix_sha == report["manifest_sha256"], "manifest changed since it was built"
print(f"[rule 3/4] mix {args.mix}: {len(mix_rows)} rows, sha256 {mix_sha[:16]}…, "
      f"deduped against {report['eval_hashes']} eval hashes", flush=True)


def student_batch(img, q, a_ids):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    b = proc(text=[prompt], images=[[img]], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt")
    a = torch.tensor([a_ids])
    b["input_ids"] = torch.cat([b["input_ids"], a], 1)
    b["attention_mask"] = torch.cat([b["attention_mask"], torch.ones_like(a)], 1)
    if "mm_token_type_ids" in b:
        b["mm_token_type_ids"] = torch.cat([b["mm_token_type_ids"], torch.zeros_like(a)], 1)
    return b


def teacher_batch(sb, factor=4):
    """Same pixels, k=3: expand the image-token span 4x (k=6 -> k=3 on a grid divisible by 6)."""
    ids = sb["input_ids"][0]
    pos = (ids == img_tok).nonzero().flatten()
    s, e = int(pos[0]), int(pos[-1]) + 1
    assert e - s == len(pos), "image tokens not contiguous"
    tb = {k: v for k, v in sb.items()}
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key in sb:
            t = sb[key][0]
            tb[key] = torch.cat([t[:s], t[s:s + 1].repeat((e - s) * factor), t[e:]])[None]
    return tb


def lr_at(base, step, progress):
    if step < args.warmup:
        return base * (step + 1) / args.warmup
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


log = open(os.path.join(out_dir, "train_log.jsonl"), "w")
t0 = time.time(); last_ck = t0
n_seen = n_used = n_skip = step = 0
run_loss, run_n, src_count = 0.0, 0, {}


def save(tag):
    torch.save({"arm": args.arm, "state_dict": merger.state_dict() if merger is not None else None,
                "projector_weight": proj.weight.detach().cpu() if proj is not None else None,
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
    q, src, h = row["question"], row["source"], row["dhash"]
    L = len(a_ids)
    sb = student_batch(img, q, a_ids).to("cuda")
    tb = teacher_batch(sb)

    # teacher: k=3, no merger, ORIGINAL frozen projector; store the encoder output
    set_pooling_kernel(model, 3); patch.enabled = False; cache.mode = "store"
    if proj is not None: proj.swap(model, "orig")
    with torch.no_grad():
        t_logits = model(**tb, logits_to_keep=L + 1).logits[:, :-1].float()
    # student: k=6 + merger and/or trainable projector; reuse the encoder output
    set_pooling_kernel(model, 6); patch.enabled = merger is not None; cache.mode = "reuse"
    if proj is not None: proj.swap(model, "trainable")
    s_logits = model(**sb, logits_to_keep=L + 1).logits[:, :-1].float()
    cache.mode = "off"; cache.out = None

    loss = F.kl_div(F.log_softmax(s_logits, -1), F.log_softmax(t_logits, -1), log_target=True,
                    reduction="none").sum(-1).mean()
    (loss / args.accum).backward()
    n_used += 1; run_loss += loss.item(); run_n += 1
    src_count[src] = src_count.get(src, 0) + 1

    if n_used % args.accum == 0:
        progress = n_used / args.max_samples
        for g in opt.param_groups:
            g["lr"] = lr_at(g["base_lr"], step, progress)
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
summary = {"run": run, "arm": args.arm, "train_projector": args.train_projector, "trainable_params": n_tr,
           "trainable_merger": n_merger, "trainable_projector": n_proj, "seed": args.seed, "lr": args.lr,
           "proj_lr": args.proj_lr if proj is not None else None,
           "accum": args.accum, "max_samples": args.max_samples, "steps": step, "samples_used": n_used,
           "rows_seen": n_seen, "skipped_long_answer": n_skip, "source_counts": src_count,
           "data_manifest_sha256": mix_sha, "mix_dir": args.mix,
           "elapsed_s": round(el), "samples_per_s": round(n_used / el, 3), "git": os.environ.get("GIT_COMMIT", "unknown"),
           "loss": "KL(teacher k=3, original projector || student k=6 + merger/trained projector), "
                   "answer tokens, teacher-forced"}
json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
print("DONE", json.dumps(summary), flush=True)
os._exit(0)
