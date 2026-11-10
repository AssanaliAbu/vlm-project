"""Latency go/no-go (milestone 1; CLAUDE.md latency rules): batch size 1, same GPU, >=5 warm-up
runs, median over >=20 items, TTFT and the vision-encoder share reported separately.

Settings: stock-140 / stock-280 / stock-560 (3x3 pool), armA-6x6 (140 tokens from 5,040 patches)
and the hybrid (stock-140 input + one extra high-res ViT pass; merger at init, same compute as
trained). Non-thinking mode. Preprocessing time is reported separately and not included in TTFT.

  vision_ms = vision tower forward(s) only
  ttft_ms   = everything from pixel tensors to the first generated token
              (generate(max_new_tokens=1); for the hybrid: high-res ViT pass + generate)

Usage: python scripts/13_latency.py [--n 30] [--out /workspace/results/latency]
"""
import argparse, json, os, statistics, sys, time
import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from merger.modules import build_merger  # noqa: E402
from merger.patch_gemma import HybridPatch, set_pooling_kernel, token_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30, help="items per dataset")
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--out", default="/workspace/results/latency")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID = "google/gemma-4-E4B-it"
SUFFIX = "\nAnswer the question using a single word or phrase."
SETTINGS = [("stock-140", 140, 3), ("stock-280", 280, 3), ("stock-560", 560, 3),
            ("armA-6x6", 140, 6), ("hybrid", 140, 3)]

proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
patch = HybridPatch(model, build_merger("H").cuda().eval())
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)

items = []
for cfg in ["InfographicVQA", "DocVQA"]:
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", cfg, split="validation", streaming=True)):
        if j >= args.n: break
        items.append((cfg, ex["image"].convert("RGB"), ex["question"]))


def sync():
    torch.cuda.synchronize(); return time.perf_counter()


def run(name, mst, k, img, q):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    t = time.perf_counter()
    b = proc(text=[prompt], images=[[img]], max_soft_tokens=mst, pooling_kernel_size=k, return_tensors="pt").to("cuda")
    hi = None
    if name == "hybrid":
        h = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt")
        if token_grid(h["image_position_ids"][0], 6) == token_grid(b["image_position_ids"][0], 3):
            hi = (h["pixel_values"].cuda(), h["image_position_ids"].cuda())
    prep = time.perf_counter() - t
    vt = model.model.vision_tower
    with torch.no_grad():
        # vision-only timing
        set_pooling_kernel(model, k); patch.mode = "stock"
        t0 = sync()
        if hi is not None:
            set_pooling_kernel(model, 6); vt(pixel_values=hi[0], pixel_position_ids=hi[1]); set_pooling_kernel(model, 3)
        vt(pixel_values=b["pixel_values"], pixel_position_ids=b["image_position_ids"])
        vis = sync() - t0
        # TTFT
        t0 = sync()
        if hi is not None:
            set_pooling_kernel(model, 6); patch.mode = "capture"
            vt(pixel_values=hi[0], pixel_position_ids=hi[1])
            set_pooling_kernel(model, 3); patch.mode = "hybrid"
        model.generate(**b, max_new_tokens=1, do_sample=False)
        ttft = sync() - t0
    patch.mode, patch.hi = "stock", None
    return {"prep_ms": prep * 1e3, "vision_ms": vis * 1e3, "ttft_ms": ttft * 1e3,
            "image_tokens": int((b["input_ids"] == img_tok).sum()),
            "patches": int((b["image_position_ids"][0] != -1).all(-1).sum())
                       + (int((hi[1][0] != -1).all(-1).sum()) if hi is not None else 0)}


for name, mst, k in SETTINGS:  # warm-up
    for cfg, img, q in items[: args.warmup]:
        run(name, mst, k, img, q)

rec = {name: [] for name, _, _ in SETTINGS}
for cfg, img, q in items:  # interleave settings per item so drift affects all equally
    for name, mst, k in SETTINGS:
        r = run(name, mst, k, img, q); r["ds"] = cfg
        rec[name].append(r)

med = lambda xs: statistics.median(xs)
lines = [f"Latency, {torch.cuda.get_device_name(0)}, bs 1, {len(items)} items "
         f"({args.n} InfoVQA + {args.n} DocVQA val), {args.warmup} warm-ups, medians; "
         f"git {os.environ.get('GIT_COMMIT', 'unknown')}", "",
         "| Setting | Image tokens | ViT patches | Vision ms | TTFT ms | Vision share | Preprocess ms |",
         "|---|---|---|---|---|---|---|"]
for name, _, _ in SETTINGS:
    x = rec[name]
    v, t = med([r["vision_ms"] for r in x]), med([r["ttft_ms"] for r in x])
    lines.append(f"| {name} | {med([r['image_tokens'] for r in x]):.0f} | {med([r['patches'] for r in x]):.0f} "
                 f"| {v:.1f} | {t:.1f} | {v / t:.0%} | {med([r['prep_ms'] for r in x]):.1f} |")
json.dump(rec, open(os.path.join(args.out, "latency_raw.json"), "w"))
open(os.path.join(args.out, "latency.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
os._exit(0)
