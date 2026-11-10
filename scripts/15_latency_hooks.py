"""Latency, version 2 (2026-11-10). Replaces the vision timing of scripts/13_latency.py.

Problem with 13: it timed the vision tower in a separate pass *before* the TTFT pass, so the
vision number carried first-use costs for new tensor shapes while TTFT did not (smoke test:
hybrid vision 202 ms vs TTFT 211 ms, which would leave 9 ms for the LLM). Here the vision time
is measured *inside* the TTFT call with forward hooks on the vision tower, each (item, setting)
runs twice back to back, and both the first ("cold shapes") and second ("warm") runs are
reported. The setting order rotates per item.

CLAUDE.md latency rules: batch size 1, same GPU, >=5 warm-ups, median over >=20 items per
dataset, TTFT and vision share reported separately, non-thinking mode.

  ttft_ms   = pixel tensors -> first generated token (generate(max_new_tokens=1); for the
              hybrid this includes the extra high-res ViT pass)
  vision_ms = time spent inside vision tower forward calls during that same call
  Preprocessing (CPU) is reported separately and is not part of TTFT.

Usage: python scripts/15_latency_hooks.py [--n 20] [--out /workspace/results/latency_v2]
"""
import argparse, json, os, statistics, sys, time
import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from merger.modules import build_merger  # noqa: E402
from merger.patch_gemma import HybridPatch, set_pooling_kernel, token_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20, help="items per dataset")
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--out", default="/workspace/results/latency_v2")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID = "google/gemma-4-E4B-it"
SUFFIX = "\nAnswer the question using a single word or phrase."
SETTINGS = [("stock-140", 140, 3), ("stock-280", 280, 3), ("stock-560", 560, 3),
            ("armA-6x6", 140, 6), ("hybrid", 140, 3)]

proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
patch = HybridPatch(model, build_merger("H").cuda().eval())  # merger at init: same compute as trained
vt = model.model.vision_tower
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)

clock = {"t": 0.0, "acc": 0.0}


def _pre(m, a, kw):
    torch.cuda.synchronize(); clock["t"] = time.perf_counter()


def _post(m, a, kw, out):
    torch.cuda.synchronize(); clock["acc"] += time.perf_counter() - clock["t"]


vt.register_forward_pre_hook(_pre, with_kwargs=True)
vt.register_forward_hook(_post, with_kwargs=True)

items = []
for cfg in ["InfographicVQA", "DocVQA"]:
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", cfg, split="validation", streaming=True)):
        if j >= args.n: break
        items.append((cfg, ex["image"].convert("RGB"), ex["question"]))
print(f"loaded {len(items)} items", flush=True)


def prepare(name, mst, k, img, q):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    t = time.perf_counter()
    b = proc(text=[prompt], images=[[img]], max_soft_tokens=mst, pooling_kernel_size=k, return_tensors="pt").to("cuda")
    hi = None
    if name == "hybrid":
        h = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt")
        if token_grid(h["image_position_ids"][0], 6) == token_grid(b["image_position_ids"][0], 3):
            hi = (h["pixel_values"].cuda(), h["image_position_ids"].cuda())
    return b, hi, (time.perf_counter() - t) * 1e3


def once(k, b, hi):
    clock["acc"] = 0.0
    with torch.no_grad():
        torch.cuda.synchronize(); t0 = time.perf_counter()
        if hi is not None:
            set_pooling_kernel(model, 6); patch.mode = "capture"
            vt(pixel_values=hi[0], pixel_position_ids=hi[1])
            set_pooling_kernel(model, 3); patch.mode = "hybrid"
        else:
            set_pooling_kernel(model, k); patch.mode = "stock"
        model.generate(**b, max_new_tokens=1, do_sample=False)
        torch.cuda.synchronize(); ttft = time.perf_counter() - t0
    patch.mode, patch.hi = "stock", None
    return ttft * 1e3, clock["acc"] * 1e3


def run(name, mst, k, img, q):
    b, hi, prep = prepare(name, mst, k, img, q)
    cold, warm = once(k, b, hi), once(k, b, hi)
    return {"prep_ms": prep, "ttft_cold_ms": cold[0], "vision_cold_ms": cold[1],
            "ttft_ms": warm[0], "vision_ms": warm[1],
            "image_tokens": int((b["input_ids"] == img_tok).sum()),
            "patches": int((b["image_position_ids"][0] != -1).all(-1).sum())
                       + (int((hi[1][0] != -1).all(-1).sum()) if hi is not None else 0)}


for name, mst, k in SETTINGS:  # warm-up
    for cfg, img, q in items[: args.warmup]:
        run(name, mst, k, img, q)

rec = {name: [] for name, _, _ in SETTINGS}
for i, (cfg, img, q) in enumerate(items):
    order = SETTINGS[i % len(SETTINGS):] + SETTINGS[: i % len(SETTINGS)]  # rotate the order per item
    for name, mst, k in order:
        r = run(name, mst, k, img, q); r["ds"] = cfg
        rec[name].append(r)
json.dump(rec, open(os.path.join(args.out, "latency_raw.json"), "w"))

med = statistics.median
lines = [f"Latency v2 (vision timed inside TTFT), {torch.cuda.get_device_name(0)}, bs 1, {len(items)} items "
         f"({args.n} InfoVQA + {args.n} DocVQA val), {args.warmup} warm-ups, medians of the second of two "
         f"back-to-back runs; git {os.environ.get('GIT_COMMIT', 'unknown')}", ""]
for scope in ["all", "InfographicVQA", "DocVQA"]:
    lines += [f"### {scope}", "",
              "| Setting | Image tokens | ViT patches | TTFT ms | Vision ms | LLM + rest ms | Vision share "
              "| TTFT ms, first run | Preprocess ms |", "|---|---|---|---|---|---|---|---|---|"]
    for name, _, _ in SETTINGS:
        x = [r for r in rec[name] if scope == "all" or r["ds"] == scope]
        t, v = med([r["ttft_ms"] for r in x]), med([r["vision_ms"] for r in x])
        lines.append(f"| {name} | {med([r['image_tokens'] for r in x]):.0f} | {med([r['patches'] for r in x]):.0f} "
                     f"| {t:.1f} | {v:.1f} | {med([r['ttft_ms'] - r['vision_ms'] for r in x]):.1f} | {v / t:.0%} "
                     f"| {med([r['ttft_cold_ms'] for r in x]):.1f} | {med([r['prep_ms'] for r in x]):.1f} |")
    lines.append("")
open(os.path.join(args.out, "latency.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
os._exit(0)
