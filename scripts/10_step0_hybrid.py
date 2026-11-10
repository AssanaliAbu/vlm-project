"""Step-0 equivalence for the hybrid pilot (hard rule 2), base = STOCK-140 tokens.

Hybrid = low-res image (max_soft_tokens=140, 3x3 pool; exactly stock-140) + a zero-init residual
read from the high-res encoding of the same image (max_soft_tokens=140 with k=6 -> 5,040 patches).
At init it must equal stock-140:
  1. fp32 + bf16: hybrid pooler output == stock low-res pooler output, bitwise.
  2. fp32: the residual is bitwise zero.
  3. the high-res patch grid is exactly 6x the low-res token grid (needed to align the windows).
  4. liveness: after perturbing W_o the output differs (the residual path is connected).
  5. (--mix DIR) grid alignment on N real training images (processor only).
  6. (--full N) bf16 full model: identical greedy answers, hybrid-at-init vs stock-140.

Usage: python scripts/10_step0_hybrid.py --arm H [--mix /workspace/data/mix_quick] [--full 20]
"""
import argparse, glob, json, os, sys, types
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from merger.modules import build_merger, n_trainable  # noqa: E402
from merger.patch_gemma import HybridPatch, _grid_from_positions, token_grid  # noqa: E402

MID = "google/gemma-4-E4B-it"
ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="H")
ap.add_argument("--mix", default="")
ap.add_argument("--n_align", type=int, default=300)
ap.add_argument("--full", type=int, default=0)
args = ap.parse_args()
torch.manual_seed(0)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def test_images():
    doc = Image.new("RGB", (1000, 750), "white"); d = ImageDraw.Draw(doc)
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    for i, t in enumerate(["INVOICE #48213", "TOTAL DUE: $24.74", "Pay to: Northwind"]):
        d.text((40, 40 + i * 40), t, fill="black", font=f)
    g = torch.Generator().manual_seed(0)
    noise = Image.fromarray((torch.rand(900, 1400, 3, generator=g) * 255).byte().numpy())
    return {"doc": doc, "noise": noise, "tall": doc.resize((500, 2000))}


def load_vision_tower(dtype):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel
    cfg = AutoConfig.from_pretrained(MID)
    vt = Gemma4VisionModel(cfg.vision_config)
    snap = glob.glob(os.path.expanduser(os.environ.get("HF_HOME", "~/.cache/huggingface"))
                     + "/hub/models--google--gemma-4-E4B-it/snapshots/*/model.safetensors")[0]
    sd = {}
    with safe_open(snap, "pt") as f:
        for key in f.keys():
            if key.startswith("model.vision_tower."):
                sd[key[len("model.vision_tower."):]] = f.get_tensor(key)
    missing, unexpected = vt.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"vision tower load: missing={missing[:5]} unexpected={unexpected[:5]}")
    vt = vt.to("cuda", dtype).eval().requires_grad_(False)
    return types.SimpleNamespace(model=types.SimpleNamespace(vision_tower=vt), config=cfg), vt


def ip(proc, img, k):  # rule 6: both kwargs explicit on every call
    b = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=k, return_tensors="pt")
    return b["pixel_values"].cuda(), b["image_position_ids"].cuda()


proc = AutoProcessor.from_pretrained(MID)
merger = build_merger(args.arm).cuda()
print(f"hybrid arm {args.arm}: trainable params = {n_trainable(merger):,}", flush=True)

for dtype in (torch.float32, torch.bfloat16):
    shell, vt = load_vision_tower(dtype)
    cap = {}
    hook = vt.pooler.register_forward_hook(lambda m, i, o: cap.__setitem__("pool", o[0].detach().clone()))
    for name, img in test_images().items():
        (pv_lo, pp_lo), (pv_hi, pp_hi) = ip(proc, img, 3), ip(proc, img, 6)
        tag = f"{str(dtype).split('.')[-1]} {name}"
        check(f"{tag}: high-res grid == 6 x token grid", token_grid(pp_hi[0], 6) == token_grid(pp_lo[0], 3),
              f"(tokens {token_grid(pp_lo[0], 3)}, patches lo {int((pp_lo[0] != -1).all(-1).sum())} "
              f"hi {int((pp_hi[0] != -1).all(-1).sum())})")
        with torch.no_grad():
            vt.config.pooling_kernel_size = 3
            vt(pixel_values=pv_lo, pixel_position_ids=pp_lo); stock = cap["pool"]
            patch = HybridPatch(shell, merger)
            vt.config.pooling_kernel_size = 6; patch.mode = "capture"
            vt(pixel_values=pv_hi, pixel_position_ids=pp_hi)
            vt.config.pooling_kernel_size = 3; patch.mode = "hybrid"
            vt(pixel_values=pv_lo, pixel_position_ids=pp_lo); hyb = cap["pool"]
            check(f"{tag}: hybrid == stock-140 pooler output (bitwise)", torch.equal(stock, hyb))
            if dtype == torch.float32:
                hi_h, hi_pos, hi_pad = patch.hi
                grid, _, _ = _grid_from_positions(hi_h[0], hi_pos[0], ~hi_pad[0])
                w, h = token_grid(pp_lo[0], 3)
                base = (stock[0, : h * w] / 768 ** 0.5).reshape(1, h, w, -1)
                res = merger.residual(grid[None].float(), base, 6)
                check(f"{tag}: residual bitwise zero", bool((res == 0).all()))
                saved = merger.w_o.weight.clone()
                torch.nn.init.normal_(merger.w_o.weight, std=0.02)
                vt(pixel_values=pv_lo, pixel_position_ids=pp_lo)
                check(f"{tag}: residual path is live (perturbed W_o changes the output)",
                      not torch.equal(stock, cap["pool"]))
                merger.w_o.weight.copy_(saved)
            patch.remove()
    hook.remove(); del vt, shell; torch.cuda.empty_cache()

if args.mix:
    rows = [json.loads(l) for l in open(os.path.join(args.mix, "manifest.jsonl"))][: args.n_align]
    bad = 0
    for r in rows:
        img = Image.open(os.path.join(args.mix, r["image"])).convert("RGB")
        lo = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
        hi = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt")
        bad += token_grid(hi["image_position_ids"][0], 6) != token_grid(lo["image_position_ids"][0], 3)
    check(f"grid alignment on {len(rows)} training images", bad == 0, f"({bad} misaligned)")

if args.full:
    from datasets import load_dataset
    from transformers import Gemma4ForConditionalGeneration
    from merger.patch_gemma import set_pooling_kernel
    model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
    patch = HybridPatch(model, merger)
    ds = load_dataset("lmms-lab/DocVQA", "InfographicVQA", split="validation", streaming=True)
    same = 0
    for j, ex in enumerate(ds):
        if j >= args.full: break
        img = ex["image"].convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ex["question"]
                 + "\nAnswer the question using a single word or phrase."}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        b = proc(text=[prompt], images=[[img]], max_soft_tokens=140, pooling_kernel_size=3,
                 return_tensors="pt").to("cuda")
        pv_hi, pp_hi = ip(proc, img, 6)
        outs = []
        with torch.no_grad():
            set_pooling_kernel(model, 3); patch.mode = "stock"
            outs.append(model.generate(**b, max_new_tokens=32, do_sample=False)[0].tolist())
            set_pooling_kernel(model, 6); patch.mode = "capture"
            model.model.vision_tower(pixel_values=pv_hi, pixel_position_ids=pp_hi)
            set_pooling_kernel(model, 3); patch.mode = "hybrid"
            outs.append(model.generate(**b, max_new_tokens=32, do_sample=False)[0].tolist())
        patch.mode, patch.hi = "stock", None
        same += outs[0] == outs[1]
    check(f"full model bf16: identical greedy outputs at init ({same}/{args.full})", same == args.full)

print("STEP-0 HYBRID", "PASSED" if ok else "FAILED", flush=True)
os._exit(0 if ok else 1)
