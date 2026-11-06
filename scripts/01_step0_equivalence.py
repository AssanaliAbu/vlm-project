"""Step-0 equivalence (hard rule 2; tolerance decided 2026-11-05, see notes/decisions.md).

At init every merger must equal plain k x k average pooling:
  1. fp32: the residual is bitwise zero, and the patched pooler output is bitwise equal to
     unpatched Gemma's.
  2. fp32: per-token relative L2 < 1e-5 vs an independent fp32 avg_pool2d of the encoder output.
  3. bf16: patched == unpatched pooler output, bitwise.
  4. (--full) bf16 full model: identical greedy answers, patched-at-init vs unpatched, on real items.

Usage:  python scripts/01_step0_equivalence.py --arm B [--full N]
Parts 1-3 load only the vision tower (~0.7 GB fp32), so they run alongside other GPU jobs.
"""
import argparse, glob, os, sys, types
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from merger.modules import build_merger, n_trainable  # noqa: E402
from merger.patch_gemma import MergerPatch  # noqa: E402

MID = "google/gemma-4-E4B-it"
ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="B")
ap.add_argument("--full", type=int, default=0, help="also run N real items through the full bf16 model")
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
    tall = doc.resize((500, 2000))
    return {"doc": doc, "noise": noise, "tall": tall}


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
    # MergerPatch expects model.model.vision_tower and model.config.vision_config
    return types.SimpleNamespace(model=types.SimpleNamespace(vision_tower=vt), config=cfg), vt


proc = AutoProcessor.from_pretrained(MID)
merger = build_merger(args.arm).cuda()
print(f"arm {args.arm}: trainable params = {n_trainable(merger):,}", flush=True)
imgs = test_images()
settings = [(140, 6), (560, 3)]

for dtype in (torch.float32, torch.bfloat16):
    shell, vt = load_vision_tower(dtype)
    cap = {}
    h_pool = vt.pooler.register_forward_hook(lambda m, i, o: cap.__setitem__("pool", o[0].detach().clone()))
    h_enc = vt.encoder.register_forward_hook(lambda m, i, o: cap.__setitem__("enc", o.last_hidden_state.detach()))
    for (mst, k) in settings:
        shell.config.vision_config.pooling_kernel_size = k
        vt.config.pooling_kernel_size = k
        for name, img in imgs.items():
            b = proc.image_processor(images=[img], max_soft_tokens=mst, pooling_kernel_size=k, return_tensors="pt")
            pv, pp = b["pixel_values"].cuda(), b["image_position_ids"].cuda()
            with torch.no_grad():
                vt(pixel_values=pv, pixel_position_ids=pp); stock = cap["pool"]; enc = cap["enc"][0].float()
                patch = MergerPatch(shell, merger)
                vt(pixel_values=pv, pixel_position_ids=pp); patched = cap["pool"]
                patch.remove()
            tag = f"{str(dtype).split('.')[-1]} k={k} {name}"
            check(f"{tag}: patched == stock (bitwise)", torch.equal(stock, patched))
            if dtype == torch.float32:
                valid = (pp[0] != -1).all(-1); p = pp[0][valid]
                W, H = int(p[:, 0].max()) + 1, int(p[:, 1].max()) + 1
                grid = enc[: H * W].reshape(H, W, -1)[None]
                avg = F.avg_pool2d(grid.permute(0, 3, 1, 2), k).permute(0, 2, 3, 1)
                with torch.no_grad():
                    res = merger.residual(grid, avg, k)
                check(f"{tag}: residual bitwise zero", bool((res == 0).all()))
                ref = avg.reshape(-1, avg.shape[-1]) * (768 ** 0.5)
                got = patched[0, : ref.shape[0]]
                rel = ((got - ref).norm(dim=-1) / ref.norm(dim=-1)).max().item()
                check(f"{tag}: rel L2 vs fp32 avg_pool2d < 1e-5", rel < 1e-5, f"(max {rel:.2e})")
    h_pool.remove(); h_enc.remove()
    del vt, shell; torch.cuda.empty_cache()

if args.full:
    from datasets import load_dataset
    from transformers import Gemma4ForConditionalGeneration
    from merger.patch_gemma import set_pooling_kernel
    model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
    ds = load_dataset("lmms-lab/DocVQA", "InfographicVQA", split="validation", streaming=True)
    same = 0
    for j, ex in enumerate(ds):
        if j >= args.full: break
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ex["question"]
                 + "\nAnswer the question using a single word or phrase."}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        b = proc(text=[prompt], images=[[ex["image"].convert("RGB")]], max_soft_tokens=140,
                 pooling_kernel_size=6, return_tensors="pt").to("cuda")
        set_pooling_kernel(model, 6)
        outs = []
        for use in (False, True):
            patch = MergerPatch(model, merger) if use else None
            with torch.no_grad():
                o = model.generate(**b, max_new_tokens=32, do_sample=False)
            outs.append(o[0, b["input_ids"].shape[1]:].tolist())
            if patch: patch.remove()
        same += outs[0] == outs[1]
    check(f"full model bf16: identical greedy outputs at init ({same}/{args.full})", same == args.full)
    set_pooling_kernel(model, 3)

print("STEP-0", "PASSED" if ok else "FAILED", flush=True)
os._exit(0 if ok else 1)
