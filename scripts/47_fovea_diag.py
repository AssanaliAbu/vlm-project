"""Diagnostics for the fovea gate (2026-11-16), NOT part of the gate's rule: is the collapse of the
uniform mid-stack merge a code error or a property of the frozen encoder?

On the smoke questions (InfoVQA j % 5 == 2, DocVQA j % 10 == 5):
  1. sweep of the merge layer L in {0, 2, 4, 8, 12, 14, 15, 16} for the uniform merge (f = 0):
     cosine of the page tokens to the unmerged page tokens (mean of the 36 final patches), and
     hidden-state norm statistics at layer L (all patches vs merged 2x2 means);
  2. answers for u_L12 / u_L14 / u_L15 (should approach the unmerged page) and Stock-280;
  3. two variants, diagnostic only: (a) merged tokens at HALVED coordinates (a native half-resolution
     grid, uniform merge only); (b) proportional attention (ToMe, Bolya et al. 2023): log(4) added to
     the attention logits of every merged key, P+S with the attention oracle, L = 2 / 4, f = 0.25.
Usage: python scripts/47_fovea_diag.py --out DIR [--n 30]
"""
import argparse, json, math, os, sys, time, types

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration
from transformers.masking_utils import create_bidirectional_mask

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.fovea import Fovea, sharp_tokens, topk_cells  # noqa: E402
from merger.mixed import Injector, anls, image_runs, prompt_for, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill, Readout  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--max-new", type=int, default=32)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
MID, dev = "google/gemma-4-E4B-it", "cuda"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()
for p in model.parameters(): p.requires_grad_(False)
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
inj, fast, ro, fov = Injector(model), FastPrefill(lm), Readout(lm, 29), Fovea(vt)
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
TINY = Image.new("RGB", (96, 96), "white")
TEXT = ("input_ids", "attention_mask", "mm_token_type_ids")
print(json.dumps({"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "args": vars(args)}), flush=True)
proj = lambda x: core.embed_vision(inputs_embeds=x)
cos = lambda a, b: torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)


class Variant(Fovea):
    """Fovea with (a) halved coordinates for merged tokens or (b) proportional attention."""
    halve, prop = False, False

    def _run(self, hs, pos, lo, hi):
        if lo >= hi:
            return hs
        n = hs.shape[1]
        if self.prop and self.n_merged:
            bias = torch.zeros(1, 1, n, n, dtype=hs.dtype, device=hs.device)
            bias[..., n - self.n_merged:] = math.log(4.0)
            mask = bias
        else:
            mask = create_bidirectional_mask(config=self.enc.config, inputs_embeds=hs,
                                             attention_mask=torch.ones(hs.shape[:2], dtype=torch.bool, device=hs.device))
        if self.halve and self.n_merged:
            pos = pos.clone().float(); pos[:, n - self.n_merged:] = (pos[:, n - self.n_merged:] - 0.5) / 2
        pe = self.enc.rotary_emb(hs, pos)
        for layer in self.enc.layers[lo:hi]:
            hs = layer(hs, attention_mask=mask, position_embeddings=pe, position_ids=pos)
        return hs

    def suffix(self, hs, pos, Wp, Hp, L, keep, pos_rule="mean"):
        self.n_merged = int((~keep).sum()) * 9
        return super().suffix(hs, pos, Wp, Hp, L, keep, pos_rule)


var = Variant(vt)


def aligned(img):
    hi = proc.image_processor(images=[img], max_soft_tokens=280, pooling_kernel_size=6, return_tensors="pt")
    Wp, Hp = token_grid(hi["image_position_ids"][0], 1)
    return hi["pixel_values"][:, :Wp * Hp].to(dev), hi["image_position_ids"][:, :Wp * Hp].to(dev), Wp, Hp


@torch.no_grad()
def vis_trim(pv, pos, w, h):
    pad = torch.zeros(1, pv.shape[1], dtype=torch.bool, device=dev)
    hs = vt.encoder(inputs_embeds=vt.patch_embedder(pv, pos, pad), attention_mask=~pad, pixel_position_ids=pos).last_hidden_state
    return (hs.float().reshape(1, h, 3, w, 3, -1).mean((2, 4)).reshape(1, h * w, -1) * vt.pooler.root_hidden_size).to(hs.dtype)


def text_inputs(q, sizes):
    tb = proc(text=[prompt_for(proc, q, ("image",) * len(sizes) + ("text",))], images=[[TINY] * len(sizes)],
              max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}, (tb["pixel_values"].to(dev), tb["image_position_ids"].to(dev))


@torch.no_grad()
def generate(ti, pix, rows):
    B = len(rows)
    kw = {k: ti[k].repeat(B, 1) for k in TEXT if k in ti}
    inj.feats = [torch.cat(rows, 0)]
    try:
        o = model.generate(**kw, pixel_values=pix[0], image_position_ids=pix[1], max_new_tokens=args.max_new, do_sample=False)
    finally:
        inj.feats = None
    return [proc.decode(o[i, kw["input_ids"].shape[1]:], skip_special_tokens=True).strip() for i in range(B)]


@torch.no_grad()
def oracle(P, q, cw, ch):
    ti, pix = text_inputs(q, [4 * cw * ch])
    kw = {k: ti[k] for k in TEXT if k in ti}
    inj.feats = [P]; ro.on = True
    try:
        with fast(29):
            core(**kw, pixel_values=pix[0], image_position_ids=pix[1], use_cache=False)
    finally:
        inj.feats = None; ro.on = False
    s, e = image_runs(ti["input_ids"][0], img_tok)[0]
    return ro.att[0][:, s:e].float().mean(0).reshape(ch, 2, cw, 2).sum((1, 3)).cpu()


LS = [0, 2, 4, 8, 12, 14, 15, 16]
fout = open(os.path.join(args.out, "diag.jsonl"), "w")
agg, t0 = {}, time.time()
for ds, stride, off in (("InfographicVQA", 5, 2), ("DocVQA", 10, 5)):
    k = 0
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
        if k >= args.n: break
        if j % stride != off: continue
        k += 1
        img, q, golds = ex["image"].convert("RGB"), ex["question"], list(ex["answers"])
        rec = {"ds": ds, "qid": str(ex["questionId"]), "cos": {}, "norms": {}, "rows": {}}
        with torch.no_grad():
            pv, pos, Wp, Hp = aligned(img)
            cw, ch = Wp // 6, Hp // 6
            none, allk = torch.zeros(ch, cw, dtype=torch.bool), torch.ones(ch, cw, dtype=torch.bool)
            ideal = fov.suffix(fov.prefix(pv, pos, 0), pos, Wp, Hp, 0, allk)["page"]
            feats = {}
            for L in LS:
                pre = fov.prefix(pv, pos, L)
                out = fov.suffix(pre, pos, Wp, Hp, L, none)
                c = cos(out["page"], ideal)
                rec["cos"][f"u_L{L}"] = [float(c.mean()), float(c.min())]
                nr = pre[0].float().norm(dim=-1)
                mg = pre[0].float().reshape(ch * 3, 2, cw * 3, 2, -1).mean((1, 3)).norm(dim=-1).reshape(-1)
                rec["norms"][f"L{L}"] = {"patch_median": float(nr.median()), "patch_max": float(nr.max()),
                                         "patch_q999": float(nr.quantile(0.999)), "merged_median": float(mg.median()), "merged_max": float(mg.max())}
                if L in (4, 12, 14, 15):
                    feats[f"u_L{L}"] = proj(out["page"][None])[0]
                if L == 4:
                    var.halve = True
                    oh = var.suffix(pre, pos, Wp, Hp, 4, none)
                    var.halve = False
                    rec["cos"]["u_L4_halved"] = [float(cos(oh["page"], ideal).mean()), float(cos(oh["page"], ideal).min())]
                    feats["u_L4_halved"] = proj(oh["page"][None])[0]
            ti, pix = text_inputs(q, [cw * ch])
            names = list(feats)
            for nm, p in zip(names, generate(ti, pix, [feats[n] for n in names])):
                rec["rows"][nm] = {"pred": p, "anls": anls(p, golds)}
            b = proc(text=[prompt_for(proc, q, ("image", "text"))], images=[[img]], max_soft_tokens=280, pooling_kernel_size=3, return_tensors="pt").to(dev)
            w, h = token_grid(b["image_position_ids"][0], 3)
            p = generate(b, (b["pixel_values"], b["image_position_ids"]), [proj(vis_trim(b["pixel_values"][:, :9 * w * h], b["image_position_ids"][:, :9 * w * h], w, h))[0]])[0]
            rec["rows"]["stock280"] = {"pred": p, "anls": anls(p, golds)}
            # proportional attention, P+S, oracle cells
            P_a = proj(vis_trim(pv, pos, Wp // 3, Hp // 3))[0]
            keep = topk_cells(oracle(P_a, q, cw, ch), 0.25)
            rows, labels = [], []
            for L in (2, 4):
                pre = fov.prefix(pv, pos, L)
                for prop in (False, True):
                    var.prop = prop
                    o = var.suffix(pre, pos, Wp, Hp, L, keep)
                    var.prop = False
                    S = sharp_tokens(o, keep, "cells")
                    rows.append(proj(torch.cat([o["page"], S], 0)[None])[0]); labels.append(f"o_L{L}_f25" + ("_prop" if prop else ""))
                    rec["cos"][labels[-1] + "_page"] = [float(cos(o["page"], ideal).mean()), float(cos(o["page"], ideal).min())]
            ti2, pix2 = text_inputs(q, [cw * ch, 4 * int(keep.sum())])
            for nm, p in zip(labels, generate(ti2, pix2, rows)):
                rec["rows"][nm] = {"pred": p, "anls": anls(p, golds)}
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        for nm, v in rec["rows"].items(): agg.setdefault((ds, nm), []).append(v["anls"])
        for nm, v in rec["cos"].items(): agg.setdefault((ds, "cos " + nm), []).append(v[0])
print(f"{time.time() - t0:.0f}s", flush=True)
summary = {f"{d} | {n}": sum(v) / len(v) for (d, n), v in agg.items()}
json.dump(summary, open(os.path.join(args.out, "diag_summary.json"), "w"), indent=1)
for kk, v in summary.items(): print(f"{kk}: {v:.4f}", flush=True)
print("DONE", flush=True)
os._exit(0)
