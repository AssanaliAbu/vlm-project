"""Attention-selected sharp rows on the FULL validation sets (no oracle, no OCR, no training).

Follow-up to G2 (scripts/20). For every validation question of InfographicVQA and DocVQA:
Gemma reads the blurry Stock-140 page and the question; the rows with the most LLM attention are
encoded sharply (ViT pass over those rows only) and given to Gemma before the question (default;
G2 showed that rows appended after the question are read worse), then Gemma answers. The attention kind, layers and selection rule are fixed on the
command line from the G2 calibration (never tuned on these runs). The same script also answers
from the blurry page alone ("coarse") in the same run, for paired comparisons. Non-thinking,
greedy, same prompt and ANLS as every earlier run. The model runs with eager attention.

Saved per question: both predictions, the selected rows, token and patch counts, and the
per-layer row attention (raw and relative) for later analysis.

Usage: python scripts/22_attention_full_eval.py --out /workspace/results/attn_full [--n 0] \
           --spec name=attn-gen29-band3-before,kind=gen,layers=29,select=band3,place=before \
           --spec name=attn-rel29-band3-repeat,kind=rel,layers=29,select=band3,place=repeat
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from merger.mixed import (Injector, anls, batch, encode, encode_sparse, fine_list_rows,  # noqa: E402
                          row_attention, select_rows, with_spans)
from merger.patch_gemma import set_pooling_kernel, token_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--spec", action="append", required=True,
                help="one setting, repeatable: name=...,kind=raw|rel|gen|relgen,layers=29+35,select=band3,place=before|after|repeat. "
                     "raw/rel read attention at the last question token, gen/relgen at the last prompt token. "
                     "place: sharp rows before the question (two passes in deployment), after it (one pass; reads "
                     "worse, G2), or after it with the question repeated (one pass, G2b)")
ap.add_argument("--datasets", nargs="+", default=["InfographicVQA", "DocVQA"])
ap.add_argument("--out", default="/workspace/results/attn_full")
ap.add_argument("--n", type=int, default=0, help="questions per dataset (0 = full validation set)")
ap.add_argument("--no_coarse", action="store_true", help="skip the same-run blurry-only answer")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
SPECS = []
for sp in args.spec:
    d = dict(kv.split("=", 1) for kv in sp.split(","))
    assert d["kind"] in ("raw", "rel", "gen", "relgen") and d["place"] in ("before", "after", "repeat"), sp
    SPECS.append({"name": d["name"], "kind": d["kind"], "layers": [int(x) for x in d["layers"].split("+")],
                  "select": d["select"], "place": d["place"]})

MID = "google/gemma-4-E4B-it"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda",
                                                       attn_implementation="eager").eval()
model.requires_grad_(False)
set_pooling_kernel(model, 3)
vt, dev = model.model.vision_tower, "cuda"
inj = Injector(model)
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
COARSE = "coarse-eager"
LAYOUT = {"before": ("image", "image", "text"), "repeat": ("image", "text", "image", "text")}


@torch.no_grad()
def answer(text_inputs, real, token_sets):
    kw = dict(text_inputs)
    kw["pixel_values"], kw["image_position_ids"] = real["pixel_values"], real["image_position_ids"]
    inj.feats = inj.project(token_sets)
    try:
        o = model.generate(**kw, max_new_tokens=32, do_sample=False)
    finally:
        inj.feats = None
    return proc.decode(o[0, kw["input_ids"].shape[1]:], skip_special_tokens=True).strip()


pred_path = os.path.join(args.out, "preds_full.jsonl")
done = set()
if os.path.exists(pred_path):
    done = {(r["ds"], r["qid"], r["setting"]) for r in map(json.loads, open(pred_path))}
fout = open(pred_path, "a")
att_store, t0, n_q, n_misaligned = {}, time.time(), 0, 0
print(f"settings: {json.dumps(SPECS)}; git {os.environ.get('GIT_COMMIT', 'unknown')}", flush=True)
for ds in args.datasets:
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
        if args.n and j >= args.n: break
        qid, q, golds = str(ex["questionId"]), ex["question"], list(ex["answers"])
        want = [s for s in ([] if args.no_coarse else [COARSE]) + [sp["name"] for sp in SPECS] if (ds, qid, s) not in done]
        if not want: continue
        img = ex["image"].convert("RGB")
        b1 = batch(proc, q, [img], ("image", "text"))
        hi = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt").to(dev)
        w, h = token_grid(b1["image_position_ids"][0], 3)
        aligned = token_grid(hi["image_position_ids"][0], 3) == (2 * w, 2 * h)
        n_misaligned += not aligned
        C = encode(vt, b1["pixel_values"], b1["image_position_ids"])
        n_lo = int((b1["image_position_ids"][0] != -1).all(-1).sum())
        ti1 = with_spans(b1, [w * h], img_tok)
        base = {"ds": ds, "qid": qid, "question": q, "answers": golds, "lo_patches": n_lo}
        if COARSE in want:
            pred = answer(ti1, b1, [C])
            fout.write(json.dumps({**base, "setting": COARSE, "pred": pred, "anls": anls(pred, golds), "rows": [],
                                   "n_image_tokens": w * h, "hi_patches": 0}) + "\n")
        att, layouts, sharp = None, {}, {}
        for sp in SPECS:
            if sp["name"] not in want: continue
            rows = []
            if aligned:
                if att is None:
                    layouts["after"] = batch(proc, q, [img, img], ("image", "text", "image"))
                    att, _, _ = row_attention(model, inj, b1, layouts["after"], C, w, h, img_tok)
                    att_store[f"{ds}__{qid}"] = torch.stack([att[k] for k in ("raw", "rel", "gen", "relgen")]).numpy().astype(np.float16)
                rows = select_rows(att[sp["kind"]][sp["layers"]].mean(0), sp["select"])
                if tuple(rows) not in sharp:
                    sharp[tuple(rows)] = encode_sparse(vt, hi["pixel_values"], hi["image_position_ids"], fine_list_rows(rows, w), 6 * w)
                if sp["place"] not in layouts:
                    layouts[sp["place"]] = batch(proc, q, [img, img], LAYOUT[sp["place"]])
                S = sharp[tuple(rows)]
                ti, sets = with_spans(layouts[sp["place"]], [w * h, S.shape[0]], img_tok), [C, S]
            else:  # grids do not line up (not seen so far): fall back to the blurry page
                ti, sets = ti1, [C]
            pred = answer(ti, b1, sets)
            fout.write(json.dumps({**base, "setting": sp["name"], "pred": pred, "anls": anls(pred, golds),
                                   "rows": rows, "grid": [w, h], "applied": bool(aligned),
                                   "n_image_tokens": int((ti["input_ids"] == img_tok).sum()),
                                   "n_prompt_tokens": int(ti["input_ids"].shape[1]),
                                   "hi_patches": 36 * w * len(rows)}) + "\n")
        fout.flush(); n_q += 1
        if n_q % 200 == 0:
            print(f"[{n_q}] {ds} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.2f} s/question)", flush=True)
            np.savez_compressed(os.path.join(args.out, "row_attention_full.npz"), **att_store)
fout.close()
np.savez_compressed(os.path.join(args.out, "row_attention_full.npz"), **att_store)
print(f"questions: {n_q}, grids not aligned: {n_misaligned}, {time.time() - t0:.0f}s", flush=True)
print("DONE", flush=True)
os._exit(0)
