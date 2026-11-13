"""Two probes on top of the action tables (scripts/30), frozen Gemma 4 E4B, nothing trained.
Decision rule: notes/decisions.md, "Selector ceiling" (2026-11-13).

 1. PLACEBO: how much of the "best band" ceiling of the tables is luck? For each question, K
    bands of sharp rows are taken from ANOTHER page (resized to this page's size, so the token
    geometry is identical) and placed exactly as real sharp rows are. They carry sharp but
    irrelevant text. The best answer over the K placebo bands is the null ceiling: what a maximum
    over K tries gains with no relevant information. The real ceiling's excess over it is the
    part a selector could capture.
 2. RECALL: does sharpening more rows from the attention ranking help? Two non-overlapping
    3-row bands, and one band of 5 or 6 rows, chosen by the same layer-29 attention that picks
    the single band (read from the stored first-look features).
Questions: every --every-th row of a validation table. Layout as F10: [page, sharp rows, question].

Usage: python scripts/33_placebo_recall.py --table DIR/val_docvqa --source val:DocVQA --out DIR [--n 500]
"""
import argparse, json, os, sys, time

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.mixed import Injector, anls, batch, fine_list_rows, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True, help="folder with table.jsonl and feat_*.npz for this source")
ap.add_argument("--source", required=True, help="val:DocVQA | val:InfographicVQA")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--every", type=int, default=5)
ap.add_argument("--k", type=int, default=8, help="placebo bands per question")
ap.add_argument("--max-new", type=int, default=32)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID, dev, ROWS = "google/gemma-4-E4B-it", "cuda", 3
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()
core, vt = model.model, model.model.vision_tower
inj = Injector(model)
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
print(json.dumps({"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "args": vars(args)}), flush=True)

T = {r["qid"]: r for r in map(json.loads, open(os.path.join(args.table, "table.jsonl")))}
feats = {}


def attention_rows(src, qid, shard):
    """Row scores [h] of the layer-29 attention (mean over heads, summed over columns), as F10."""
    if shard not in feats:
        feats.clear(); feats[shard] = np.load(os.path.join(args.table, f"feat_{shard:04d}.npz"))
    a = feats[shard][f"{src}__{qid}__att"].astype(np.float32)[1]          # layers (23, 29, 35, 41) -> 29
    r = a.mean(0).sum(-1)
    return r / max(r.sum(), 1e-9)


def best_window(r, k):
    k = min(k, len(r))
    s = int(np.argmax([r[i:i + k].sum() for i in range(len(r) - k + 1)]))
    return list(range(s, s + k))


def two_bands(r):
    first = best_window(r, ROWS)
    rest = [(r[i:i + ROWS].sum(), i) for i in range(len(r) - ROWS + 1) if i + ROWS <= first[0] or i >= first[-1] + 1]
    if not rest: return None
    second = max(rest)[1]
    return sorted(first + list(range(second, second + ROWS)))


@torch.no_grad()
def sharp(hi, w, row_sets):
    """Sparse ViT pass for several row sets of equal size -> [len(row_sets), rows * 4w, 2560] (projected)."""
    wp = 6 * w
    idx = torch.tensor([[(3 * fy + dy) * wp + (3 * fx + dx) for fy, fx in fine_list_rows(rows, w)
                         for dy in range(3) for dx in range(3)] for rows in row_sets], device=dev)
    pv, pos = hi["pixel_values"][0][idx], hi["image_position_ids"][0][idx]
    pad = torch.zeros(idx.shape, dtype=torch.bool, device=dev)
    emb = vt.patch_embedder(pv, pos, pad)
    hs = vt.encoder(inputs_embeds=emb, attention_mask=~pad, pixel_position_ids=pos).last_hidden_state
    t = (hs.float().reshape(len(row_sets), -1, 9, hs.shape[-1]).mean(2) * vt.pooler.root_hidden_size).to(emb.dtype)
    return core.embed_vision(inputs_embeds=t)


@torch.no_grad()
def answers(ti, feats_, b1):
    B = feats_.shape[0]
    kw = {k: (v if B == 1 else v.repeat(B, 1)) for k, v in ti.items()}
    kw["pixel_values"], kw["image_position_ids"] = b1["pixel_values"], b1["image_position_ids"]
    inj.feats = [feats_.reshape(-1, feats_.shape[-1])]
    try:
        o = model.generate(**kw, max_new_tokens=args.max_new, do_sample=False)
    finally:
        inj.feats = None
    n = ti["input_ids"].shape[1]
    return [proc.decode(o[i, n:], skip_special_tokens=True).strip() for i in range(B)]


name = args.source.split(":", 1)[1]
path = os.path.join(args.out, "probe.jsonl")
done = {r["qid"] for r in map(json.loads, open(path))} if os.path.exists(path) else set()
fout = open(path, "a")
others, n_q, t0, agg = [], 0, time.time(), {}
for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", name, split="validation", streaming=True)):
    qid = str(ex["questionId"])
    img = ex["image"].convert("RGB")
    if j % 7 == 0: others = (others + [img])[-6:]                 # a small pool of other pages for the placebo
    if qid not in T or j % args.every: continue
    if n_q >= args.n: break
    row = T[qid]
    if qid in done or not row["bands"]: continue
    q, golds = ex["question"], list(ex["answers"])
    w, h = row["grid"]
    b1 = batch(proc, q, [img], ("image", "text"))
    assert token_grid(b1["image_position_ids"][0], 3) == (w, h), "grid differs from the table"
    hi = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt").to(dev)
    other = next((o for o in others if o.size != img.size), None)
    rec = {"src": row["src"], "qid": qid, "grid": [w, h], "coarse": row["coarse"]["anls"],
           "attn": next(b["anls"] for b in row["bands"] if b["start"] == row["attn_start"]),
           "best": max(b["anls"] for b in row["bands"]), "n_bands": len(row["bands"])}
    with torch.no_grad():
        C = core.embed_vision(inputs_embeds=vt(pixel_values=b1["pixel_values"], pixel_position_ids=b1["image_position_ids"])
                              .last_hidden_state.reshape(1, w * h, -1))
    lay = batch(proc, q, [img, img], ("image", "image", "text"))
    # 1. placebo bands from another page, at K evenly spaced positions
    if other is not None:
        ph = proc.image_processor(images=[other.resize(img.size)], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt").to(dev)
        if token_grid(ph["image_position_ids"][0], 3) == (2 * w, 2 * h):
            starts = sorted({round(i * (h - ROWS) / max(1, args.k - 1)) for i in range(args.k)})
            S = sharp(ph, w, [list(range(s, s + ROWS)) for s in starts])
            ti = with_spans(lay, [w * h, 4 * w * ROWS], img_tok)
            preds = answers(ti, torch.cat([C.expand(len(starts), -1, -1), S], 1), b1)
            rec["placebo"] = [{"start": s, "pred": p, "anls": anls(p, golds)} for s, p in zip(starts, preds)]
    # 2. more rows from the attention ranking
    r = attention_rows(row["src"], qid, row["shard"])
    assert len(r) == h
    rec["attn_start_reproduced"] = best_window(r, ROWS)[0] == row["attn_start"]   # float16 storage can flip a near-tie
    probes = {"two_bands": two_bands(r), "band5": best_window(r, 5), "band6": best_window(r, 6)}
    rec["recall"] = {}
    for pname, rows in probes.items():
        if rows is None: continue
        S = sharp(hi, w, [rows])
        ti = with_spans(lay, [w * h, 4 * w * len(rows)], img_tok)
        p = answers(ti, torch.cat([C, S], 1), b1)[0]
        rec["recall"][pname] = {"rows": rows, "pred": p, "anls": anls(p, golds), "tokens": w * h + 4 * w * len(rows)}
    fout.write(json.dumps(rec) + "\n"); fout.flush(); n_q += 1
    for k_, v in (("page", rec["coarse"]), ("attention band", rec["attn"]), ("best band", rec["best"])): agg.setdefault(k_, []).append(v)
    if "placebo" in rec:
        pl = [x["anls"] for x in rec["placebo"]]
        agg.setdefault("placebo mean", []).append(sum(pl) / len(pl)); agg.setdefault("placebo best", []).append(max(pl))
        agg.setdefault("page | placebo subset", []).append(rec["coarse"]); agg.setdefault("best band | placebo subset", []).append(rec["best"])
    for pname, v in rec["recall"].items(): agg.setdefault(pname, []).append(v["anls"])
    if n_q % 50 == 0:
        print(f"[{n_q}] {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.2f} s/question) | "
              + "; ".join(f"{k_} {sum(v) / len(v):.3f} (n={len(v)})" for k_, v in agg.items()), flush=True)
fout.close()
print("FINAL " + "; ".join(f"{k_} {sum(v) / len(v):.3f} (n={len(v)})" for k_, v in agg.items()), flush=True)
print("DONE", flush=True)
os._exit(0)
