"""Strict timing, reduced form (2026-11-14): time from the PIL image to the first generated token,
single requests, on distinct pages, the same optimisations for every arm. Frozen Gemma 4 E4B.

It repairs what the audit found in the latency gate (scripts/28, F12): preprocessing was not
timed, about 10 pages were used, the stock model had the wasteful Hugging Face vision path.

Arms (batch 1; one question per distinct page):
  stock-N/hf    processor -> model.generate(max_new_tokens=1): the untouched Hugging Face path.
  stock-N       processor -> trimmed vision path (valid patches only, reshape-mean pooling; F14)
                -> one forward with the KV-shared layers on the last position (src/merger/prefill.py).
  ours-K        two passes, K = 3 or 6 sharp page rows: processor at 140 and the high-resolution
                patch tensor -> trimmed ViT(140) -> pass 1 to layer 29 with the attention read-out
                -> sparse ViT over the K most attended rows -> pass 2 on [sharp rows, question]
                reusing pass 1's keys/values of the page prefix.
Stages are timed separately with GPU synchronisation: pre (CPU preprocessing and transfer),
vision, llm. Each item and arm is run --reps times; the median is kept.

Self-tests first (results in selftest.json):
  A  stock-N first token = the untouched model's first token;
  C  ours-K first token and chosen rows = a reference built the slow way (real two-image
     processor call, full forwards, no cache).

Usage: python scripts/38_strict_timing.py --out /workspace/results/strict_timing [--n 120]
"""
import argparse, hashlib, json, os, statistics, sys, time

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.mixed import Injector, batch, fine_list_rows, image_runs, prompt_for, select_rows, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill, Readout, crop_cache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=120, help="distinct pages per dataset")
ap.add_argument("--datasets", nargs="+", default=["InfographicVQA", "DocVQA"])
ap.add_argument("--budgets", type=int, nargs="+", default=[140, 280, 560, 1120])
ap.add_argument("--rows", type=int, nargs="+", default=[3, 6])
ap.add_argument("--layer", type=int, default=29)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--selftest", type=int, default=10)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID, dev = "google/gemma-4-E4B-it", "cuda"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
inj, fast, ro = Injector(model), FastPrefill(lm), Readout(lm, args.layer)
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
TINY = Image.new("RGB", (96, 96), "white")
TEXT = ("input_ids", "attention_mask", "mm_token_type_ids")
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "args": vars(args)}
print(json.dumps(meta), flush=True)


def sync():
    torch.cuda.synchronize(); return time.perf_counter()


def proj(x):
    return core.embed_vision(inputs_embeds=x)


@torch.no_grad()
def vis_trim(pv, pos, w, h):
    """Stock vision computation on the valid patches only -> [1, w*h, 768] (as banded-N-1 of scripts/32)."""
    n = 9 * w * h
    P, Q = pv[:, :n], pos[:, :n]
    pad = torch.zeros(1, n, dtype=torch.bool, device=dev)
    emb = vt.patch_embedder(P, Q, pad)
    hs = vt.encoder(inputs_embeds=emb, attention_mask=~pad, pixel_position_ids=Q).last_hidden_state
    return (hs.float().reshape(1, h, 3, w, 3, -1).mean((2, 4)).reshape(1, h * w, -1) * vt.pooler.root_hidden_size).to(emb.dtype)


@torch.no_grad()
def vis_sparse(hi_pv, hi_pos, rows, w):
    fl, wp = fine_list_rows(rows, w), 6 * w
    idx = torch.tensor([(3 * fy + dy) * wp + (3 * fx + dx) for fy, fx in fl for dy in range(3) for dx in range(3)], device=dev)
    pv, pos = hi_pv[:, idx], hi_pos[:, idx]
    pad = torch.zeros(1, idx.numel(), dtype=torch.bool, device=dev)
    emb = vt.patch_embedder(pv, pos, pad)
    hs = vt.encoder(inputs_embeds=emb, attention_mask=~pad, pixel_position_ids=pos).last_hidden_state
    return (hs.float().reshape(1, len(fl), 9, -1).mean(2) * vt.pooler.root_hidden_size).to(emb.dtype)


@torch.no_grad()
def run_llm(ti, feats, pix, mode, cache=None, use_cache=False, stop_after=None, head=True):
    kw = {k: ti[k] for k in TEXT if k in ti}
    kw["pixel_values"], kw["image_position_ids"] = pix
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        f = model if head else core
        if mode == "fast":
            with fast(stop_after):
                return f(**kw, past_key_values=cache, use_cache=use_cache)
        return f(**kw, past_key_values=cache, use_cache=use_cache)
    finally:
        inj.feats = None


def stock_inputs(img, q, N):
    return proc(text=[prompt_for(proc, q, ("image", "text"))], images=[[img]], max_soft_tokens=N,
                pooling_kernel_size=3, return_tensors="pt").to(dev)


@torch.no_grad()
def t_stock_hf(img, q, N):
    t0 = sync(); b = stock_inputs(img, q, N)
    t1 = sync(); tok = model.generate(**b, max_new_tokens=1, do_sample=False)[0, -1]
    t2 = sync()
    return {"pre": t1 - t0, "vision": 0.0, "llm": t2 - t1, "total": t2 - t0}, int(tok), None


@torch.no_grad()
def t_stock(img, q, N):
    t0 = sync(); b = stock_inputs(img, q, N)
    t1 = sync()
    w, h = token_grid(b["image_position_ids"][0], 3)
    T = vis_trim(b["pixel_values"], b["image_position_ids"], w, h)
    t2 = sync()
    tok = run_llm(b, proj(T), (b["pixel_values"], b["image_position_ids"]), "fast").logits[:, -1].argmax(-1)
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0}, int(tok), {"tokens": w * h}


def rows_from(att, span, w, h, K):
    s, e = span
    r = att[:, s:e].mean(0).reshape(h, w).sum(-1)
    return select_rows((r / r.sum().clamp_min(1e-9)).cpu(), f"band{K}")


@torch.no_grad()
def t_ours(img, q, K, reference=False, force_rows=None):
    """reference=True: the slow construction (real two-image processor call, full forwards, no cache)."""
    t0 = sync()
    b1 = stock_inputs(img, q, 140)
    hi = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt").to(dev)
    w, h = token_grid(b1["image_position_ids"][0], 3)
    n_rows = min(K, h); s = 4 * w * n_rows
    if reference:
        tb = batch(proc, q, [img, img], ("image", "image", "text"))
    else:   # the text layout does not depend on the image: tokenise it with two tiny placeholders
        tb = proc(text=[prompt_for(proc, q, ("image", "image", "text"))], images=[[TINY, TINY]], max_soft_tokens=140,
                  pooling_kernel_size=3, return_tensors="pt")
    ti2 = {k: v.to(dev) for k, v in with_spans(tb, [w * h, s], img_tok).items()}
    ids1, ids2 = b1["input_ids"][0], ti2["input_ids"][0]
    n = min(ids1.numel(), ids2.numel())
    d = (ids1[:n] != ids2[:n]).nonzero().flatten()
    P = int(d[0]) if d.numel() else n
    span = image_runs(ids1, img_tok)[0]
    assert span[1] <= P < ids1.numel() and int((ids2[P:] == img_tok).sum()) == s, (span, P, s)
    pix = (b1["pixel_values"], b1["image_position_ids"])
    t1 = sync()
    C = proj(vis_trim(*pix, w, h))
    t2 = sync()
    ro.on = True
    try:
        if reference:
            out = run_llm(b1, C, pix, "full", head=False)
        else:
            out = run_llm(b1, C, pix, "fast", stop_after=args.layer, head=False, use_cache=True)
    finally:
        ro.on = False
    rows = rows_from(ro.att[0], span, w, h, K)
    if force_rows is not None: rows = force_rows
    t3 = sync()
    S = proj(vis_sparse(hi["pixel_values"], hi["image_position_ids"], rows, w))
    t4 = sync()
    if reference:
        logits = run_llm(ti2, torch.cat([C, S], 1), pix, "full").logits[:, -1]
    else:
        suffix = {k: (torch.ones_like(v) if k == "attention_mask" else v[:, P:]) for k, v in ti2.items()}
        cache = crop_cache(out.past_key_values, ids1.numel() - P)
        logits = run_llm(suffix, S, pix, "fast", cache=cache, use_cache=True).logits[:, -1]
    tok = int(logits.argmax(-1))
    t5 = sync()
    return ({"pre": t1 - t0, "vision": (t2 - t1) + (t4 - t3), "llm": (t3 - t2) + (t5 - t4), "total": t5 - t0,
             "vis1": t2 - t1, "llm1": t3 - t2, "vis2": t4 - t3, "llm2": t5 - t4}, tok,
            {"tokens": w * h + s, "rows": rows, "prompt_tokens": int(ids2.numel())})


# ---------- data: one question per distinct page ----------
items, skipped = [], 0
for ds in args.datasets:
    seen, k = set(), 0
    for ex in load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True):
        if k >= args.n: break
        img = ex["image"].convert("RGB")
        key = hashlib.md5(img.resize((32, 32)).tobytes()).hexdigest()
        if key in seen: continue
        seen.add(key)
        b = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
        hi = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt")
        w, h = token_grid(b["image_position_ids"][0], 3)
        if token_grid(hi["image_position_ids"][0], 3) != (2 * w, 2 * h):
            skipped += 1; continue
        items.append({"ds": ds, "qid": str(ex["questionId"]), "img": img, "q": ex["question"], "size": list(img.size)})
        k += 1
print(f"{len(items)} pages, {skipped} skipped (grids not aligned)", flush=True)

# ---------- self-tests ----------
st, cnt = [], {}
for it in items:
    if cnt.get(it["ds"], 0) >= args.selftest: continue
    cnt[it["ds"]] = cnt.get(it["ds"], 0) + 1
    rec = {"ds": it["ds"], "qid": it["qid"]}
    for N in args.budgets:
        rec[f"A_stock-{N}"] = t_stock(it["img"], it["q"], N)[1] == t_stock_hf(it["img"], it["q"], N)[1]
    for K in args.rows:
        _, tok_ref, info_ref = t_ours(it["img"], it["q"], K, reference=True)
        _, tok_fast, info_fast = t_ours(it["img"], it["q"], K)
        _, tok_forced, _ = t_ours(it["img"], it["q"], K, force_rows=info_ref["rows"])
        rec[f"C_ours-{K}_rows"] = info_fast["rows"] == info_ref["rows"]
        rec[f"C_ours-{K}_token"] = tok_forced == tok_ref
        rec[f"ours-{K}_prompt_tokens"] = info_fast["prompt_tokens"]
    st.append(rec)
keys = [k for k in st[0] if k[0] in "AC"]
summary = {k: sum(bool(r[k]) for r in st) / len(st) for k in keys}
summary["n"] = len(st)
json.dump({"meta": meta, "summary": summary, "items": st}, open(os.path.join(args.out, "selftest.json"), "w"), indent=1)
print("SELFTEST " + json.dumps(summary), flush=True)

# ---------- timing ----------
SETTINGS = [(f"stock-{N}/hf", lambda it, N=N: t_stock_hf(it["img"], it["q"], N)) for N in args.budgets] + \
           [(f"stock-{N}", lambda it, N=N: t_stock(it["img"], it["q"], N)) for N in args.budgets] + \
           [(f"ours-{K}", lambda it, K=K: t_ours(it["img"], it["q"], K)) for K in args.rows]
for it in items[:args.warmup]:
    for name, fn in SETTINGS: fn(it)
fout = open(os.path.join(args.out, "raw.jsonl"), "w")
fout.write(json.dumps({"meta": meta}) + "\n")
t_start, agg = time.time(), {}
for i, it in enumerate(items):
    for name, fn in SETTINGS:
        runs = [fn(it) for _ in range(args.reps)]
        ms = {k: statistics.median(r[0][k] for r in runs) * 1000 for k in runs[0][0]}
        info = runs[0][2] or {}
        fout.write(json.dumps({"ds": it["ds"], "qid": it["qid"], "setting": name, "size": it["size"], "ms": ms,
                               "tokens": info.get("tokens"), "prompt_tokens": info.get("prompt_tokens")}) + "\n")
        agg.setdefault((it["ds"], name), []).append(ms)
    fout.flush()
    if (i + 1) % 20 == 0:
        print(f"{i + 1}/{len(items)} pages, {time.time() - t_start:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
fout.close()
lines = ["| Dataset | Arm | n | total ms (mean) | total ms (median) | pre | vision | llm | total without pre (mean) |", "|---|---|---|---|---|---|---|---|---|"]
for (ds, name), v in agg.items():
    m = lambda k: sum(x[k] for x in v) / len(v)
    lines.append(f"| {ds} | {name} | {len(v)} | {m('total'):.1f} | {statistics.median(x['total'] for x in v):.1f} | {m('pre'):.1f} | "
                 f"{m('vision'):.1f} | {m('llm'):.1f} | {m('total') - m('pre'):.1f} |")
open(os.path.join(args.out, "summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
print("DONE", flush=True)
os._exit(0)
