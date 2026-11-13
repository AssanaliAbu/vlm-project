"""Encoder-side levers on frozen Gemma 4 E4B: one LLM pass, no training, no question needed.
Decision rule: notes/decisions.md, "Encoder-side gate" (2026-11-13).

  banded-N-b   the stock N-token page, but the frozen ViT runs on b independent full-width bands
               of page rows (true position ids, no attention across bands); the pooled tokens are
               concatenated in page order. b = 1 is the stock computation on the valid patches
               only (the processor pads to max_patches; the stock call encodes the padding too),
               so banded-N-1 is both the self-test and the fair time reference.
  pruned-N-tXX windows of 3x3 patches whose pixel standard deviation is below 0.XX are not
               encoded; one of them is encoded and its token reused for all of them, so the LLM
               still gets the full token grid (PixelPrune's idea, arXiv 2604.00886, adapted).
  stock-N      the untouched vision path (reference).
Accuracy: greedy answers (max 32 new tokens) on every 4th validation question, ANLS, per item.
Timing: pixel tensors -> first token (fast prefill path of src/merger/prefill.py for everyone),
batch 1 and batch 8 (8 copies of an item: best case for batching; preprocessing is the same
single processor call for every setting and is not timed).

Usage: python scripts/32_encoder_levers.py --out /workspace/results/encoder_levers [--n 700] [--skip-timing]
"""
import argparse, json, os, statistics, sys, time

import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.mixed import Injector, anls, prompt_for, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--datasets", nargs="+", default=["DocVQA", "InfographicVQA"])
ap.add_argument("--n", type=int, default=700, help="questions per dataset")
ap.add_argument("--every", type=int, default=4, help="take every k-th validation question (more distinct pages)")
ap.add_argument("--settings", nargs="+", default=["banded-560-1", "banded-560-4", "banded-560-8", "pruned-560-t02", "pruned-560-t05",
                                                  "stock-1120", "banded-1120-8"])
ap.add_argument("--time-settings", nargs="+", default=["banded-140-1", "banded-280-1", "stock-560", "banded-560-1", "banded-560-2",
                                                       "banded-560-4", "banded-560-8", "pruned-560-t02", "pruned-560-t05",
                                                       "stock-1120", "banded-1120-1", "banded-1120-4", "banded-1120-8"])
ap.add_argument("--time-items", type=int, default=24)
ap.add_argument("--batch", type=int, nargs="+", default=[1, 8])
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--skip-timing", action="store_true")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID, dev = "google/gemma-4-E4B-it", "cuda"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()
core, vt = model.model, model.model.vision_tower
inj, fast = Injector(model), FastPrefill(model.model.language_model)
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "args": vars(args)}
print(json.dumps(meta), flush=True)


def sync():
    torch.cuda.synchronize(); return time.perf_counter()


def prepare(img, q, budgets):
    p = {}
    for N in budgets:
        b = proc(text=[prompt_for(proc, q, ("image", "text"))], images=[[img]], max_soft_tokens=N,
                 pooling_kernel_size=3, return_tensors="pt").to(dev)
        w, h = token_grid(b["image_position_ids"][0], 3)
        n_valid = int((b["image_position_ids"][0] != -1).all(-1).sum())
        assert n_valid == 9 * w * h, (n_valid, w, h)
        p[N] = {"pv": b["pixel_values"], "pos": b["image_position_ids"], "ti": with_spans(b, [w * h], img_tok), "w": w, "h": h}
    return p


@torch.no_grad()
def encode_groups(st, groups, B):
    """Run the frozen ViT on several patch groups as one padded batch (no attention between
    groups). groups: list of 1-D LongTensors of patch indices (each a multiple of 9 patches,
    window by window). Returns a list of pooled-token tensors [B, len(g) / 9 ... see callers]."""
    pv, pos = st["pv"][0], st["pos"][0]
    G, nmax = len(groups), max(g.numel() for g in groups)
    P = torch.zeros(G, nmax, pv.shape[-1], dtype=pv.dtype, device=dev)
    Q = torch.full((G, nmax, 2), -1, dtype=pos.dtype, device=dev)
    for i, g in enumerate(groups):
        P[i, :g.numel()], Q[i, :g.numel()] = pv[g], pos[g]
    if B > 1: P, Q = P.repeat(B, 1, 1), Q.repeat(B, 1, 1)
    pad = (Q == -1).all(-1)
    emb = vt.patch_embedder(P, Q, pad)
    hs = vt.encoder(inputs_embeds=emb, attention_mask=~pad, pixel_position_ids=Q).last_hidden_state
    hs = hs.reshape(B, G, nmax, -1)
    return [hs[:, i, :g.numel()] for i, g in enumerate(groups)], emb.dtype


def band_edges(h, nb):
    nb = min(nb, h)
    e = [round(i * h / nb) for i in range(nb + 1)]
    return [(e[i], e[i + 1]) for i in range(nb) if e[i + 1] > e[i]]


@torch.no_grad()
def vis_banded(st, nb, B):
    """[B, w*h, 768] pooled tokens; the ViT sees each band of page rows separately."""
    w, h = st["w"], st["h"]; Wp = 3 * w
    bands = band_edges(h, nb)
    hs, dt = encode_groups(st, [torch.arange(3 * r0 * Wp, 3 * r1 * Wp, device=dev) for r0, r1 in bands], B)
    out = [x.float().reshape(B, r1 - r0, 3, w, 3, -1).mean((2, 4)).reshape(B, (r1 - r0) * w, -1) for x, (r0, r1) in zip(hs, bands)]
    return (torch.cat(out, 1) * vt.pooler.root_hidden_size).to(dt), {"patches": 9 * w * h, "groups": len(bands)}


@torch.no_grad()
def vis_pruned(st, tau, B):
    """[B, w*h, 768]; 3x3 windows with pixel std < tau are skipped and share one encoded blank token."""
    w, h = st["w"], st["h"]; Wp = 3 * w
    pv = st["pv"][0][:9 * w * h].float()
    win = pv.reshape(h, 3, w, 3, -1).permute(0, 2, 1, 3, 4).reshape(h * w, -1)
    blank = win.std(1) < tau
    keep = (~blank).nonzero().flatten()
    wins = torch.cat([keep, blank.nonzero().flatten()[:1]]) if blank.any() else keep
    fy, fx = wins // w, wins % w
    d = torch.arange(3, device=dev)
    idx = ((3 * fy)[:, None, None] + d[None, :, None]) * Wp + (3 * fx)[:, None, None] + d[None, None, :]   # [n_win, 3, 3]
    hs, dt = encode_groups(st, [idx.reshape(-1)], B)
    t = hs[0].float().reshape(B, wins.numel(), 9, -1).mean(2)
    out = torch.empty(B, h * w, t.shape[-1], device=dev)
    out[:, keep] = t[:, :keep.numel()]
    if blank.any(): out[:, blank] = t[:, -1:]
    return (out * vt.pooler.root_hidden_size).to(dt), {"patches": 9 * wins.numel(), "kept": keep.numel() / (h * w)}


@torch.no_grad()
def vis_stock(st, B):
    pv, pos = st["pv"], st["pos"]
    if B > 1: pv, pos = pv.repeat(B, 1, 1), pos.repeat(B, 1, 1)
    out = vt(pixel_values=pv, pixel_position_ids=pos).last_hidden_state
    return out.reshape(B, -1, out.shape[-1]), {"patches": int(st["pv"].shape[1])}


def vision(p, setting, B):
    kind, N, *rest = setting.split("-")
    st = p[int(N)]
    if kind == "stock": return (*vis_stock(st, B), st)
    if kind == "banded": return (*vis_banded(st, int(rest[0]), B), st)
    return (*vis_pruned(st, int(rest[0][1:]) / 100, B), st)


@torch.no_grad()
def llm(st, tokens, B, mode):
    feats = core.embed_vision(inputs_embeds=tokens)
    kw = {k: (v if B == 1 else v.repeat(B, 1)) for k, v in st["ti"].items()}
    kw["pixel_values"], kw["image_position_ids"] = st["pv"], st["pos"]
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        if mode == "generate":
            o = model.generate(**kw, max_new_tokens=args.max_new, do_sample=False)
            return proc.decode(o[0, st["ti"]["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        with fast():
            return model(**kw).logits[:, -1].argmax(-1)
    finally:
        inj.feats = None


acc_budgets = sorted({int(s.split("-")[1]) for s in args.settings})
budgets = sorted(set(acc_budgets) | ({int(s.split("-")[1]) for s in args.time_settings} if not args.skip_timing else set()))
pred_path = os.path.join(args.out, "preds.jsonl")
done = {(r["ds"], r["qid"], r["setting"]) for r in map(json.loads, open(pred_path))} if os.path.exists(pred_path) else set()
fout = open(pred_path, "a")
timing_items, t0, n_q = [], time.time(), 0
agg = {}
for ds in args.datasets:
    k = 0
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
        if k >= args.n: break
        if j % args.every: continue
        k += 1
        qid, q, golds = str(ex["questionId"]), ex["question"], list(ex["answers"])
        keep_for_timing = not args.skip_timing and (k - 1) % max(1, args.n // args.time_items) == 0 and sum(t[0] == ds for t in timing_items) < args.time_items
        want = [s for s in args.settings if (ds, qid, s) not in done]
        if not want and not keep_for_timing: continue
        p = prepare(ex["image"].convert("RGB"), q, budgets if keep_for_timing else acc_budgets)
        if keep_for_timing: timing_items.append((ds, qid, p))
        ref = None
        for s in want:
            tokens, info, st = vision(p, s, 1)
            if s.endswith("-560-1") or s.endswith("-1120-1"):          # self-test: one band = the stock computation
                ref, _ = vis_stock(st, 1)
                cos = torch.nn.functional.cosine_similarity(tokens.float(), ref.float(), dim=-1)
                info["min_cos_vs_stock"] = float(cos.min()); info["mean_cos_vs_stock"] = float(cos.mean())
                info["rel_err_vs_stock"] = float((tokens.float() - ref.float()).norm() / ref.float().norm())
            pred = llm(st, tokens, 1, "generate")
            a = anls(pred, golds)
            fout.write(json.dumps({"ds": ds, "qid": qid, "setting": s, "pred": pred, "anls": a, "answers": golds,
                                   "grid": [st["w"], st["h"]], **info}) + "\n")
            agg.setdefault((ds, s), []).append(a)
        fout.flush(); n_q += 1
        if n_q % 50 == 0:
            line = "; ".join(f"{s} {sum(v) / len(v):.3f}" for (d, s), v in agg.items() if d == ds)
            print(f"[{n_q}] {ds} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.2f} s/question) | {line} | "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
fout.close()
print(f"accuracy part done: {n_q} questions, {time.time() - t0:.0f}s", flush=True)

if not args.skip_timing:
    def timed(p, s, B):
        a = sync(); tokens, info, st = vision(p, s, B)
        b = sync(); llm(st, tokens, B, "fast")
        c = sync()
        return {"vision": b - a, "llm": c - b, "total": c - a}, info, st
    ft = open(os.path.join(args.out, "timing.jsonl"), "w")
    ft.write(json.dumps({"meta": meta}) + "\n")
    for B in args.batch:
        for ds, qid, p in timing_items[:4]:
            for s in args.time_settings: timed(p, s, B)                 # warm-up
        for i, (ds, qid, p) in enumerate(timing_items):
            for s in args.time_settings:
                runs = [timed(p, s, B) for _ in range(args.reps)]
                ms = {k: statistics.median(r[0][k] for r in runs) * 1000 / B for k in runs[0][0]}
                info, st = runs[0][1], runs[0][2]
                ft.write(json.dumps({"ds": ds, "qid": qid, "setting": s, "B": B, "ms_per_item": ms, "tokens": st["w"] * st["h"], **info}) + "\n")
            ft.flush()
        print(f"timing B={B} done: {len(timing_items)} items, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    ft.close()
print("DONE", flush=True)
os._exit(0)
