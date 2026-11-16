"""Fovea oracle gate (gate 1, 2026-11-16): does the frozen Gemma 4 E4B vision encoder tolerate
mid-stack merging, and is there a time win? Rule fixed beforehand in notes/decisions.md
("Fovea gate 1"). Everything frozen; nothing trained.

Pipeline per question (src/merger/fovea.py): processor at max_soft_tokens=280 with
pooling_kernel_size=6 (the Stock-1120 patch budget, sides multiples of 96 px, so the patch grid
divides by 6); ViT layers 0..L-1 on all patches; selected 6x6-patch cells kept, others merged 2x2
-> layers L..15 on the mixed set; LLM input = [page at 280 density][sharp cells' 2x2 tokens]
[question] (layout P+S, two image spans, as the zoom's page + sharp band, src/merger/mixed.py).

Settings
  stock280 / stock560 / stock1120   trimmed stock path of scripts/38 (real processor call)
  stock1120a                        the same at the 96-px-aligned 1120 grid (= keep 100%)
  u_L{2,4,8}                        f = 0: uniform 2x2 merge after layer L (page only)
  o_L{L}_f{F}                       attention oracle: layer-29 last-token attention of a plain
                                    Stock-1120a pass (Readout), summed per cell, top F of cells
  r_L4_f{F}                         random cells (seeded by question id and F), same count
  ob_L4_f25 / rb_L4_f25             full-width contiguous band of round(0.25 * rows) cell rows:
                                    max summed attention / random start (seeded)
  o_L0_f25                          merge at the INPUT: patch embeddings (incl. the absolute
                                    position tables) averaged 2x2 before layer 0
Modes
  selftest  checks (selftest.json) that must pass before any run
  smoke     position rule for merged tokens: "mean" vs "topleft" (separate questions)
  eval      accuracy, per-item predictions (preds.jsonl), resumable
  timing    PIL image -> first token, batch 1, stages pre / vision / llm, median of --reps
Greedy, non-thinking, max 32 new tokens, ANLS. max_soft_tokens explicit on every processor call.

Usage: python scripts/45_fovea_gate1.py --mode eval --out DIR [--n 500] [--pos-rule mean]
"""
import argparse, hashlib, json, os, statistics, sys, time, zlib

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.fovea import Fovea, band_cells, random_cells, sharp_tokens, topk_cells  # noqa: E402
from merger.mixed import Injector, anls, image_runs, prompt_for, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill, Readout  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["selftest", "smoke", "eval", "timing"])
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=500, help="questions per dataset (eval / smoke / selftest)")
ap.add_argument("--stride", type=int, nargs=2, default=[5, 10], help="InfographicVQA, DocVQA validation stride")
ap.add_argument("--offset", type=int, nargs=2, default=[0, 0], help="question j is used if j %% stride == offset")
ap.add_argument("--pos-rule", default="mean", choices=["mean", "topleft"])
ap.add_argument("--settings", nargs="*", default=None)
ap.add_argument("--timing-n", type=int, default=60, help="distinct pages per dataset (timing)")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--layer", type=int, default=29)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID, dev = "google/gemma-4-E4B-it", "cuda"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
assert sum(p.requires_grad for p in model.parameters()) == 0, "Gemma must be frozen"
print("trainable parameters: 0 (Gemma frozen, nothing trained)", flush=True)
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
inj, fast, ro, fov = Injector(model), FastPrefill(lm), Readout(lm, args.layer), Fovea(vt)
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
TINY = Image.new("RGB", (96, 96), "white")
TEXT = ("input_ids", "attention_mask", "mm_token_type_ids")
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "mode": args.mode, "args": vars(args)}
print(json.dumps(meta), flush=True)

# name -> (L, kind, frac)
FOVEA = {"u_L2": (2, "uniform", 0.0), "u_L4": (4, "uniform", 0.0), "u_L8": (8, "uniform", 0.0),
         "o_L2_f25": (2, "oracle", .25), "o_L4_f25": (4, "oracle", .25), "o_L8_f25": (8, "oracle", .25),
         "o_L4_f10": (4, "oracle", .10), "o_L4_f50": (4, "oracle", .50),
         "r_L4_f10": (4, "random", .10), "r_L4_f25": (4, "random", .25), "r_L4_f50": (4, "random", .50),
         "ob_L4_f25": (4, "oband", .25), "rb_L4_f25": (4, "rband", .25),
         "o_L0_f25": (0, "oracle", .25)}
STOCK = ["stock280", "stock560", "stock1120", "stock1120a"]


def sync():
    torch.cuda.synchronize(); return time.perf_counter()


def proj(x):
    return core.embed_vision(inputs_embeds=x)


@torch.no_grad()
def vis_trim(pv, pos, w, h):
    """Stock vision computation on the valid patches only -> [1, w*h, 768] (scripts/38)."""
    n = 9 * w * h
    P, Q = pv[:, :n], pos[:, :n]
    pad = torch.zeros(1, n, dtype=torch.bool, device=dev)
    emb = vt.patch_embedder(P, Q, pad)
    hs = vt.encoder(inputs_embeds=emb, attention_mask=~pad, pixel_position_ids=Q).last_hidden_state
    return (hs.float().reshape(1, h, 3, w, 3, -1).mean((2, 4)).reshape(1, h * w, -1) * vt.pooler.root_hidden_size).to(emb.dtype)


def stock_inputs(img, q, N):
    return proc(text=[prompt_for(proc, q, ("image", "text"))], images=[[img]], max_soft_tokens=N,
                pooling_kernel_size=3, return_tensors="pt").to(dev)


def aligned(img):
    """1120 patch budget, sides multiples of 96 px -> valid patches (row-major), Wp, Hp."""
    hi = proc.image_processor(images=[img], max_soft_tokens=280, pooling_kernel_size=6, return_tensors="pt")
    Wp, Hp = token_grid(hi["image_position_ids"][0], 1)
    n = Wp * Hp
    assert Wp % 6 == 0 and Hp % 6 == 0
    return hi["pixel_values"][:, :n].to(dev), hi["image_position_ids"][:, :n].to(dev), Wp, Hp


def text_inputs(q, sizes):
    """Prompt with len(sizes) image spans of the given sizes; the text does not depend on the image,
    so it is tokenised with tiny placeholders (as scripts/38). Returns (text inputs, trigger pixels)."""
    tb = proc(text=[prompt_for(proc, q, ("image",) * len(sizes) + ("text",))], images=[[TINY] * len(sizes)],
              max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
    ti = {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}
    return ti, (tb["pixel_values"].to(dev), tb["image_position_ids"].to(dev))


@torch.no_grad()
def run_llm(ti, feats, pix, mode, stop_after=None, head=True):
    kw = {k: ti[k] for k in TEXT if k in ti}
    kw["pixel_values"], kw["image_position_ids"] = pix
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        f = model if head else core
        if mode == "fast":
            with fast(stop_after):
                return f(**kw, use_cache=False)
        return f(**kw, use_cache=False)
    finally:
        inj.feats = None


@torch.no_grad()
def generate(ti, pix, rows):
    """rows: list of [n, 2560] features with the same span layout -> greedy answers (one batch)."""
    B = len(rows)
    kw = {k: ti[k].repeat(B, 1) for k in TEXT if k in ti}
    inj.feats = [torch.cat(rows, 0)]
    try:
        o = model.generate(**kw, pixel_values=pix[0], image_position_ids=pix[1], max_new_tokens=args.max_new, do_sample=False)
    finally:
        inj.feats = None
    n = kw["input_ids"].shape[1]
    return [proc.decode(o[i, n:], skip_special_tokens=True).strip() for i in range(B)]


@torch.no_grad()
def oracle_scores(P_fine, q, cw, ch):
    """Layer-29 last-token attention over the Stock-1120a image tokens, mean over heads, summed per cell."""
    ti, pix = text_inputs(q, [4 * cw * ch])
    ro.on = True
    try:
        run_llm(ti, P_fine, pix, "fast", stop_after=args.layer, head=False)
    finally:
        ro.on = False
    s, e = image_runs(ti["input_ids"][0], img_tok)[0]
    a = ro.att[0][:, s:e].float().mean(0).reshape(ch, 2, cw, 2).sum((1, 3))
    return (a / a.sum().clamp_min(1e-12)).cpu()


def seed_of(qid, tag):
    return zlib.crc32(f"{qid}|{tag}".encode())


def selection(name, scores, qid):
    L, kind, f = FOVEA[name]
    ch, cw = scores.shape
    if kind == "uniform":
        return torch.zeros(ch, cw, dtype=torch.bool)
    if kind == "oracle":
        return topk_cells(scores, f)
    if kind == "random":
        return random_cells((ch, cw), f, torch.Generator().manual_seed(seed_of(qid, f"cells{f}")))
    k = min(ch, max(1, round(f * ch)))
    if kind == "oband":
        return band_cells(scores.sum(1), cw, f)
    g = torch.Generator().manual_seed(seed_of(qid, f"band{f}"))
    return band_cells(scores.sum(1), cw, f, start=int(torch.randint(0, ch - k + 1, (1,), generator=g)))


@torch.no_grad()
def fovea_tokens(name, pre, pos, Wp, Hp, keep, rule):
    """-> (span sizes, projected features [n, 2560], info)."""
    L, kind, _ = FOVEA[name]
    out = fov.suffix(pre[L], pos, Wp, Hp, L, keep, rule)
    page = out["page"]
    info = {"n_keep": int(keep.sum()), "n_mixed": out["n_mixed"]}
    if keep.any():
        S = sharp_tokens(out, keep, "fine" if kind in ("oband", "rband") else "cells")
        return [page.shape[0], S.shape[0]], proj(torch.cat([page, S], 0)[None])[0], info, out
    return [page.shape[0]], proj(page[None])[0], info, out


def questions(offsets, n):
    for ds, stride, off in zip(["InfographicVQA", "DocVQA"], args.stride, offsets):
        k = 0
        for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
            if k >= n: break
            if j % stride != off: continue
            k += 1
            yield ds, ex


# ======================================================================================= selftest
if args.mode == "selftest":
    recs = []
    for ds, ex in questions(args.offset, args.n):
        img, q, qid = ex["image"].convert("RGB"), ex["question"], str(ex["questionId"])
        pv, pos, Wp, Hp = aligned(img)
        cw, ch = Wp // 6, Hp // 6
        r = {"ds": ds, "qid": qid, "grid_aligned": [Wp, Hp]}
        b = stock_inputs(img, q, 1120)
        w, h = token_grid(b["image_position_ids"][0], 3)
        r["grid_stock1120_patches"] = [3 * w, 3 * h]
        # D: text ids built with placeholders == real processor ids
        ti_s, _ = text_inputs(q, [w * h])
        r["D_text_ids_equal"] = bool(torch.equal(ti_s["input_ids"], b["input_ids"]))
        fine_a = vis_trim(pv[:, :, :], pos, Wp // 3, Hp // 3)[0]                     # [4 cw ch, 768]
        allk = torch.ones(ch, cw, dtype=torch.bool)
        for L in (0, 4, 8):
            out = fov.suffix(fov.prefix(pv, pos, L), pos, Wp, Hp, L, allk, args.pos_rule)
            f1 = out["fine"].reshape(-1, 768).float()
            f2 = sharp_tokens(out, allk, "fine").float()
            r[f"A_keepall_L{L}_maxabs"] = float((f1 - fine_a.float()).abs().max())
            r[f"A_keepall_L{L}_relmax"] = float(((f1 - fine_a.float()).norm(dim=-1) / fine_a.float().norm(dim=-1)).max())
            r[f"A_keepall_L{L}_fine_order_equal"] = bool(torch.equal(f1, f2))
            if L == 4:
                ideal_page = out["page"].float()
        # B: answers from the keep-all tokens in raster order == Stock-1120a answers
        ti, pix = text_inputs(q, [4 * cw * ch])
        out4 = fov.suffix(fov.prefix(pv, pos, 4), pos, Wp, Hp, 4, allk, args.pos_rule)
        a_ref, a_fov = generate(ti, pix, [proj(fine_a[None])[0]]) + generate(ti, pix, [proj(sharp_tokens(out4, allk, "fine")[None])[0]])
        r["B_answers_equal"] = a_ref == a_fov
        r["B_answer"] = a_ref
        # C: merge after the last layer (L = 16), f = 0: page == mean of the 36 final patches
        out16 = fov.suffix(fov.prefix(pv, pos, 16), pos, Wp, Hp, 16, torch.zeros(ch, cw, dtype=torch.bool), args.pos_rule)
        d = out16["page"].float() - ideal_page
        r["C_L16_uniform_relmax"] = float((d.norm(dim=-1) / ideal_page.norm(dim=-1)).max())
        r["C_L16_uniform_mincos"] = float(torch.nn.functional.cosine_similarity(out16["page"].float(), ideal_page, dim=-1).min())
        # E: fast first token == generate's first token, P+S setting (oracle, L4, f25)
        P_a = proj(fine_a[None])[0]
        sc = oracle_scores(P_a, q, cw, ch)
        keep = selection("o_L4_f25", sc, qid)
        pre = {4: fov.prefix(pv, pos, 4)}
        sizes, F, info, _ = fovea_tokens("o_L4_f25", pre, pos, Wp, Hp, keep, args.pos_rule)
        ti2, pix2 = text_inputs(q, sizes)
        tok_fast = int(run_llm(ti2, F, pix2, "fast").logits[0, -1].argmax())
        o = None
        with torch.no_grad():
            inj.feats = [F]
            try:
                o = model.generate(**{k: ti2[k] for k in TEXT if k in ti2}, pixel_values=pix2[0], image_position_ids=pix2[1],
                                   max_new_tokens=1, do_sample=False)
            finally:
                inj.feats = None
        r["E_fast_first_token_equal"] = tok_fast == int(o[0, -1])
        r["E_sizes"] = sizes
        # G: both position rules run; they differ (fractional positions accepted by the RoPE code)
        o_tl = fov.suffix(pre[4], pos, Wp, Hp, 4, torch.zeros(ch, cw, dtype=torch.bool), "topleft")["page"].float()
        o_mn = fov.suffix(pre[4], pos, Wp, Hp, 4, torch.zeros(ch, cw, dtype=torch.bool), "mean")["page"].float()
        r["G_rules_mean_cos"] = float(torch.nn.functional.cosine_similarity(o_tl, o_mn, dim=-1).mean())
        r["G_uniform_L4_vs_ideal_cos_mean"] = float(torch.nn.functional.cosine_similarity(o_mn, ideal_page, dim=-1).mean())
        r["G_uniform_L4_vs_ideal_cos_topleft"] = float(torch.nn.functional.cosine_similarity(o_tl, ideal_page, dim=-1).mean())
        print(json.dumps(r), flush=True)
        recs.append(r)
    summ = {"n": len(recs),
            "A_keepall_maxabs_max": max(max(r[f"A_keepall_L{L}_maxabs"] for L in (0, 4, 8)) for r in recs),
            "A_keepall_relmax_max": max(max(r[f"A_keepall_L{L}_relmax"] for L in (0, 4, 8)) for r in recs),
            "A_fine_order_equal": all(r[f"A_keepall_L{L}_fine_order_equal"] for r in recs for L in (0, 4, 8)),
            "B_answers_equal_frac": sum(r["B_answers_equal"] for r in recs) / len(recs),
            "C_L16_relmax_max": max(r["C_L16_uniform_relmax"] for r in recs),
            "C_L16_mincos_min": min(r["C_L16_uniform_mincos"] for r in recs),
            "D_text_ids_equal_frac": sum(r["D_text_ids_equal"] for r in recs) / len(recs),
            "E_fast_first_token_equal_frac": sum(r["E_fast_first_token_equal"] for r in recs) / len(recs),
            "aligned_grid_equals_stock1120_frac": sum(r["grid_aligned"] == r["grid_stock1120_patches"] for r in recs) / len(recs)}
    json.dump({"meta": meta, "summary": summ, "items": recs}, open(os.path.join(args.out, "selftest.json"), "w"), indent=1)
    print("SELFTEST " + json.dumps(summ), flush=True)
    print("DONE", flush=True)
    os._exit(0)

# ======================================================================================= smoke / eval
if args.mode in ("smoke", "eval"):
    if args.mode == "smoke":
        names = args.settings or ["u_L2", "u_L4", "u_L8", "o_L4_f25", "o_L0_f25"]
        rules = ["mean", "topleft"]
        stock = ["stock1120", "stock1120a"]
    else:
        names = args.settings or list(FOVEA)
        rules = [args.pos_rule]
        stock = STOCK
    path = os.path.join(args.out, "preds.jsonl")
    done = {(r["ds"], r["qid"]) for r in map(json.loads, open(path)) if "qid" in r} if os.path.exists(path) else set()
    fout = open(path, "a")
    if not done:
        fout.write(json.dumps({"meta": meta, "settings": {n: FOVEA[n] for n in names}, "rules": rules}) + "\n")
    t0, n_q, agg = time.time(), 0, {}
    for ds, ex in questions(args.offset, args.n):
        qid = str(ex["questionId"])
        if (ds, qid) in done: continue
        img, q, golds = ex["image"].convert("RGB"), ex["question"], list(ex["answers"])
        rec = {"ds": ds, "qid": qid, "answers": golds, "rows": {}}
        with torch.no_grad():
            for nm in stock:
                if nm == "stock1120a": continue
                N = int(nm[5:])
                b = stock_inputs(img, q, N)
                w, h = token_grid(b["image_position_ids"][0], 3)
                pred = generate(b, (b["pixel_values"], b["image_position_ids"]), [proj(vis_trim(b["pixel_values"], b["image_position_ids"], w, h))[0]])[0]
                rec["rows"][nm] = {"pred": pred, "anls": anls(pred, golds), "tokens": w * h}
            pv, pos, Wp, Hp = aligned(img)
            cw, ch = Wp // 6, Hp // 6
            rec["grid_cells"] = [cw, ch]
            fine_a = vis_trim(pv, pos, Wp // 3, Hp // 3)[0]
            P_a = proj(fine_a[None])[0]
            sc = oracle_scores(P_a, q, cw, ch)
            rec["oracle_scores"] = [round(float(x), 6) for x in sc.reshape(-1)]
            groups = {}
            if "stock1120a" in stock:
                ti, pix = text_inputs(q, [4 * cw * ch])
                groups[(4 * cw * ch,)] = (ti, pix, [("stock1120a", P_a, {})])
            pre = {L: fov.prefix(pv, pos, L) for L in sorted({FOVEA[n][0] for n in names})}
            for rule in rules:
                for nm in names:
                    keep = selection(nm, sc, qid)
                    sizes, F, info, out = fovea_tokens(nm, pre, pos, Wp, Hp, keep, rule)
                    key = tuple(sizes)
                    if key not in groups:
                        ti, pix = text_inputs(q, sizes)
                        groups[key] = (ti, pix, [])
                    label = nm if len(rules) == 1 else f"{nm}/{rule}"
                    info["cells"] = keep.reshape(-1).nonzero().flatten().tolist()
                    if args.mode == "smoke" and FOVEA[nm][1] == "uniform":
                        allk = torch.ones(ch, cw, dtype=torch.bool)
                        ideal = fov.suffix(pre[FOVEA[nm][0]], pos, Wp, Hp, FOVEA[nm][0], allk, rule)["page"].float()
                        info["page_cos_vs_ideal"] = float(torch.nn.functional.cosine_similarity(out["page"].float(), ideal, dim=-1).mean())
                    groups[key][2].append((label, F, info))
            for key, (ti, pix, rows) in groups.items():
                for i in range(0, len(rows), 8):
                    chunk = rows[i:i + 8]
                    preds = generate(ti, pix, [F for _, F, _ in chunk])
                    for (label, F, info), p in zip(chunk, preds):
                        rec["rows"][label] = {"pred": p, "anls": anls(p, golds), "tokens": int(sum(key)), **info}
        fout.write(json.dumps(rec) + "\n"); fout.flush(); n_q += 1
        for label, v in rec["rows"].items(): agg.setdefault((ds, label), []).append(v["anls"])
        if n_q % 25 == 0:
            line = "; ".join(f"{l} {sum(v) / len(v):.3f}" for (d, l), v in agg.items() if d == ds)
            print(f"[{n_q}] {ds} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.2f} s/question, peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB) | {line}", flush=True)
    fout.close()
    print(f"{n_q} questions in {time.time() - t0:.0f}s", flush=True)
    print("FINAL " + "; ".join(f"{d}/{l} {sum(v) / len(v):.3f} (n={len(v)})" for (d, l), v in agg.items()), flush=True)
    print("DONE", flush=True)
    os._exit(0)

# ======================================================================================= timing
@torch.no_grad()
def t_stock(img, q, N, scores=None, qid=None):
    t0 = sync(); b = stock_inputs(img, q, N)
    t1 = sync()
    w, h = token_grid(b["image_position_ids"][0], 3)
    T = vis_trim(b["pixel_values"], b["image_position_ids"], w, h)
    t2 = sync()
    tok = run_llm(b, proj(T), (b["pixel_values"], b["image_position_ids"]), "fast").logits[:, -1].argmax(-1)
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0}, int(tok), {"tokens": w * h}


@torch.no_grad()
def t_stock_a(img, q, scores=None, qid=None):
    t0 = sync()
    pv, pos, Wp, Hp = aligned(img)
    ti, pix = text_inputs(q, [Wp * Hp // 9])
    t1 = sync()
    T = vis_trim(pv, pos, Wp // 3, Hp // 3)
    t2 = sync()
    tok = run_llm(ti, proj(T), pix, "fast").logits[:, -1].argmax(-1)
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0}, int(tok), {"tokens": Wp * Hp // 9}


@torch.no_grad()
def t_fovea(name, img, q, scores, qid):
    """scores: precomputed oracle cell scores (the oracle's Stock-1120 pass is not timed; it stands in
    for a selector). Random selection is computed inside the vision stage."""
    L, kind, f = FOVEA[name]
    t0 = sync()
    pv, pos, Wp, Hp = aligned(img)
    cw, ch = Wp // 6, Hp // 6
    k = 0 if kind == "uniform" else (max(1, round(f * cw * ch)) if kind in ("oracle", "random") else min(ch, max(1, round(f * ch))) * cw)
    ti, pix = text_inputs(q, [cw * ch, 4 * k] if k else [cw * ch])
    t1 = sync()
    keep = selection(name, scores, qid)
    assert int(keep.sum()) == k
    pre = fov.prefix(pv, pos, L)
    out = fov.suffix(pre, pos, Wp, Hp, L, keep, args.pos_rule)
    toks = torch.cat([out["page"], sharp_tokens(out, keep, "fine" if kind in ("oband", "rband") else "cells")], 0) if k else out["page"]
    t2 = sync()
    tok = run_llm(ti, proj(toks[None]), pix, "fast").logits[:, -1].argmax(-1)
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0}, int(tok), {"tokens": int(toks.shape[0]), "n_mixed": out["n_mixed"]}


items = []
for ds, stride in zip(["InfographicVQA", "DocVQA"], args.stride):
    seen, k = set(), 0
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
        if k >= args.timing_n: break
        if j % stride: continue
        img = ex["image"].convert("RGB")
        key = hashlib.md5(img.resize((32, 32)).tobytes()).hexdigest()
        if key in seen: continue
        seen.add(key)
        pv, pos, Wp, Hp = aligned(img)
        t_a = sync()
        sc = oracle_scores(proj(vis_trim(pv, pos, Wp // 3, Hp // 3))[0], ex["question"], Wp // 6, Hp // 6)
        t_b = sync()
        items.append({"ds": ds, "qid": str(ex["questionId"]), "img": img, "q": ex["question"], "size": list(img.size), "scores": sc,
                      "oracle_llm_ms": (t_b - t_a) * 1000})
        k += 1
print(f"{len(items)} pages", flush=True)
names = args.settings or list(FOVEA)
SETTINGS = [(f"stock{N}", lambda it, N=N: t_stock(it["img"], it["q"], N)) for N in (280, 560, 1120)] + \
           [("stock1120a", lambda it: t_stock_a(it["img"], it["q"]))] + \
           [(n, lambda it, n=n: t_fovea(n, it["img"], it["q"], it["scores"], it["qid"])) for n in names]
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
                               "first_token": runs[0][1], "oracle_llm_ms": it["oracle_llm_ms"], **info}) + "\n")
        agg.setdefault((it["ds"], name), []).append(ms)
    fout.flush()
    if (i + 1) % 20 == 0:
        print(f"{i + 1}/{len(items)} pages, {time.time() - t_start:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
fout.close()
lines = ["| Dataset | Setting | n | total ms (mean) | pre | vision | llm |", "|---|---|---|---|---|---|---|"]
for (ds, name), v in agg.items():
    m = lambda k: sum(x[k] for x in v) / len(v)
    lines.append(f"| {ds} | {name} | {len(v)} | {m('total'):.1f} | {m('pre'):.1f} | {m('vision'):.1f} | {m('llm'):.1f} |")
open(os.path.join(args.out, "timing_summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
print("DONE", flush=True)
os._exit(0)
