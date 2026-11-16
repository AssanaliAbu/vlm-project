"""Two-scale control for the fovea gate (2026-11-16, coordinator's request; rule in
notes/decisions.md, "Two-scale control"): the upper bound for one-pass foveation with a selector
that costs no LLM pass. Everything stock inside each encoder pass, nothing merged. Frozen Gemma 4 E4B.

  page  = a normal stock encoder pass of the whole page at budget B_page in {280, 560}
          (normal processor call, trimmed path of scripts/38, stock 3x3 pooling);
  sharp = a full-width band of round(f * cell rows) contiguous cell rows (1 cell row = 6 patch
          rows) of the 1120-budget patch grid (processor at max_soft_tokens=280,
          pooling_kernel_size=6, as gate 1), encoded in its own encoder pass over only those
          patches (original positions; as the zoom, src/merger/mixed.py), pooled 3x3 (1120 density);
  LLM   = ONE pass on [page][band][question] (the zoom's two-image layout).
Band choice: attention oracle (layer-29 last-token attention of the plain Stock-1120a pass, summed
per cell row; `band_cells`), reused from gate 1's preds.jsonl (same questions), or a seeded random
start of the same height (same seed tag as gate 1's rb_L4_f25, so the f = 0.25 random band is the
same band). f in {0.25, 0.50}.
Extra reference for gate 1 (no sharp cells, merge only AFTER the last layer): u_L16 = 6x6 average
of the final 1120-resolution patches (the old "Arm A" construction at 1120).
Stock-280 / 560 / 1120 accuracy rows are copied from gate 1 (same questions, same code path); the
timing run measures them again in this process.
Modes: eval (preds.jsonl, resumable), timing (60 distinct pages per set, batch 1, PIL image ->
first token, stages pre / vision / llm, median of 3; the oracle's own pass is not timed).
Usage: python scripts/50_twoscale.py --mode eval --out DIR --gate1 GATE1_DIR [--n 500]
"""
import argparse, hashlib, json, os, statistics, sys, time, zlib

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.fovea import Fovea, band_cells  # noqa: E402
from merger.mixed import Injector, anls, image_runs, prompt_for, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill, Readout  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["eval", "timing"])
ap.add_argument("--out", required=True)
ap.add_argument("--gate1", required=True, help="gate 1 results dir (eval/preds.jsonl with oracle scores and stock rows)")
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--stride", type=int, nargs=2, default=[5, 10])
ap.add_argument("--pages", type=int, nargs="+", default=[280, 560])
ap.add_argument("--fracs", type=float, nargs="+", default=[0.25, 0.50])
ap.add_argument("--timing-n", type=int, default=60)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--max-new", type=int, default=32)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID, dev = "google/gemma-4-E4B-it", "cuda"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
assert sum(p.requires_grad for p in model.parameters()) == 0
print("trainable parameters: 0 (Gemma frozen, nothing trained)", flush=True)
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
inj, fast, ro, fov = Injector(model), FastPrefill(lm), Readout(lm, 29), Fovea(vt)
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
TINY = Image.new("RGB", (96, 96), "white")
TEXT = ("input_ids", "attention_mask", "mm_token_type_ids")
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "mode": args.mode, "args": vars(args)}
print(json.dumps(meta), flush=True)
G1 = {(r["ds"], r["qid"]): r for r in map(json.loads, open(os.path.join(args.gate1, "eval", "preds.jsonl"))) if "qid" in r}
print(f"gate 1 rows: {len(G1)}", flush=True)
NAMES = [f"ts_p{B}_f{int(round(100 * f))}_{s}" for B in args.pages for f in args.fracs for s in ("o", "r")]


def sync():
    torch.cuda.synchronize(); return time.perf_counter()


def proj(x):
    return core.embed_vision(inputs_embeds=x)


@torch.no_grad()
def encode_pool3(pv, pos, Wp, Hp):
    """Stock encoder on the given patches (a full grid or a contiguous full-width band), 3x3 pool,
    x sqrt(768) -> [1, (Hp/3)(Wp/3), 768]."""
    pad = torch.zeros(pos.shape[:2], dtype=torch.bool, device=dev)
    hs = vt.encoder(inputs_embeds=vt.patch_embedder(pv, pos, pad), attention_mask=~pad, pixel_position_ids=pos).last_hidden_state
    return (hs.float().reshape(1, Hp // 3, 3, Wp // 3, 3, -1).mean((2, 4)).reshape(1, -1, hs.shape[-1]) * vt.pooler.root_hidden_size).to(hs.dtype)


def page_pixels(img, B):
    b = proc.image_processor(images=[img], max_soft_tokens=B, pooling_kernel_size=3, return_tensors="pt")
    w, h = token_grid(b["image_position_ids"][0], 3)
    n = 9 * w * h
    return b["pixel_values"][:, :n].to(dev), b["image_position_ids"][:, :n].to(dev), 3 * w, 3 * h


def aligned(img):
    hi = proc.image_processor(images=[img], max_soft_tokens=280, pooling_kernel_size=6, return_tensors="pt")
    Wp, Hp = token_grid(hi["image_position_ids"][0], 1)
    assert Wp % 6 == 0 and Hp % 6 == 0
    return hi["pixel_values"][:, :Wp * Hp].to(dev), hi["image_position_ids"][:, :Wp * Hp].to(dev), Wp, Hp


def stock_inputs(img, q, N):
    return proc(text=[prompt_for(proc, q, ("image", "text"))], images=[[img]], max_soft_tokens=N,
                pooling_kernel_size=3, return_tensors="pt").to(dev)


def text_tiny(q, sizes):
    """Gate 1's text path: the processor on tiny placeholder images (it resizes and patchifies them,
    a cost a real system does not have), then the image spans resized."""
    tb = proc(text=[prompt_for(proc, q, ("image",) * len(sizes) + ("text",))], images=[[TINY] * len(sizes)],
              max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}, (tb["pixel_values"].to(dev), tb["image_position_ids"].to(dev))


_TRIG = proc(text=[prompt_for(proc, "x", ("image", "text"))], images=[[TINY]], max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
TRIGGER = (_TRIG["pixel_values"].to(dev), _TRIG["image_position_ids"].to(dev))   # constant; only switches on the image path (Injector)


def text_fast(q, sizes):
    """Text-only path (2026-11-16): the chat-template string with each image placeholder expanded to
    boi + 1 image token + eoi (exactly what the processor writes, `replace_image_token`), the
    tokenizer as the processor calls it (padding=True), `create_mm_token_type_ids`, then the image
    spans resized. Checked equal to `text_tiny` at start-up."""
    s = prompt_for(proc, q, ("image",) * len(sizes) + ("text",)).replace(proc.image_token, proc.boi_token + proc.image_token + proc.eoi_token)
    tb = proc.tokenizer([s], padding=True, return_tensors="pt")
    tb = {"input_ids": tb["input_ids"], "attention_mask": tb["attention_mask"],
          "mm_token_type_ids": torch.tensor(proc.create_mm_token_type_ids(tb["input_ids"]))}
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}, TRIGGER


for _q, _sz in (("What is the total?", [260, 520]), ("Who signed the letter on page two?", [1081])):
    a, b = text_tiny(_q, _sz)[0], text_fast(_q, _sz)[0]
    assert all(torch.equal(a[k], b[k]) for k in TEXT), "text_fast differs from the processor's text"
print("text_fast == processor text (checked)", flush=True)
text_inputs = text_fast


@torch.no_grad()
def run_fast(ti, feats, pix, stop_after=None, head=True):
    kw = {k: ti[k] for k in TEXT if k in ti}
    kw["pixel_values"], kw["image_position_ids"] = pix
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        with fast(stop_after):
            return (model if head else core)(**kw, use_cache=False)
    finally:
        inj.feats = None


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
def oracle_scores(img, q):
    """Fallback when gate 1 has no stored scores for a question (same computation as scripts/45)."""
    pv, pos, Wp, Hp = aligned(img)
    cw, ch = Wp // 6, Hp // 6
    ti, pix = text_inputs(q, [4 * cw * ch])
    ro.on = True
    try:
        run_fast(ti, proj(encode_pool3(pv, pos, Wp, Hp))[0], pix, stop_after=29, head=False)
    finally:
        ro.on = False
    s, e = image_runs(ti["input_ids"][0], img_tok)[0]
    a = ro.att[0][:, s:e].float().mean(0).reshape(ch, 2, cw, 2).sum((1, 3))
    return (a / a.sum().clamp_min(1e-12)).cpu()


def scores_for(ds, qid, img, q):
    r = G1.get((ds, qid))
    if r is not None and "oracle_scores" in r:
        cw, ch = r["grid_cells"]
        return torch.tensor(r["oracle_scores"]).reshape(ch, cw), "gate1"
    return oracle_scores(img, q), "recomputed"


def band_rows(name, sc, qid):
    """-> (start cell row, number of cell rows)."""
    f = int(name.split("_f")[1].split("_")[0]) / 100
    ch, cw = sc.shape
    k = min(ch, max(1, round(f * ch)))
    if name.endswith("_o"):
        m = band_cells(sc.sum(1), cw, f)
    else:
        g = torch.Generator().manual_seed(zlib.crc32(f"{qid}|band{f}".encode()))    # gate 1's rb seed tag
        m = band_cells(sc.sum(1), cw, f, start=int(torch.randint(0, ch - k + 1, (1,), generator=g)))
    rows = m.any(1).nonzero().flatten()
    return int(rows[0]), int(rows.numel())


@torch.no_grad()
def band_tokens(pv, pos, Wp, start, k):
    """Own encoder pass over the patch rows of cell rows [start, start + k) -> [1, 2k * Wp/3, 768]."""
    a, b = 6 * start * Wp, 6 * (start + k) * Wp
    return encode_pool3(pv[:, a:b], pos[:, a:b], Wp, 6 * k)


def questions(n):
    for ds, stride in zip(["InfographicVQA", "DocVQA"], args.stride):
        k = 0
        for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
            if k >= n: break
            if j % stride: continue
            k += 1
            yield ds, ex


# ======================================================================================= eval
if args.mode == "eval":
    path = os.path.join(args.out, "preds.jsonl")
    done = {(r["ds"], r["qid"]) for r in map(json.loads, open(path)) if "qid" in r} if os.path.exists(path) else set()
    fout = open(path, "a")
    if not done:
        fout.write(json.dumps({"meta": meta, "settings": NAMES}) + "\n")
    t0, n_q, agg = time.time(), 0, {}
    for ds, ex in questions(args.n):
        qid = str(ex["questionId"])
        if (ds, qid) in done: continue
        img, q, golds = ex["image"].convert("RGB"), ex["question"], list(ex["answers"])
        rec = {"ds": ds, "qid": qid, "answers": golds, "rows": {}}
        g1 = G1.get((ds, qid))
        for nm in ("stock280", "stock560", "stock1120"):
            if g1 is not None and nm in g1["rows"]:
                rec["rows"][nm] = dict(g1["rows"][nm], source="gate1")
        sc, src = scores_for(ds, qid, img, q)
        rec["oracle_source"] = src
        with torch.no_grad():
            pv, pos, Wp, Hp = aligned(img)
            # u_L16: merge only after the last layer = 6x6 average of the final 1120-resolution patches
            out = fov.suffix(fov.prefix(pv, pos, 16), pos, Wp, Hp, 16, torch.zeros(Hp // 6, Wp // 6, dtype=torch.bool), "topleft")
            ti, pix = text_inputs(q, [out["page"].shape[0]])
            p = generate(ti, pix, [proj(out["page"][None])[0]])[0]
            rec["rows"]["u_L16"] = {"pred": p, "anls": anls(p, golds), "tokens": int(out["page"].shape[0])}
            pages = {}
            for B in args.pages:
                ppv, ppos, pWp, pHp = page_pixels(img, B)
                pages[B] = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
            groups = {}
            for nm in NAMES:
                B = int(nm.split("_p")[1].split("_")[0])
                s, k = band_rows(nm, sc, qid)
                S = proj(band_tokens(pv, pos, Wp, s, k))[0]
                key = (B, pages[B].shape[0], S.shape[0])
                groups.setdefault(key, []).append((nm, torch.cat([pages[B], S], 0), {"band_start": s, "band_rows": k}))
            for (B, n_p, n_s), rows in groups.items():
                ti, pix = text_inputs(q, [n_p, n_s])
                preds = generate(ti, pix, [F for _, F, _ in rows])
                for (nm, F, info), p in zip(rows, preds):
                    rec["rows"][nm] = {"pred": p, "anls": anls(p, golds), "tokens": n_p + n_s, **info}
        fout.write(json.dumps(rec) + "\n"); fout.flush(); n_q += 1
        for nm, v in rec["rows"].items(): agg.setdefault((ds, nm), []).append(v["anls"])
        if n_q % 25 == 0:
            line = "; ".join(f"{l} {sum(v) / len(v):.3f}" for (d, l), v in agg.items() if d == ds)
            print(f"[{n_q}] {ds} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.2f} s/question, peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB) | {line}", flush=True)
    fout.close()
    print("FINAL " + "; ".join(f"{d}/{l} {sum(v) / len(v):.3f} (n={len(v)})" for (d, l), v in agg.items()), flush=True)
    print("DONE", flush=True)
    os._exit(0)


# ======================================================================================= timing
@torch.no_grad()
def t_stock(it, N):
    t0 = sync(); b = stock_inputs(it["img"], it["q"], N)
    t1 = sync()
    w, h = token_grid(b["image_position_ids"][0], 3)
    n = 9 * w * h
    T = encode_pool3(b["pixel_values"][:, :n], b["image_position_ids"][:, :n], 3 * w, 3 * h)
    t2 = sync()
    tok = int(run_fast(b, proj(T), (b["pixel_values"], b["image_position_ids"])).logits[0, -1].argmax())
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0}, tok, {"tokens": w * h}


@torch.no_grad()
def t_twoscale(it, nm):
    B = int(nm.split("_p")[1].split("_")[0])
    sc = it["scores"]
    ch, cw = sc.shape
    f = int(nm.split("_f")[1].split("_")[0]) / 100
    k = min(ch, max(1, round(f * ch)))
    t0 = sync()
    ppv, ppos, pWp, pHp = page_pixels(it["img"], B)
    pv, pos, Wp, Hp = aligned(it["img"])
    ti, pix = text_inputs(it["q"], [(pWp // 3) * (pHp // 3), 2 * k * (Wp // 3)])
    t1 = sync()
    s, kk = band_rows(nm, sc, it["qid"])     # oracle band from precomputed scores; random band computed here
    assert kk == k
    toks = torch.cat([encode_pool3(ppv, ppos, pWp, pHp), band_tokens(pv, pos, Wp, s, k)], 1)
    t2 = sync()
    tok = int(run_fast(ti, proj(toks), pix).logits[0, -1].argmax())
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0}, tok, {"tokens": int(toks.shape[1])}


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
        qid = str(ex["questionId"])
        sc, src = scores_for(ds, qid, img, ex["question"])
        tc = {}
        for lab, fn, sz in (("text_tiny_1img", text_tiny, [1081]), ("text_tiny_2img", text_tiny, [260, 520]), ("text_fast_2img", text_fast, [260, 520])):
            v = []
            for _ in range(3):
                a = sync(); fn(ex["question"], sz); v.append((sync() - a) * 1000)
            tc[lab] = statistics.median(v)
        items.append({"ds": ds, "qid": qid, "img": img, "q": ex["question"], "size": list(img.size), "scores": sc, "oracle_source": src, "text_ms": tc})
        k += 1
print(f"{len(items)} pages", flush=True)
SETTINGS = [(f"stock{N}", lambda it, N=N: t_stock(it, N)) for N in (280, 560, 1120)] + [(nm, lambda it, nm=nm: t_twoscale(it, nm)) for nm in NAMES]
for it in items[:args.warmup]:
    for name, fn in SETTINGS: fn(it)
fout = open(os.path.join(args.out, "raw.jsonl"), "w")
fout.write(json.dumps({"meta": meta}) + "\n")
t_start, agg = time.time(), {}
for i, it in enumerate(items):
    for name, fn in SETTINGS:
        runs = [fn(it) for _ in range(args.reps)]
        ms = {k_: statistics.median(r[0][k_] for r in runs) * 1000 for k_ in runs[0][0]}
        fout.write(json.dumps({"ds": it["ds"], "qid": it["qid"], "setting": name, "size": it["size"], "ms": ms, "first_token": runs[0][1],
                               "oracle_source": it["oracle_source"], "text_ms": it["text_ms"], **(runs[0][2] or {})}) + "\n")
        agg.setdefault((it["ds"], name), []).append(ms)
    fout.flush()
    if (i + 1) % 20 == 0:
        print(f"{i + 1}/{len(items)} pages, {time.time() - t_start:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
fout.close()
lines = ["| Dataset | Setting | n | total ms (mean) | pre | vision | llm |", "|---|---|---|---|---|---|---|"]
for (ds, name), v in agg.items():
    m = lambda k_: sum(x[k_] for x in v) / len(v)
    lines.append(f"| {ds} | {name} | {len(v)} | {m('total'):.1f} | {m('pre'):.1f} | {m('vision'):.1f} | {m('llm'):.1f} |")
open(os.path.join(args.out, "timing_summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
print("DONE", flush=True)
os._exit(0)
