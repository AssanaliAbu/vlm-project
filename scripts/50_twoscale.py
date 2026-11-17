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
first token, stages pre / vision / llm, median of 3; the oracle's own pass is not timed),
selftest (2026-11-17: crop-first band vs the old band on the first N questions per set).
Band path (2026-11-17, `--band-path`): `full` (default, the run of commit 15e73f0) resizes and
patchifies the WHOLE page at the 1120-aligned size and cuts the band out of it; `crop` computes
the aligned size from the original size with the processor's own arithmetic (no pixel work),
crops the band's rows (plus a margin for the bicubic filter's support) from the ORIGINAL image,
resizes only the crop with the processor's filter at the full-page scale, cuts the margin, and
patchifies on the GPU (uint8 upload, rescale there), with the band's original patch positions.
Extra selector rows (`--page-selector`, eval only): ts_pB_f25_aB = the band chosen from the
layer-29 last-token attention of the stock PAGE pass at budget B (same Readout as gate 1), summed
per token row of the page grid and mapped to the 1120 grid's cell rows by overlap of height.
Usage: python scripts/50_twoscale.py --mode eval --out DIR --gate1 GATE1_DIR [--n 500] [--band-path crop]
"""
import argparse, hashlib, json, math, os, statistics, sys, time, zlib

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
ap.add_argument("--mode", required=True, choices=["eval", "timing", "selftest"])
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
ap.add_argument("--band-path", choices=["full", "crop"], default="full", help="how the band's pixels are made (see docstring)")
ap.add_argument("--page-selector", action="store_true", help="eval: extra rows ts_pB_f25_aB (band from the page pass's own attention)")
ap.add_argument("--no-u16", action="store_true", help="eval: skip the u_L16 reference row")
ap.add_argument("--timing-full-oracle", action="store_true", help="timing: also the oracle settings with the old full path (suffix _full)")
ap.add_argument("--first", default="InfographicVQA", choices=["InfographicVQA", "DocVQA"], help="dataset processed first")
ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (2026-11-17: set to the container's CPU quota; default = torch's choice)")
ap.add_argument("--selftest-n", type=int, default=20)
ap.add_argument("--selftest-max-diff", type=int, default=3, help="selftest fails if answers differ on more questions than this (per setting and set)")
args = ap.parse_args()
SETS = [args.first] + [d for d in ("InfographicVQA", "DocVQA") if d != args.first]
STRIDE = {"InfographicVQA": args.stride[0], "DocVQA": args.stride[1]}
os.makedirs(args.out, exist_ok=True)

if args.threads:
    torch.set_num_threads(args.threads)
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
        "mode": args.mode, "args": vars(args), "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count()}
print(json.dumps(meta), flush=True)
G1 = {(r["ds"], r["qid"]): r for r in map(json.loads, open(os.path.join(args.gate1, "eval", "preds.jsonl"))) if "qid" in r}
print(f"gate 1 rows: {len(G1)}", flush=True)
NAMES = [f"ts_p{B}_f{int(round(100 * f))}_{s}" for B in args.pages for f in args.fracs for s in ("o", "r")]
SEL_NAMES = [f"ts_p{B}_f25_a{B}" for B in args.pages] if args.page_selector else []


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


# ------------------------------------------------------------------ crop-first band (2026-11-17)
IP = proc.image_processor
IPMOD = sys.modules[type(IP).__module__]
TV = hasattr(IPMOD, "tvF")                      # torchvision backend (else the PIL backend)
assert IP.patch_size == 16 and not IP.do_normalize and IP.do_rescale and int(IP.resample) == 3   # 3 = BICUBIC
print(f"image processor {type(IP).__name__} ({'torchvision' if TV else 'PIL'} backend), resample {IP.resample}, "
      f"rescale {IP.rescale_factor}", flush=True)


def aligned_size(img):
    """Resized (W, H) of gate 1's aligned 1120 grid, by the processor's own arithmetic (no pixel work)."""
    W0, H0 = img.size
    Ht, Wt = IPMOD.get_aspect_ratio_preserving_size(height=H0, width=W0, patch_size=16, max_patches=280 * 36, pooling_kernel_size=6)
    return Wt, Ht


def _aa(x, size, scale_h, cast):
    """Bicubic antialiased resize as torchvision's resize_image (x [1, 3, h, w] uint8, PIL layout);
    scale_h (out / in) fixes the vertical sampling scale independently of the crop's height."""
    y = x.float() if cast else x
    y = torch.ops.aten._upsample_bicubic2d_aa.default(y, list(size), False, scale_h, None)
    if cast:
        y = y.clamp_(0, 255).round_().to(torch.uint8)
    return y


RESIZE_CAST = None
if TV:
    tvF = IPMOD.tvF
    _g = torch.Generator().manual_seed(0)
    _probe = [(torch.randint(0, 256, (1, h, w, 3), generator=_g, dtype=torch.uint8).permute(0, 3, 1, 2), sz)
              for h, w, sz in ((517, 389, (288, 192)), (301, 211, (480, 384)))]
    for _cast in (False, True):
        try:
            if all(torch.equal(_aa(x, sz, None, _cast), tvF.resize(x[0], list(sz), interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)[None])
                   for x, sz in _probe):
                RESIZE_CAST = _cast
                break
        except RuntimeError as e:
            print(f"resize variant cast={_cast} unavailable: {e}", flush=True)
    assert RESIZE_CAST is not None, "no resize variant reproduces tvF.resize"
    print(f"crop resize reproduces tvF.resize bit for bit (float cast: {RESIZE_CAST})", flush=True)


def band_crop(img, Wt, Ht, s, k):
    """Crop-first band: pixels and ORIGINAL positions of the patch rows of cell rows [s, s + k) of the
    aligned 1120 grid, made from a crop of the original image. -> (pv [1, 6k*Wp, 768] fp32 on dev,
    pos [1, 6k*Wp, 2] on dev, info)."""
    W0, H0 = img.size
    Wp = Wt // 16
    a, b = 96 * s, 96 * (s + k)                 # rows of the resized (aligned) image
    if (Wt, Ht) == (W0, H0):                    # the processor does not resize such an image
        x = torch.from_numpy(__import__("numpy").asarray(img.crop((0, a, W0, b)))).permute(2, 0, 1)
        info = {"rows_in": b - a, "err": 0.0}
    elif TV:
        sy = H0 / Ht                            # input rows per output row (the full resize's scale)
        m = math.ceil(2 * max(1.0, sy) / sy) + 2        # output rows of margin > the filter's support
        if a - m <= 0:
            a2 = 0
        else:   # crop start a2 * sy on (or near) an integer input row, so the crop's rows sample at the full resize's
                # centres: the nearest start with error <= 0.002 input px, else the smallest error within 192 rows
            cand = range(a - m, max(0, a - m - 192) - 1, -1)
            err = lambda t: abs(t * sy - round(t * sy))
            a2 = next((t for t in cand if err(t) <= 0.002), None)
            if a2 is None:
                a2 = min(cand, key=lambda t: (err(t), -t))
        r0 = round(a2 * sy)
        if b + m >= Ht:
            b2, r1 = Ht, H0
        else:
            b2 = b + m
            r1 = min(H0, math.ceil(b2 * sy) + 2)
        x = tvF.pil_to_tensor(img.crop((0, r0, W0, r1)))[None]
        x = _aa(x, (b2 - a2, Wt), Ht / H0, RESIZE_CAST)[0, :, a - a2:b - a2]
        info = {"rows_in": r1 - r0, "err": float(r0 - a2 * sy)}
    else:                                       # PIL backend: PIL's box resize samples exactly the full resize's rows
        sy = H0 / Ht
        im = img.resize((Wt, b - a), resample=Image.Resampling.BICUBIC, box=(0, a * sy, W0, b * sy))
        x = torch.from_numpy(__import__("numpy").asarray(im).copy()).permute(2, 0, 1)
        info = {"rows_in": None, "err": 0.0}
    t = x.contiguous().to(dev) * IP.rescale_factor                          # uint8 upload, rescale on the GPU
    pv = t.reshape(3, 6 * k, 16, Wp, 16).permute(1, 3, 2, 4, 0).reshape(1, 6 * k * Wp, 768)   # convert_image_to_patches
    gx, gy = torch.meshgrid(torch.arange(Wp, device=dev), torch.arange(6 * s, 6 * (s + k), device=dev), indexing="xy")
    return pv, torch.stack([gx, gy], -1).reshape(1, -1, 2), info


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


@torch.no_grad()
def page_att_band(page_feats, pw, ph, q, cw, ch, f=0.25):
    """Extra selector (2026-11-17): layer-29 last-token attention of the plain stock page pass
    ([page][question], the page's projected tokens `page_feats`, token grid pw x ph), mean over heads,
    summed per token row, mapped to the 1120 grid's ch cell rows by overlap of height fractions,
    then the contiguous window of round(f * ch) cell rows with the largest sum. -> (start, k, scores)."""
    ti, pix = text_inputs(q, [pw * ph])
    ro.on = True
    try:
        run_fast(ti, page_feats, pix, stop_after=29, head=False)
    finally:
        ro.on = False
    s0, e0 = image_runs(ti["input_ids"][0], img_tok)[0]
    r = ro.att[0][:, s0:e0].float().mean(0).reshape(ph, pw).sum(1).cpu()
    ep, ec = torch.arange(ph + 1) / ph, torch.arange(ch + 1) / ch
    ov = (torch.minimum(ep[1:, None], ec[None, 1:]) - torch.maximum(ep[:-1, None], ec[None, :-1])).clamp_min(0) * ph
    rc = (r[:, None] * ov).sum(0)
    m = band_cells(rc, cw, f)
    rows = m.any(1).nonzero().flatten()
    return int(rows[0]), int(rows.numel()), rc


def questions(n):
    for ds in SETS:
        stride = STRIDE[ds]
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
        fout.write(json.dumps({"meta": meta, "settings": NAMES + SEL_NAMES}) + "\n")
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
            Wt, Ht = aligned_size(img)
            Wp, Hp = Wt // 16, Ht // 16
            assert tuple(sc.shape) == (Hp // 6, Wp // 6), (sc.shape, Wt, Ht)
            if args.band_path == "full" or not args.no_u16:
                pv, pos, Wp_, Hp_ = aligned(img)
                assert (Wp_, Hp_) == (Wp, Hp), "aligned-size arithmetic differs from the processor"
            if not args.no_u16:
                # u_L16: merge only after the last layer = 6x6 average of the final 1120-resolution patches
                out = fov.suffix(fov.prefix(pv, pos, 16), pos, Wp, Hp, 16, torch.zeros(Hp // 6, Wp // 6, dtype=torch.bool), "topleft")
                ti, pix = text_inputs(q, [out["page"].shape[0]])
                p = generate(ti, pix, [proj(out["page"][None])[0]])[0]
                rec["rows"]["u_L16"] = {"pred": p, "anls": anls(p, golds), "tokens": int(out["page"].shape[0])}
            pages, pgrid = {}, {}
            for B in args.pages:
                ppv, ppos, pWp, pHp = page_pixels(img, B)
                pages[B], pgrid[B] = proj(encode_pool3(ppv, ppos, pWp, pHp))[0], (pWp // 3, pHp // 3)
            bcache = {}

            def band(s_, k_):
                if (s_, k_) not in bcache:
                    if args.band_path == "crop":
                        bpv, bpos, _ = band_crop(img, Wt, Ht, s_, k_)
                        bcache[(s_, k_)] = proj(encode_pool3(bpv, bpos, Wp, 6 * k_))[0]
                    else:
                        bcache[(s_, k_)] = proj(band_tokens(pv, pos, Wp, s_, k_))[0]
                return bcache[(s_, k_)]
            chosen = [(nm, int(nm.split("_p")[1].split("_")[0]), *band_rows(nm, sc, qid)) for nm in NAMES]
            for nm in SEL_NAMES:
                B = int(nm.split("_p")[1].split("_")[0])
                s_, k_, _ = page_att_band(pages[B], *pgrid[B], q, Wp // 6, Hp // 6, 0.25)
                chosen.append((nm, B, s_, k_))
            groups = {}
            for nm, B, s_, k_ in chosen:
                S = band(s_, k_)
                key = (B, pages[B].shape[0], S.shape[0])
                groups.setdefault(key, []).append((nm, torch.cat([pages[B], S], 0), {"band_start": s_, "band_rows": k_}))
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


# ======================================================================================= selftest
if args.mode == "selftest":
    # crop-first band vs the old band (whole page resized at the aligned 1120 size, band cut out):
    # grid size, positions, pixels, band tokens and answers, on the first N eval questions per set.
    res, fails = [], []
    for ds, ex in questions(args.selftest_n):
        qid = str(ex["questionId"])
        img, q, golds = ex["image"].convert("RGB"), ex["question"], list(ex["answers"])
        sc, src = scores_for(ds, qid, img, q)
        with torch.no_grad():
            pv, pos, Wp, Hp = aligned(img)
            Wt, Ht = aligned_size(img)
            r = {"ds": ds, "qid": qid, "size": list(img.size), "aligned": [Wt, Ht], "grid_ok": (Wp * 16, Hp * 16) == (Wt, Ht), "settings": {}}
            fpv, fpos, finfo = band_crop(img, Wt, Ht, 0, Hp // 6)           # the whole grid through the crop path
            r["whole_grid_maxdiff"] = float((fpv - pv).abs().max())
            r["whole_grid_pos_equal"] = bool(torch.equal(fpos, pos))
            for nm in NAMES + [f"ts_p{B}_f25_a{B}" for B in args.pages]:
                B = int(nm.split("_p")[1].split("_")[0])
                ppv, ppos, pWp, pHp = page_pixels(img, B)
                page = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
                if "_a" in nm:
                    s_, k_, _ = page_att_band(page, pWp // 3, pHp // 3, q, Wp // 6, Hp // 6, 0.25)
                    so, ko = band_rows(nm.split("_a")[0] + "_o", sc, qid)
                    r["settings"][nm] = {"band_start": s_, "band_rows": k_, "oracle_start": so}
                    continue
                s_, k_ = band_rows(nm, sc, qid)
                a, b = 6 * s_ * Wp, 6 * (s_ + k_) * Wp
                opv, opos = pv[:, a:b], pos[:, a:b]
                cpv, cpos, info = band_crop(img, Wt, Ht, s_, k_)
                d = (cpv - opv).abs()
                To, Tc = encode_pool3(opv, opos, Wp, 6 * k_), encode_pool3(cpv, cpos, Wp, 6 * k_)
                cos = torch.nn.functional.cosine_similarity(To[0].float(), Tc[0].float(), dim=-1)
                Po, Pc = proj(To)[0], proj(Tc)[0]
                pcos = torch.nn.functional.cosine_similarity(Po.float(), Pc.float(), dim=-1)
                e = {"band_start": s_, "band_rows": k_, "pos_equal": bool(torch.equal(cpos, opos)),
                     "pix_maxdiff": float(d.max()), "pix_maxdiff_255": float(d.max() * 255), "pix_meandiff_255": float(d.mean() * 255),
                     "frac_patches_differ": float((d.amax(-1) > 0).float().mean()), "tok_cos_min": float(cos.min()), "tok_cos_mean": float(cos.mean()),
                     "emb_cos_min": float(pcos.min()), "emb_cos_mean": float(pcos.mean()), **info}
                if nm.endswith("_o"):
                    ti, pix = text_inputs(q, [page.shape[0], Po.shape[0]])
                    po, pc = generate(ti, pix, [torch.cat([page, Po], 0), torch.cat([page, Pc], 0)])
                    e.update({"pred_full": po, "pred_crop": pc, "same_answer": po == pc, "anls_full": anls(po, golds), "anls_crop": anls(pc, golds)})
                r["settings"][nm] = e
        res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "settings"}), flush=True)
    summ = {"n": {d: sum(r["ds"] == d for r in res) for d in SETS}, "grid_ok": all(r["grid_ok"] for r in res),
            "whole_grid_maxdiff": max(r["whole_grid_maxdiff"] for r in res), "whole_grid_pos_equal": all(r["whole_grid_pos_equal"] for r in res),
            "per_setting": {}}
    for nm in NAMES:
        for d in SETS:
            E = [r["settings"][nm] for r in res if r["ds"] == d]
            row = {"pos_equal": all(e["pos_equal"] for e in E), "pix_maxdiff_255": max(e["pix_maxdiff_255"] for e in E),
                   "pix_meandiff_255": sum(e["pix_meandiff_255"] for e in E) / len(E),
                   "frac_patches_differ": sum(e["frac_patches_differ"] for e in E) / len(E),
                   "tok_cos_min": min(e["tok_cos_min"] for e in E), "tok_cos_mean": sum(e["tok_cos_mean"] for e in E) / len(E),
                   "emb_cos_min": min(e["emb_cos_min"] for e in E), "max_abs_err_rows": max(abs(e["err"]) for e in E),
                   "rows_in_mean": sum(e["rows_in"] or 0 for e in E) / len(E)}
            if nm.endswith("_o"):
                row.update({"answers_differ": sum(not e["same_answer"] for e in E), "of": len(E),
                            "anls_full": sum(e["anls_full"] for e in E) / len(E), "anls_crop": sum(e["anls_crop"] for e in E) / len(E)})
                if row["answers_differ"] > args.selftest_max_diff:
                    fails.append(f"{d}/{nm}: answers differ on {row['answers_differ']} of {len(E)}")
            summ["per_setting"][f"{d}/{nm}"] = row
    for nm in [f"ts_p{B}_f25_a{B}" for B in args.pages]:
        for d in SETS:
            E = [r["settings"][nm] for r in res if r["ds"] == d]
            summ["per_setting"][f"{d}/{nm}"] = {"same_start_as_oracle": sum(e["band_start"] == e["oracle_start"] for e in E), "of": len(E)}
    if not (summ["grid_ok"] and summ["whole_grid_pos_equal"]):
        fails.append("grid size or positions differ")
    summ["fails"] = fails
    json.dump({"meta": meta, "summary": summ, "items": res}, open(os.path.join(args.out, "selftest.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1), flush=True)
    print("SELFTEST " + ("FAIL: " + "; ".join(fails) if fails else "PASS"), flush=True)
    os._exit(3 if fails else 0)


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
    """Two-scale timing. Name suffix `_full` = the old band path; otherwise --band-path. The band
    choice (oracle lookup from the stored scores, or the seeded random start) is made before the
    clock starts (2026-11-17; the run of 15e73f0 timed it inside "vision", about 0.1 ms)."""
    path = "full" if nm.endswith("_full") else args.band_path
    base = nm[:-5] if nm.endswith("_full") else nm
    B = int(base.split("_p")[1].split("_")[0])
    s, k = it["bands"][base]
    t0 = sync()
    ppv, ppos, pWp, pHp = page_pixels(it["img"], B)
    ta = sync()
    if path == "full":
        pv, pos, Wp, Hp = aligned(it["img"])
        a, b = 6 * s * Wp, 6 * (s + k) * Wp
        bpv, bpos = pv[:, a:b], pos[:, a:b]
    else:
        Wt, Ht = aligned_size(it["img"])
        Wp = Wt // 16
        bpv, bpos, _ = band_crop(it["img"], Wt, Ht, s, k)
    tb = sync()
    ti, pix = text_inputs(it["q"], [(pWp // 3) * (pHp // 3), 2 * k * (Wp // 3)])
    t1 = sync()
    toks = torch.cat([encode_pool3(ppv, ppos, pWp, pHp), encode_pool3(bpv, bpos, Wp, 6 * k)], 1)
    t2 = sync()
    tok = int(run_fast(ti, proj(toks), pix).logits[0, -1].argmax())
    t3 = sync()
    return ({"pre": t1 - t0, "pre_page": ta - t0, "pre_band": tb - ta, "pre_text": t1 - tb, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0},
            tok, {"tokens": int(toks.shape[1]), "band_start": s, "band_rows": k})


items = []
for ds in SETS:
    stride = STRIDE[ds]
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
        Wt, Ht = aligned_size(img)
        assert tuple(sc.shape) == (Ht // 96, Wt // 96), (sc.shape, Wt, Ht)
        bands = {}
        for nm in NAMES:
            bands[nm] = band_rows(nm, sc, qid)
            assert bands[nm][1] == min(sc.shape[0], max(1, round(int(nm.split("_f")[1].split("_")[0]) / 100 * sc.shape[0])))
        tc = {}
        for lab, fn, sz in (("text_tiny_1img", text_tiny, [1081]), ("text_tiny_2img", text_tiny, [260, 520]), ("text_fast_2img", text_fast, [260, 520])):
            v = []
            for _ in range(3):
                a = sync(); fn(ex["question"], sz); v.append((sync() - a) * 1000)
            tc[lab] = statistics.median(v)
        items.append({"ds": ds, "qid": qid, "img": img, "q": ex["question"], "size": list(img.size), "scores": sc, "bands": bands, "oracle_source": src, "text_ms": tc})
        k += 1
print(f"{len(items)} pages", flush=True)
TS = NAMES + ([nm + "_full" for nm in NAMES if nm.endswith("_o")] if args.timing_full_oracle else [])
SETTINGS = [(f"stock{N}", lambda it, N=N: t_stock(it, N)) for N in (280, 560, 1120)] + [(nm, lambda it, nm=nm: t_twoscale(it, nm)) for nm in TS]
print("timing settings: " + ", ".join(n for n, _ in SETTINGS) + f"; band path {args.band_path}; order {SETS}", flush=True)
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
lines.append("")
lines.append(f"band path {args.band_path}; pre sub-stages (two-scale rows): " + "; ".join(
    f"{ds}/{name} page {sum(x['pre_page'] for x in v) / len(v):.1f}, band {sum(x['pre_band'] for x in v) / len(v):.1f}, text {sum(x['pre_text'] for x in v) / len(v):.1f}"
    for (ds, name), v in agg.items() if "pre_page" in v[0]))
open(os.path.join(args.out, "timing_summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
print("DONE", flush=True)
os._exit(0)
