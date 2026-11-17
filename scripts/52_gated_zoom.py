"""Confidence-gated self-zoom on the frozen Gemma 4 E4B (2026-11-17; rule and gate choice in
notes/decisions.md, "Confidence-gated self-zoom"). Nothing is trained.

Policy for one question at page budget B in {280, 560}:
  FIRST LOOK  stock page pass at budget B (image processor at max_soft_tokens=B, stock encoder,
              3x3 pool, one LLM prefill with the fast prefill of scripts/38). From this ONE pass:
              the first-token distribution (gate signal) and the layer-29 last-token attention
              over the image tokens (gate 1's Readout, a hook; no eager attention).
  GATE        confidence >= T(B): answer from the first look.
  ZOOM        else: full-width band of round(0.25 * cell rows) of the aligned 1120 grid, chosen
              from that attention exactly as scripts/50's ts_pB_f25_aB rows (crop-first band
              path), encoded in its own encoder pass; ONE more LLM pass on
              [page tokens of the first look, not re-encoded][band][question].
Modes:
  eval    (--split calib|test) per-question rows: stockB (= first look, with gate signals),
          ts_pB_f25_aB (zoom through the policy's code path), calib also stock1120 (same
          trimmed page path at 1120); test copies stock1120 from the stored twoscale2 file;
          --two-band adds ts_pB_2b_aB (two non-overlapping bands of the same total height).
  timing  60 distinct pages per set from the test question list; batch 1; PIL image -> first
          token of the FINAL answer; median of --reps; --warmup pages; executes the real gate
          decision per question with thresholds from --gate (gate.json).
Splits: test = InfoVQA val j % 5 == 0, DocVQA val j % 10 == 0 (first 500 each; the twoscale2
questions); calib = j % 5 == 1 / j % 10 == 1 (first 300 each).
Usage: python scripts/52_gated_zoom.py --mode eval --split calib --out DIR --n 300
"""
import argparse, hashlib, json, math, os, statistics, sys, time

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.fovea import band_cells  # noqa: E402
from merger.mixed import Injector, anls, image_runs, prompt_for, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill, Readout, crop_cache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["eval", "timing"])
ap.add_argument("--split", choices=["calib", "test"], default="test")
ap.add_argument("--out", required=True)
ap.add_argument("--stored", default=os.path.join(ROOT, "outputs/results/fovea_gates/twoscale2/eval/preds.jsonl"),
                help="twoscale2 per-question file (test: stock1120 copied from it)")
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--pages", type=int, nargs="+", default=[280, 560])
ap.add_argument("--two-band", action="store_true", help="eval: extra rows ts_pB_2b_aB")
ap.add_argument("--gate", default=None, help="timing: gate.json from scripts/53 --stage gate")
ap.add_argument("--kv", action="store_true", help="timing: extra variants with the page's keys/values reused in the zoom pass")
ap.add_argument("--timing-n", type=int, default=60)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--first", default="InfographicVQA", choices=["InfographicVQA", "DocVQA"])
ap.add_argument("--threads", type=int, default=None)
args = ap.parse_args()
SETS = [args.first] + [d for d in ("InfographicVQA", "DocVQA") if d != args.first]
STRIDE = {"InfographicVQA": 5, "DocVQA": 10}
REM = 0 if args.split == "test" else 1
os.makedirs(args.out, exist_ok=True)

if args.threads:
    torch.set_num_threads(args.threads)
MID, dev = "google/gemma-4-E4B-it", "cuda"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert n_train == 0
print(f"trainable parameters: {n_train} (Gemma frozen, nothing trained)", flush=True)
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
inj, fast, ro = Injector(model), FastPrefill(lm), Readout(lm, 29)
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
TINY = Image.new("RGB", (96, 96), "white")
TEXT = ("input_ids", "attention_mask", "mm_token_type_ids")
EOS = model.generation_config.eos_token_id
EOS = set(EOS if isinstance(EOS, (list, tuple)) else [EOS])
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "mode": args.mode, "args": vars(args), "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(),
        "trainable_params": n_train, "sliding_window": getattr(lm.config, "sliding_window", None), "eos": sorted(EOS)}
print(json.dumps(meta), flush=True)


def sync():
    torch.cuda.synchronize(); return time.perf_counter()


def proj(x):
    return core.embed_vision(inputs_embeds=x)


@torch.no_grad()
def encode_pool3(pv, pos, Wp, Hp):
    """Stock encoder on the given patches, 3x3 pool, x sqrt(768) (as scripts/50)."""
    pad = torch.zeros(pos.shape[:2], dtype=torch.bool, device=dev)
    hs = vt.encoder(inputs_embeds=vt.patch_embedder(pv, pos, pad), attention_mask=~pad, pixel_position_ids=pos).last_hidden_state
    return (hs.float().reshape(1, Hp // 3, 3, Wp // 3, 3, -1).mean((2, 4)).reshape(1, -1, hs.shape[-1]) * vt.pooler.root_hidden_size).to(hs.dtype)


def page_pixels(img, B):
    b = proc.image_processor(images=[img], max_soft_tokens=B, pooling_kernel_size=3, return_tensors="pt")
    w, h = token_grid(b["image_position_ids"][0], 3)
    n = 9 * w * h
    return b["pixel_values"][:, :n].to(dev), b["image_position_ids"][:, :n].to(dev), 3 * w, 3 * h


# ------------------------------------------------------------------ crop-first band (copied from scripts/50, commit 6cc9264)
IP = proc.image_processor
IPMOD = sys.modules[type(IP).__module__]
TV = hasattr(IPMOD, "tvF")
assert IP.patch_size == 16 and not IP.do_normalize and IP.do_rescale and int(IP.resample) == 3


def aligned_size(img):
    W0, H0 = img.size
    Ht, Wt = IPMOD.get_aspect_ratio_preserving_size(height=H0, width=W0, patch_size=16, max_patches=280 * 36, pooling_kernel_size=6)
    return Wt, Ht


def _aa(x, size, scale_h, cast):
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
    W0, H0 = img.size
    Wp = Wt // 16
    a, b = 96 * s, 96 * (s + k)
    if (Wt, Ht) == (W0, H0):
        x = torch.from_numpy(__import__("numpy").asarray(img.crop((0, a, W0, b)))).permute(2, 0, 1)
    elif TV:
        sy = H0 / Ht
        m = math.ceil(2 * max(1.0, sy) / sy) + 2
        if a - m <= 0:
            a2 = 0
        else:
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
    else:
        sy = H0 / Ht
        im = img.resize((Wt, b - a), resample=Image.Resampling.BICUBIC, box=(0, a * sy, W0, b * sy))
        x = torch.from_numpy(__import__("numpy").asarray(im).copy()).permute(2, 0, 1)
    t = x.contiguous().to(dev) * IP.rescale_factor
    pv = t.reshape(3, 6 * k, 16, Wp, 16).permute(1, 3, 2, 4, 0).reshape(1, 6 * k * Wp, 768)
    gx, gy = torch.meshgrid(torch.arange(Wp, device=dev), torch.arange(6 * s, 6 * (s + k), device=dev), indexing="xy")
    return pv, torch.stack([gx, gy], -1).reshape(1, -1, 2)


# ------------------------------------------------------------------ text path (as scripts/50)
_TRIG = proc(text=[prompt_for(proc, "x", ("image", "text"))], images=[[TINY]], max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
TRIGGER = (_TRIG["pixel_values"].to(dev), _TRIG["image_position_ids"].to(dev))


def text_tiny(q, sizes):
    tb = proc(text=[prompt_for(proc, q, ("image",) * len(sizes) + ("text",))], images=[[TINY] * len(sizes)],
              max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


def text_fast(q, sizes):
    s = prompt_for(proc, q, ("image",) * len(sizes) + ("text",)).replace(proc.image_token, proc.boi_token + proc.image_token + proc.eoi_token)
    tb = proc.tokenizer([s], padding=True, return_tensors="pt")
    tb = {"input_ids": tb["input_ids"], "attention_mask": tb["attention_mask"],
          "mm_token_type_ids": torch.tensor(proc.create_mm_token_type_ids(tb["input_ids"]))}
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


for _q, _sz in (("What is the total?", [260, 520]), ("Who signed the letter on page two?", [1081])):
    a, b = text_tiny(_q, _sz), text_fast(_q, _sz)
    assert all(torch.equal(a[k], b[k]) for k in TEXT), "text_fast differs from the processor's text"
print("text_fast == processor text (checked)", flush=True)


def stock_inputs(img, q, N):
    return proc(text=[prompt_for(proc, q, ("image", "text"))], images=[[img]], max_soft_tokens=N,
                pooling_kernel_size=3, return_tensors="pt").to(dev)


@torch.no_grad()
def run_fast(ti, feats, pix, cache=None, use_cache=False):
    kw = {k: ti[k] for k in TEXT if k in ti}
    kw["pixel_values"], kw["image_position_ids"] = pix
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        with fast(None):
            return model(**kw, past_key_values=cache, use_cache=use_cache)
    finally:
        inj.feats = None


@torch.no_grad()
def generate(ti, feats):
    """Greedy, batch 1. -> (answer, generated ids, mean max-probability over the answer tokens)."""
    kw = {k: ti[k] for k in TEXT if k in ti}
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        o = model.generate(**kw, pixel_values=TRIGGER[0], image_position_ids=TRIGGER[1], max_new_tokens=args.max_new,
                           do_sample=False, output_logits=True, return_dict_in_generate=True)
    finally:
        inj.feats = None
    ids = o.sequences[0, kw["input_ids"].shape[1]:].tolist()
    mp = []
    for t, lg in zip(ids, o.logits):
        if t in EOS: break
        mp.append(float(torch.softmax(lg[0].float(), -1).max()))
    return proc.decode(ids, skip_special_tokens=True).strip(), ids, (sum(mp) / len(mp) if mp else None)


def signals(logits):
    """First-token distribution -> confidence signals (higher = more confident for all three)."""
    p = torch.softmax(logits.float(), -1)
    t2 = p.topk(2).values
    ent = float(-(p * torch.log(p.clamp_min(1e-30))).sum())
    return {"maxp": float(t2[0]), "margin": float(t2[0] - t2[1]), "neg_entropy": -ent}


def att_rows(ti, pw, ph):
    s0, e0 = image_runs(ti["input_ids"][0], img_tok)[0]
    return ro.att[0][:, s0:e0].float().mean(0).reshape(ph, pw).sum(1).cpu()


def cell_row_scores(r, ph, ch):
    """Token-row attention of the page grid mapped to the 1120 grid's ch cell rows by overlap of
    height fractions (scripts/50 page_att_band)."""
    ep, ec = torch.arange(ph + 1) / ph, torch.arange(ch + 1) / ch
    ov = (torch.minimum(ep[1:, None], ec[None, 1:]) - torch.maximum(ep[:-1, None], ec[None, :-1])).clamp_min(0) * ph
    return (r[:, None] * ov).sum(0)


def one_band(rc, cw, f=0.25):
    m = band_cells(rc, cw, f)
    rows = m.any(1).nonzero().flatten()
    return int(rows[0]), int(rows.numel())


def two_bands(rc, f=0.25):
    """Two non-overlapping full-width bands with the total height of one f-band: heights
    ceil(k / 2) and floor(k / 2); the first = the top window of its height, the second = the top
    window of its height among windows that do not overlap the first."""
    ch = rc.numel()
    k = min(ch, max(1, round(f * ch)))
    ka, kb = (k + 1) // 2, k // 2
    sa = max(range(ch - ka + 1), key=lambda i: (float(rc[i:i + ka].sum()), -i))
    bands = [(sa, ka)]
    if kb:
        ok = [t for t in range(ch - kb + 1) if t + kb <= sa or t >= sa + ka]
        if ok:
            bands.append((max(ok, key=lambda i: (float(rc[i:i + kb].sum()), -i)), kb))
    return sorted(bands)


def questions(n):
    for ds in SETS:
        k = 0
        for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
            if k >= n: break
            if j % STRIDE[ds] != REM: continue
            k += 1
            yield ds, ex


# ======================================================================================= eval
if args.mode == "eval":
    STORED = {}
    if args.split == "test":
        STORED = {(r["ds"], r["qid"]): r for r in map(json.loads, open(args.stored)) if "qid" in r}
        print(f"stored twoscale2 rows: {len(STORED)}", flush=True)
    path = os.path.join(args.out, "preds.jsonl")
    done = {(r["ds"], r["qid"]) for r in map(json.loads, open(path)) if "qid" in r} if os.path.exists(path) else set()
    fout = open(path, "a")
    if not done:
        fout.write(json.dumps({"meta": meta}) + "\n")
    t0, n_q, agg = time.time(), 0, {}
    for ds, ex in questions(args.n):
        qid = str(ex["questionId"])
        if (ds, qid) in done: continue
        img, q, golds = ex["image"].convert("RGB"), ex["question"], list(ex["answers"])
        rec = {"ds": ds, "qid": qid, "answers": golds, "rows": {}}
        with torch.no_grad():
            Wt, Ht = aligned_size(img)
            Wp, cw, ch = Wt // 16, Wt // 96, Ht // 96
            bcache = {}

            def band(s_, k_):
                if (s_, k_) not in bcache:
                    bpv, bpos = band_crop(img, Wt, Ht, s_, k_)
                    bcache[(s_, k_)] = proj(encode_pool3(bpv, bpos, Wp, 6 * k_))[0]
                return bcache[(s_, k_)]
            for B in args.pages:
                ppv, ppos, pWp, pHp = page_pixels(img, B)
                pw, ph = pWp // 3, pHp // 3
                page = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
                ti1 = text_fast(q, [pw * ph])
                ro.on = True
                try:
                    lg = run_fast(ti1, page, TRIGGER).logits[0, -1]
                finally:
                    ro.on = False
                sig, ftok = signals(lg), int(lg.argmax())
                rc = cell_row_scores(att_rows(ti1, pw, ph), ph, ch)
                pred, ids, mtp = generate(ti1, page)
                rec["rows"][f"stock{B}"] = {"pred": pred, "anls": anls(pred, golds), "tokens": pw * ph, **sig, "mean_tok_maxp": mtp,
                                            "fast_first_tok": ftok, "gen_first_tok": ids[0] if ids else None}
                s_, k_ = one_band(rc, cw)
                S = band(s_, k_)
                ti2 = text_fast(q, [pw * ph, S.shape[0]])
                pz, _, _ = generate(ti2, torch.cat([page, S], 0))
                rec["rows"][f"ts_p{B}_f25_a{B}"] = {"pred": pz, "anls": anls(pz, golds), "tokens": pw * ph + S.shape[0], "band_start": s_, "band_rows": k_}
                if args.two_band:
                    bs = two_bands(rc)
                    S2 = torch.cat([band(a_, b_) for a_, b_ in bs], 0)
                    ti3 = text_fast(q, [pw * ph, S2.shape[0]])
                    p2, _, _ = generate(ti3, torch.cat([page, S2], 0))
                    rec["rows"][f"ts_p{B}_2b_a{B}"] = {"pred": p2, "anls": anls(p2, golds), "tokens": pw * ph + S2.shape[0], "bands": bs}
            if args.split == "calib":
                ppv, ppos, pWp, pHp = page_pixels(img, 1120)
                page = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
                pred, _, _ = generate(text_fast(q, [page.shape[0]]), page)
                rec["rows"]["stock1120"] = {"pred": pred, "anls": anls(pred, golds), "tokens": int(page.shape[0])}
            else:
                st = STORED[(ds, qid)]
                rec["rows"]["stock1120"] = dict(st["rows"]["stock1120"], source="twoscale2")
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
GATE = json.load(open(args.gate)) if args.gate else None
SIG = GATE["signal"] if GATE else "maxp"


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
def t_plain(it, B):
    """First-look path without the read-out (no attention hook, no signal)."""
    img, q = it["img"], it["q"]
    t0 = sync()
    ppv, ppos, pWp, pHp = page_pixels(img, B)
    ti1 = text_fast(q, [(pWp // 3) * (pHp // 3)])
    t1 = sync()
    T = encode_pool3(ppv, ppos, pWp, pHp)
    t2 = sync()
    tok = int(run_fast(ti1, proj(T)[0], TRIGGER).logits[0, -1].argmax())
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0}, tok, {"tokens": (pWp // 3) * (pHp // 3)}


@torch.no_grad()
def t_policy(it, B, T, kv=False):
    """The policy as deployed: first look (with read-out and signal), gate, zoom if needed.
    Stages: pre / vision / llm of the first look; band_pre (band choice from the attention,
    aligned size, crop, resize, upload, patchify, text) / band_vision / llm2 of the zoom."""
    img, q = it["img"], it["q"]
    z = {"band_pre": 0.0, "band_vision": 0.0, "llm2": 0.0}
    t0 = sync()
    ppv, ppos, pWp, pHp = page_pixels(img, B)
    pw, ph = pWp // 3, pHp // 3
    ti1 = text_fast(q, [pw * ph])
    t1 = sync()
    page = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
    t2 = sync()
    ro.on = True
    try:
        out = run_fast(ti1, page, TRIGGER, use_cache=kv)
    finally:
        ro.on = False
    lg = out.logits[0, -1]
    c = signals(lg)[SIG]
    tok = int(lg.argmax())
    t3 = sync()
    st = {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2}
    if c >= T:
        return {**st, **z, "total": t3 - t0}, tok, {"zoom": 0, "conf": c, "tokens": pw * ph}
    Wt, Ht = aligned_size(img)
    Wp, cw, ch = Wt // 16, Wt // 96, Ht // 96
    s, k = one_band(cell_row_scores(att_rows(ti1, pw, ph), ph, ch), cw)
    bpv, bpos = band_crop(img, Wt, Ht, s, k)
    ti2 = text_fast(q, [pw * ph, 2 * k * (Wp // 3)])
    t4 = sync()
    S = proj(encode_pool3(bpv, bpos, Wp, 6 * k))[0]
    t5 = sync()
    if kv:
        ids1, ids2 = ti1["input_ids"][0], ti2["input_ids"][0]
        n = min(ids1.numel(), ids2.numel())
        d = (ids1[:n] != ids2[:n]).nonzero().flatten()
        P = int(d[0]) if d.numel() else n
        sfx = {k_: (torch.ones_like(v[:, P:]) if k_ == "attention_mask" else v[:, P:]) for k_, v in ti2.items()}
        cache = crop_cache(out.past_key_values, ids1.numel() - P)
        tok = int(run_fast(sfx, S, TRIGGER, cache=cache, use_cache=True).logits[0, -1].argmax())
    else:
        tok = int(run_fast(ti2, torch.cat([page, S], 0), TRIGGER).logits[0, -1].argmax())
    t6 = sync()
    return ({**st, "band_pre": t4 - t3, "band_vision": t5 - t4, "llm2": t6 - t5, "total": t6 - t0}, tok,
            {"zoom": 1, "conf": c, "tokens": pw * ph + S.shape[0], "band_start": s, "band_rows": k})


items = []
for ds in SETS:
    seen, k = set(), 0
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
        if k >= args.timing_n: break
        if j % STRIDE[ds] != REM: continue
        img = ex["image"].convert("RGB")
        key = hashlib.md5(img.resize((32, 32)).tobytes()).hexdigest()
        if key in seen: continue
        seen.add(key)
        items.append({"ds": ds, "qid": str(ex["questionId"]), "img": img, "q": ex["question"], "size": list(img.size)})
        k += 1
print(f"{len(items)} pages; gate signal {SIG}; thresholds {GATE['T'] if GATE else None}", flush=True)
INF = float("inf")
SETTINGS = [(f"stock{N}", lambda it, N=N: t_stock(it, N)) for N in (280, 560, 1120)]
for B in args.pages:
    SETTINGS.append((f"fl{B}_plain", lambda it, B=B: t_plain(it, B)))
    ops = [("never", -INF), ("always", INF)]
    if GATE:
        ops += [(tag, GATE["T"][str(B)][tag]) for tag in ("a", "b")]
    for tag, T in ops:
        SETTINGS.append((f"pol{B}_{tag}", lambda it, B=B, T=T: t_policy(it, B, T)))
    if args.kv:
        for tag, T in ops:
            if tag != "never":
                SETTINGS.append((f"pol{B}_{tag}_kv", lambda it, B=B, T=T: t_policy(it, B, T, kv=True)))
# KV variants of a budget are dropped together (logged) when the always-zoom KV variant raises on a warm-up page
# (2026-11-17 smoke: at B = 560 the page prefix exceeds the sliding window, so the cache cannot be cropped);
# a KV error later in the timed loop is written as an error row, never silently.
for it in items[:args.warmup]:
    keep, bad = [], set()
    for name, fn in SETTINGS:
        if name.endswith("_kv") and name.split("_")[0] in bad: continue
        try:
            fn(it); keep.append((name, fn))
        except Exception as e:  # noqa: BLE001
            if not name.endswith("_kv"): raise
            bad.add(name.split("_")[0])
            print(f"DROPPED all {name.split('_')[0]} KV variants ({name}: {type(e).__name__}: {e})", flush=True)
    SETTINGS = [(n, f) for n, f in keep if not (n.endswith("_kv") and n.split("_")[0] in bad)]
print("timing settings: " + ", ".join(n for n, _ in SETTINGS) + f"; order {SETS}", flush=True)
fout = open(os.path.join(args.out, "raw.jsonl"), "w")
fout.write(json.dumps({"meta": meta, "gate": GATE}) + "\n")
t_start, agg = time.time(), {}
for i, it in enumerate(items):
    for name, fn in SETTINGS:
        try:
            runs = [fn(it) for _ in range(args.reps)]
        except Exception as e:  # noqa: BLE001
            if not name.endswith("_kv"): raise
            fout.write(json.dumps({"ds": it["ds"], "qid": it["qid"], "setting": name, "error": f"{type(e).__name__}: {e}"}) + "\n")
            print(f"ERROR {name} on {it['qid']}: {type(e).__name__}", flush=True)
            continue
        ms = {k_: statistics.median(r[0][k_] for r in runs) * 1000 for k_ in runs[0][0]}
        fout.write(json.dumps({"ds": it["ds"], "qid": it["qid"], "setting": name, "size": it["size"], "ms": ms,
                               "first_token": runs[0][1], "first_tokens_reps": [r[1] for r in runs], **(runs[0][2] or {})}) + "\n")
        agg.setdefault((it["ds"], name), []).append(ms)
    fout.flush()
    if (i + 1) % 20 == 0:
        print(f"{i + 1}/{len(items)} pages, {time.time() - t_start:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
fout.close()
for (ds, name), v in agg.items():
    print(f"{ds} {name}: total {sum(x['total'] for x in v) / len(v):.1f} ms (n={len(v)})", flush=True)
print("DONE", flush=True)
os._exit(0)
