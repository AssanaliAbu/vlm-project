"""Paper P5: ablation table of the single-prefill gated zoom on the frozen Gemma 4 E4B (2026-11-17; procedure in
notes/decisions.md, "P5 ablation table", and the P5 implementation entry, both fixed before any result). Nothing
is trained; no verdict. Method code copied from scripts/58_paper_p1.py (commit 4d34745, which ran P1); the
continuations c2 / c3 from scripts/56_prefill_zoom_v2.py, the two-pass zoom and the no-skip paths from scripts/56,
the Stock-1120 attention band from scripts/50_twoscale.py.

Set: the fixed 500 + 500 subset S (InfoVQA val j % 5 == 0, DocVQA val j % 10 == 0, first 500 each).
Per question and page budget B in {280, 560}, ONE shared first look (step 1 = the exact stock prompt, prefill skip,
read-outs of the last prompt token at layers 23 / 29 / 35 / 41 in the same pass), then:
  stock{B}_skip          method stock row (greedy on the step-1 cache)                       [= P1, checked]
  mt_p{B}                method zoom: layer-29 band, 25% of the cell rows of the aligned 1120 grid, c1     [= P1]
  A_l23/l35/l41_p{B}     band from the attention of layer 23 / 35 / 41 (same pass, same procedure)
  A_rand_p{B}            seeded random band of the same height (seed tag of scripts/50 / gate 1: crc32("qid|band0.25"))
  A_centre_p{B}          centre band: start (ch - k) // 2
  A_or1120_p{B}          band from the layer-29 attention of a full aligned-1120 pass (scripts/50's oracle)
  B_f12/f50_p{B}         band height 12.5% / 50% of the cell rows (layer-29 attention)
  C_d280/d560_p{B}       the method's band region encoded at the density of the stock page at budget 280 / 560
                         (the method's band is at 1120 density; see the decisions entry)
  D_c2/c3_p{B}           continuation c2 / c3 (scripts/56) on the method's band
  E_ts_p{B}              two-pass zoom: [page][band][question] as a second LLM pass (prefill skip), method's band
  E_noskip_p{B}          single prefill without the layer skip (step 1 and step 2 through all 42 layers on every
                         position; band from this pass's own layer-29 read-out), c1
and per question: stock1120_skip (method), stock{N}_trim (trimmed vision + plain LLM, HF generate on the injected
features, as the gated-zoom stock rows), stock{N}_hf (untouched processor -> model.generate), N in 280 / 560 / 1120.
Zoom answers are cached per (density, band, continuation, path): a row whose band equals an already computed band
reuses that answer (identical computation), flagged `reused`.
Modes: selftest | eval | timing (first --sample-n of P1's timing sample per set, P2 protocol).
"""
import argparse, copy, hashlib, json, math, os, statistics, sys, time, zlib

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration
from transformers.models.gemma4 import modeling_gemma4 as G

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.fovea import band_cells  # noqa: E402
from merger.mixed import SUFFIX, Injector, anls, image_runs, prompt_for, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill, Readout  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["selftest", "eval", "timing"])
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=None, help="eval: questions per set (500); selftest: pages per set (10)")
ap.add_argument("--pages", type=int, nargs="+", default=[280, 560])
ap.add_argument("--p1", default=os.path.join(ROOT, "outputs/results/paper_p1/eval/preds.jsonl"))
ap.add_argument("--sample", default=os.path.join(ROOT, "outputs/results/paper_p1/timing_sample.json"))
ap.add_argument("--sample-n", type=int, default=150)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--threads", type=int, default=None)
ap.add_argument("--device-tag", default="a")
ap.add_argument("--settings", default=None, help="timing: comma-separated subset of settings (drop order)")
ap.add_argument("--drop", default="", help="eval: comma-separated row prefixes not computed (drop order), e.g. A_l35,A_l41")
ap.add_argument("--scope", choices=["full", "trimmed"], default="full",
                help="trimmed = the coordinator's 19:40 UTC scope: no (D) rows, no accuracy rows for stock hf / trim and E_noskip; "
                     "timing of the (E) and (B) settings only")
args = ap.parse_args()
SETS = ["InfographicVQA", "DocVQA"]
DROP = [x for x in args.drop.split(",") if x]
TRIM_ROWS = ["D_c2", "D_c3", "E_noskip"] + [f"stock{N}_{p}" for N in (280, 560, 1120) for p in ("trim", "hf")]
if args.scope == "trimmed":
    DROP += TRIM_ROWS


def want(name):
    return not any(name == p_ or name.startswith(p_ + "_") for p_ in DROP)
STRIDE = {"InfographicVQA": 5, "DocVQA": 10}
NS = 500
os.makedirs(args.out, exist_ok=True)

if args.threads:
    torch.set_num_threads(args.threads)
MID, dev = "google/gemma-4-E4B-it", "cuda"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cpu").eval()
n_audio = sum(p.numel() for p in model.model.audio_tower.parameters()) if model.model.audio_tower is not None else 0
model.model.audio_tower = None
model.model.embed_audio = None
model.to(dev)
for p in model.parameters():
    p.requires_grad_(False)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert n_train == 0
print(f"trainable parameters: {n_train} (Gemma frozen, nothing trained); audio tower removed ({n_audio} params)", flush=True)
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
inj, fast, ro = Injector(model), FastPrefill(lm), Readout(lm, 29)
FIRST_SHARED = fast.first


class ReadoutOwn(Readout):
    """Readout at the last NON-shared full-attention layer (23): the layer publishes its own keys (cached + new) in
    shared_kv_states[layer_type] during its forward (modeling_gemma4.py L1256-1259, notes/gemma4_internals.md), so the
    post-forward hook of Readout reads exactly the keys the layer attended over. Hook code inherited unchanged."""

    def __init__(self, lm_, layer):
        self.mod = lm_.layers[layer].self_attn
        assert not self.mod.is_kv_shared_layer and not self.mod.is_sliding, f"layer {layer} is not a non-shared full-attention layer"
        self.on, self.att = False, None
        self.mod.register_forward_hook(self._hook, with_kwargs=True)


RO = {23: ReadoutOwn(lm, 23), 29: ro, 35: Readout(lm, 35), 41: Readout(lm, 41)}
assert FIRST_SHARED == 24
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
IMG, BOI, EOI = proc.image_token, proc.boi_token, proc.eoi_token
TINY = Image.new("RGB", (96, 96), "white")
TEXT = ("input_ids", "attention_mask", "mm_token_type_ids")
EOS = model.generation_config.eos_token_id
EOS = set(EOS if isinstance(EOS, (list, tuple)) else [EOS])
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "device_tag": args.device_tag,
        "torch": torch.__version__, "transformers": __import__("transformers").__version__, "mode": args.mode, "args": vars(args),
        "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(), "trainable_params": n_train, "audio_params_removed": n_audio,
        "sliding_window": getattr(lm.config, "sliding_window", None), "first_kv_shared_layer": FIRST_SHARED, "eos": sorted(EOS),
        "layer_types": {L: RO[L].mod.layer_type for L in RO}, "gpu_mem_total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30}
print(json.dumps(meta), flush=True)


def sync():
    torch.cuda.synchronize(); return time.perf_counter()


def proj(x):
    return core.embed_vision(inputs_embeds=x)


@torch.no_grad()
def encode_pool3(pv, pos, Wp, Hp):
    pad = torch.zeros(pos.shape[:2], dtype=torch.bool, device=dev)
    hs = vt.encoder(inputs_embeds=vt.patch_embedder(pv, pos, pad), attention_mask=~pad, pixel_position_ids=pos).last_hidden_state
    return (hs.float().reshape(1, Hp // 3, 3, Wp // 3, 3, -1).mean((2, 4)).reshape(1, -1, hs.shape[-1]) * vt.pooler.root_hidden_size).to(hs.dtype)


def page_pixels(img, B):
    b = proc.image_processor(images=[img], max_soft_tokens=B, pooling_kernel_size=3, return_tensors="pt")
    w, h = token_grid(b["image_position_ids"][0], 3)
    n = 9 * w * h
    return b["pixel_values"][:, :n].to(dev), b["image_position_ids"][:, :n].to(dev), 3 * w, 3 * h


# ------------------------------------------------------------------ crop-first band (copied from scripts/58)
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
meta["torchvision_backend"] = TV


def band_crop(img, Wt, Ht, s, k):
    """scripts/58 band_crop, unchanged (the method's band: cell rows [s, s + k) of the aligned 1120 grid)."""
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


def page_size(img, X):
    """(W, H) of the stock page at budget X (processor arithmetic: max_patches = 9 X, pooling 3; sides multiples of 48)."""
    W0, H0 = img.size
    Ht, Wt = IPMOD.get_aspect_ratio_preserving_size(height=H0, width=W0, patch_size=16, max_patches=X * 9, pooling_kernel_size=3)
    return Wt, Ht


def _crop_px(img, Wt, Ht, a, b):
    """band_crop's pixel path for resized rows [a, b) of the image resized to (Wt, Ht) (same code, rows as arguments)."""
    W0, H0 = img.size
    if (Wt, Ht) == (W0, H0):
        return torch.from_numpy(__import__("numpy").asarray(img.crop((0, a, W0, b)))).permute(2, 0, 1)
    if TV:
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
        return _aa(x, (b2 - a2, Wt), Ht / H0, RESIZE_CAST)[0, :, a - a2:b - a2]
    sy = H0 / Ht
    im = img.resize((Wt, b - a), resample=Image.Resampling.BICUBIC, box=(0, a * sy, W0, b * sy))
    return torch.from_numpy(__import__("numpy").asarray(im).copy()).permute(2, 0, 1)


def xband_rows(img, X, s, k, ch):
    """Map the band's cell rows [s, s + k) of the ch-row 1120 grid to token rows [r0, r0 + n) of the stock budget-X
    grid (h_X token rows of 48 px): r0 = round(s h_X / ch), n = max(1, round(k h_X / ch)), clamped to the grid."""
    Wt, Ht = page_size(img, X)
    hX = Ht // 48
    n = min(hX, max(1, round(k * hX / ch)))
    r0 = min(max(0, round(s * hX / ch)), hX - n)
    return Wt, Ht, r0, n


def band_crop_x(img, X, s, k, ch):
    Wt, Ht, r0, n = xband_rows(img, X, s, k, ch)
    Wp = Wt // 16
    x = _crop_px(img, Wt, Ht, 48 * r0, 48 * (r0 + n))
    t = x.contiguous().to(dev) * IP.rescale_factor
    pv = t.reshape(3, 3 * n, 16, Wp, 16).permute(1, 3, 2, 4, 0).reshape(1, 3 * n * Wp, 768)
    gx, gy = torch.meshgrid(torch.arange(Wp, device=dev), torch.arange(3 * r0, 3 * (r0 + n), device=dev), indexing="xy")
    return pv, torch.stack([gx, gy], -1).reshape(1, -1, 2), Wp, 3 * n, r0, n


# ------------------------------------------------------------------ text paths (scripts/58, 56)
_TRIG = proc(text=[prompt_for(proc, "x", ("image", "text"))], images=[[TINY]], max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
TRIGGER = (_TRIG["pixel_values"].to(dev), _TRIG["image_position_ids"].to(dev))


def text_tiny(q, layout, sizes):
    tb = proc(text=[prompt_for(proc, q, layout)], images=[[TINY] * len(sizes)], max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


def text_fast(q, sizes):
    s = prompt_for(proc, q, ("image",) * len(sizes) + ("text",)).replace(IMG, BOI + IMG + EOI)
    tb = proc.tokenizer([s], padding=True, return_tensors="pt")
    tb = {"input_ids": tb["input_ids"], "attention_mask": tb["attention_mask"],
          "mm_token_type_ids": torch.tensor(proc.create_mm_token_type_ids(tb["input_ids"]))}
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


def expand(ids, sizes):
    t = torch.tensor([ids])
    tb = {"input_ids": t, "attention_mask": torch.ones_like(t), "mm_token_type_ids": torch.tensor(proc.create_mm_token_type_ids([ids]))}
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


for _q, _sz in (("What is the total?", [260, 520]), ("Who signed the letter on page two?", [1081])):
    a, b = text_tiny(_q, ("image",) * len(_sz) + ("text",), _sz), text_fast(_q, _sz)
    assert all(torch.equal(a[k], b[k]) for k in TEXT), "text_fast differs from the processor's text"
print("text_fast == processor text (checked)", flush=True)


# ------------------------------------------------------------------ forwards (scripts/58, 56)
@torch.no_grad()
def run_fast(ti, feats, pix, cache=None, use_cache=False, stop_after=None):
    kw = {k: ti[k] for k in TEXT if k in ti}
    kw["pixel_values"], kw["image_position_ids"] = pix
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        with fast(stop_after):
            return model(**kw, past_key_values=cache, use_cache=use_cache)
    finally:
        inj.feats = None


@torch.no_grad()
def run_plain(ti, feats, use_cache=False):
    """The same forward with every layer on every position (no prefill skip); logits of the last position only."""
    kw = {k: ti[k] for k in TEXT if k in ti}
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        return model(**kw, pixel_values=TRIGGER[0], image_position_ids=TRIGGER[1], use_cache=use_cache, logits_to_keep=1)
    finally:
        inj.feats = None


@torch.no_grad()
def chunk(ti, feats, cache=None, use_cache=False, mode="plain"):
    kw = {"input_ids": ti["input_ids"], "mm_token_type_ids": ti["mm_token_type_ids"]}
    if feats is not None:
        kw["pixel_values"], kw["image_position_ids"] = TRIGGER
        inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        if mode == "fast":
            with fast(None):
                return model(**kw, past_key_values=cache, use_cache=use_cache, logits_to_keep=1)
        return model(**kw, past_key_values=cache, use_cache=use_cache, logits_to_keep=1)
    finally:
        inj.feats = None


@torch.no_grad()
def greedy_from(cache, logits):
    ids, t = [], int(logits[0, -1].argmax())
    while True:
        ids.append(t)
        if t in EOS or len(ids) >= args.max_new:
            break
        o = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
        t = int(o.logits[0, -1].argmax())
    return proc.decode(ids, skip_special_tokens=True).strip(), ids


@torch.no_grad()
def generate_inj(ti, feats):
    """scripts/58 `generate`: HF greedy generate on the plain model with the trimmed (injected) features."""
    kw = {k: ti[k] for k in TEXT if k in ti}
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        o = model.generate(**kw, pixel_values=TRIGGER[0], image_position_ids=TRIGGER[1], max_new_tokens=args.max_new, do_sample=False)
    finally:
        inj.feats = None
    ids = o[0, kw["input_ids"].shape[1]:].tolist()
    return proc.decode(ids, skip_special_tokens=True).strip(), ids


def stock_inputs(img, q, N):
    return proc(text=[prompt_for(proc, q, ("image", "text"))], images=[[img]], max_soft_tokens=N, pooling_kernel_size=3, return_tensors="pt").to(dev)


@torch.no_grad()
def generate_hf(img, q, N):
    """The untouched Hugging Face path: processor -> model.generate (stock vision tower and pooler, no injection)."""
    b = stock_inputs(img, q, N)
    o = model.generate(**b, max_new_tokens=args.max_new, do_sample=False)
    ids = o[0, b["input_ids"].shape[1]:].tolist()
    return proc.decode(ids, skip_special_tokens=True).strip(), ids


def signals(logits):
    p = torch.softmax(logits.float(), -1)
    t2 = p.topk(20)
    ent = float(-(p * torch.log(p.clamp_min(1e-30))).sum())
    v = t2.values
    return {"maxp": float(v[0]), "margin": float(v[0] - v[1]), "entropy": ent, "neg_entropy": -ent,
            "top20_p": [float(z) for z in v.cpu()], "top20_id": [int(z) for z in t2.indices.cpu()]}


def att_rows(ti, pw, ph, att):
    s0, e0 = image_runs(ti["input_ids"][0], img_tok)[0]
    assert e0 - s0 == pw * ph
    return att[0][:, s0:e0].float().mean(0).reshape(ph, pw).sum(1).cpu()


def cell_row_scores(r, ph, ch):
    ep, ec = torch.arange(ph + 1) / ph, torch.arange(ch + 1) / ch
    ov = (torch.minimum(ep[1:, None], ec[None, 1:]) - torch.maximum(ep[:-1, None], ec[None, :-1])).clamp_min(0) * ph
    return (r[:, None] * ov).sum(0)


def one_band(rc, cw, f=0.25, start=None):
    m = band_cells(rc, cw, f, start=start)
    rows = m.any(1).nonzero().flatten()
    return int(rows[0]), int(rows.numel())


class Q:
    def __init__(self, img, q):
        self.img, self.q = img, q
        self.Wt, self.Ht = aligned_size(img)
        self.Wp, self.cw, self.ch = self.Wt // 16, self.Wt // 96, self.Ht // 96
        self.bands, self.xbands, self.pages = {}, {}, {}

    def page(self, B):
        if B not in self.pages:
            ppv, ppos, pWp, pHp = page_pixels(self.img, B)
            self.pages[B] = (proj(encode_pool3(ppv, ppos, pWp, pHp))[0], pWp // 3, pHp // 3)
        return self.pages[B]

    def band(self, s, k):
        if (s, k) not in self.bands:
            bpv, bpos = band_crop(self.img, self.Wt, self.Ht, s, k)
            self.bands[(s, k)] = proj(encode_pool3(bpv, bpos, self.Wp, 6 * k))[0]
        return self.bands[(s, k)]

    def xband(self, X, s, k):
        if (X, s, k) not in self.xbands:
            pv, pos, Wp, Hp, r0, n = band_crop_x(self.img, X, s, k, self.ch)
            self.xbands[(X, s, k)] = (proj(encode_pool3(pv, pos, Wp, Hp))[0], r0, n)
        return self.xbands[(X, s, k)]


# ------------------------------------------------------------------ continuations c1 / c2 / c3 (scripts/56)
C2_TEXT = "Let me look at that part more closely."
ZOOM_NOTE = "The image above is a zoomed-in crop of part of the same page.\n"


def stock_str(q):
    return prompt_for(proc, q, ("image", "text"))


def conv_str(q, variant, answer=None):
    a = "" if variant == "c1" else C2_TEXT if variant == "c2" else answer
    t2 = (ZOOM_NOTE if variant == "c3" else "") + q + SUFFIX
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]},
            {"role": "assistant", "content": [{"type": "text", "text": a}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": t2}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)


CONT_STATS = {"c3_text_eq_ids": 0, "c3_n": 0}


def cont_inputs(q, variant, n_band, answer=None, ans_ids=None):
    s0, full = stock_str(q), conv_str(q, variant, answer)
    assert full.startswith(s0), "stock prompt is not a prefix of the multi-turn rendering"
    rest = full[len(s0):]
    if variant == "c3":
        assert rest.startswith(answer), f"template changed the answer text: {rest[:80]!r}"
        rest = rest[len(answer):]
    rb = rest.replace(IMG, BOI + IMG + EOI)
    ids = list(proc.tokenizer([rb], add_special_tokens=False)["input_ids"][0])
    if variant != "c3":
        f_ids = list(proc.tokenizer([full.replace(IMG, BOI + IMG + EOI)])["input_ids"][0])
        p_ids = list(proc.tokenizer([s0.replace(IMG, BOI + IMG + EOI)])["input_ids"][0])
        assert f_ids == p_ids + ids, "continuation tokens are not the exact token suffix of the rendering"
    else:
        CONT_STATS["c3_n"] += 1
        CONT_STATS["c3_text_eq_ids"] += int(list(proc.tokenizer([answer], add_special_tokens=False)["input_ids"][0]) == list(ans_ids))
    assert ids.count(img_tok) == 1
    return expand(ids, [n_band])


meta["c1_template_example"] = conv_str("What is the total?", "c1")
meta["c3_template_example"] = conv_str("What is the total?", "c3", "$24.74")


@torch.no_grad()
def step1(x, B, layers=(23, 29, 35, 41)):
    """The method's step 1 (scripts/58) with the read-outs of `layers` on in the same pass."""
    page, pw, ph = x.page(B)
    ti = text_fast(x.q, [pw * ph])
    for L in layers: RO[L].on = True
    try:
        out = run_fast(ti, page, TRIGGER, use_cache=True)
    finally:
        for L in layers: RO[L].on = False
    lg = out.logits[0, -1]
    rc = {L: cell_row_scores(att_rows(ti, pw, ph, RO[L].att), ph, x.ch) for L in layers}
    return out.past_key_values, lg, rc, ti


@torch.no_grad()
def step1_plain(x, B):
    page, pw, ph = x.page(B)
    ti = text_fast(x.q, [pw * ph])
    ro.on = True
    try:
        out = run_plain(ti, page, use_cache=True)
    finally:
        ro.on = False
    return out.past_key_values, out.logits[0, -1], cell_row_scores(att_rows(ti, pw, ph, ro.att), ph, x.ch), ti


def aligned_pix(img):
    """scripts/50 aligned(): the aligned 1120 grid (processor at max_soft_tokens=280, pooling 6)."""
    hi = proc.image_processor(images=[img], max_soft_tokens=280, pooling_kernel_size=6, return_tensors="pt")
    Wp, Hp = token_grid(hi["image_position_ids"][0], 1)
    assert Wp % 6 == 0 and Hp % 6 == 0
    return hi["pixel_values"][:, :Wp * Hp].to(dev), hi["image_position_ids"][:, :Wp * Hp].to(dev), Wp, Hp


@torch.no_grad()
def oracle_band(x):
    """scripts/50 oracle_scores + band_rows(_o): layer-29 last-token attention of the stock prompt on the aligned-1120
    page (4 cw ch tokens), mean over heads, summed per cell (2 x 2 tokens), the 25% window with the largest row sum."""
    pv, pos, Wp, Hp = aligned_pix(x.img)
    cw, ch = Wp // 6, Hp // 6
    assert (cw, ch) == (x.cw, x.ch), "aligned grid differs from the aligned-size arithmetic"
    ti = text_fast(x.q, [4 * cw * ch])
    ro.on = True
    try:
        run_fast(ti, proj(encode_pool3(pv, pos, Wp, Hp))[0], TRIGGER, stop_after=29)
    finally:
        ro.on = False
    s, e = image_runs(ti["input_ids"][0], img_tok)[0]
    a = ro.att[0][:, s:e].float().mean(0).reshape(ch, 2, cw, 2).sum((1, 3))
    sc = (a / a.sum().clamp_min(1e-12)).cpu()
    return one_band(sc.sum(1), cw), sc


def rand_band(qid, ch, cw, f=0.25):
    k = min(ch, max(1, round(f * ch)))
    g = torch.Generator().manual_seed(zlib.crc32(f"{qid}|band{f}".encode()))      # gate 1 / scripts/50 random-band seed tag
    return one_band(torch.zeros(ch), cw, f, start=int(torch.randint(0, ch - k + 1, (1,), generator=g)))


def centre_band(ch, cw, f=0.25):
    k = min(ch, max(1, round(f * ch)))
    return one_band(torch.zeros(ch), cw, f, start=(ch - k) // 2)


def s_stream(limit=NS):
    """(ds, j, example) over S: the first `limit` (500) questions with j % STRIDE == 0 per set."""
    for ds in SETS:
        k = 0
        for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
            if k >= limit: break
            if j % STRIDE[ds]: continue
            k += 1
            yield ds, j, ex


def write_meta(fout):
    fout.write(json.dumps({"meta": meta}) + "\n"); fout.flush()


# ======================================================================================= per-question rows (eval)
@torch.no_grad()
def question_rows(x, qid, golds):
    rows, bands = {}, {}

    def row(name, pred, ids, t0, **kw):
        rows[name] = {"pred": pred, "anls": anls(pred, golds), "first_tok": ids[0] if ids else None, "n_new": len(ids), "sec": sync() - t0, **kw}

    t0 = sync()
    (so, ko), sc = oracle_band(x)
    bands["or1120"] = [so, ko]
    bands["or1120_rowscores"] = [round(float(v), 6) for v in sc.sum(1)]
    sec_or = sync() - t0
    for B in args.pages:
        ZC = {}            # answer cache of THIS page budget only (fix 2026-11-17: commit 7b19240 shared it across B)
        t0 = sync()
        cache, lg, rc, ti = step1(x, B)
        page, pw, ph = x.page(B)
        pristine = copy.deepcopy(cache)
        pred, ids = greedy_from(cache, lg.view(1, 1, -1))
        b29 = one_band(rc[29], x.cw)
        row(f"stock{B}_skip", pred, ids, t0, **signals(lg), band_start=b29[0], band_rows=b29[1], page_tokens=int(pw * ph))
        bands[f"p{B}"] = {f"l{L}": list(one_band(rc[L], x.cw)) for L in rc}
        bands[f"p{B}"]["rowscores_l29"] = [round(float(v), 6) for v in rc[29]]

        def zoom(name, s, k, X=1120, variant="c1", extra_sec=0.0, **kw):
            if not want(name): return
            key = (X, s, k, variant)
            t1 = sync() - extra_sec
            if key in ZC:
                src = ZC[key]
                rows[name] = dict(rows[src], reused=src, sec=0.0, band_start=s, band_rows=k, **kw)
                return
            if X == 1120:
                S = x.band(s, k)
                info = {}
            else:
                S, r0, n = x.xband(X, s, k)
                info = {"x_row0": r0, "x_rows": n}
            c = copy.deepcopy(pristine)
            lz = chunk(cont_inputs(x.q, variant, S.shape[0]), S, cache=c, use_cache=True, mode="fast").logits
            pz, idz = greedy_from(c, lz)
            row(name, pz, idz, t1, variant=variant, density=X, band_start=s, band_rows=k, tokens=int(pw * ph + S.shape[0]), **info, **kw)
            ZC[key] = name

        zoom(f"mt_p{B}", *b29)                                                  # the method (= P1's mt_pB)
        for L in (23, 35, 41):
            zoom(f"A_l{L}_p{B}", *one_band(rc[L], x.cw))
        zoom(f"A_rand_p{B}", *rand_band(qid, x.ch, x.cw))
        zoom(f"A_centre_p{B}", *centre_band(x.ch, x.cw))
        zoom(f"A_or1120_p{B}", so, ko, extra_sec=sec_or / len(args.pages))
        for nm, f in (("B_f12", 0.125), ("B_f50", 0.5)):
            zoom(f"{nm}_p{B}", *one_band(rc[29], x.cw, f), frac=f)
        for X in (280, 560):
            zoom(f"C_d{X}_p{B}", *b29, X=X)
        zoom(f"D_c2_p{B}", *b29, variant="c2")
        if want(f"D_c3_p{B}"):
            # c3 on the stock row's own cache (56's decode_answer tail: feed the last answer token unless it is EOS)
            t1 = sync()
            try:
                if ids[-1] in EOS:
                    a_ids = ids[:-1]
                else:
                    model(input_ids=torch.tensor([[ids[-1]]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
                    a_ids = ids
                ans = proc.decode(a_ids, skip_special_tokens=True).strip()
                S = x.band(*b29)
                lz = chunk(cont_inputs(x.q, "c3", S.shape[0], ans, a_ids), S, cache=cache, use_cache=True, mode="fast").logits
                pz, idz = greedy_from(cache, lz)
                row(f"D_c3_p{B}", pz, idz, t1, variant="c3", band_start=b29[0], band_rows=b29[1], first_look_answer=ans)
            except AssertionError as e:
                rows[f"D_c3_p{B}"] = {"pred": "", "anls": 0.0, "error": str(e), "sec": sync() - t1}
        if want(f"E_ts_p{B}"):
            # E: two-pass zoom (second LLM pass over [page][band][question], prefill skip)
            t1 = sync()
            S = x.band(*b29)
            o2 = run_fast(text_fast(x.q, [pw * ph, S.shape[0]]), torch.cat([page, S], 0), TRIGGER, use_cache=True)
            pz, idz = greedy_from(o2.past_key_values, o2.logits)
            row(f"E_ts_p{B}", pz, idz, t1, band_start=b29[0], band_rows=b29[1], tokens=int(pw * ph + S.shape[0]))
        if want(f"E_noskip_p{B}"):
            # E: single prefill without the layer skip (step 1 and step 2 through all layers on every position)
            t1 = sync()
            cp, lgp, rcp, _ = step1_plain(x, B)
            bp = one_band(rcp, x.cw)
            S = x.band(*bp)
            lz = chunk(cont_inputs(x.q, "c1", S.shape[0]), S, cache=cp, use_cache=True, mode="plain").logits
            pz, idz = greedy_from(cp, lz)
            row(f"E_noskip_p{B}", pz, idz, t1, band_start=bp[0], band_rows=bp[1], band_eq_method=list(bp) == list(b29),
                step1_first_tok=int(lgp.argmax()), step1_first_tok_eq_skip=int(lgp.argmax()) == int(lg.argmax()),
                step1_max_abs_dlogit=float((lgp.float() - lg.float()).abs().max()))
    t0 = sync()
    c1120, lg1120, rc1120, _ = step1(x, 1120, layers=(29,))
    p1120, i1120 = greedy_from(c1120, lg1120.view(1, 1, -1))
    row("stock1120_skip", p1120, i1120, t0, **signals(lg1120), page_tokens=int(x.page(1120)[1] * x.page(1120)[2]))
    for N in (280, 560, 1120):
        if want(f"stock{N}_trim"):
            t0 = sync()
            page, pw, ph = x.page(N)
            p, i = generate_inj(text_fast(x.q, [pw * ph]), page)
            row(f"stock{N}_trim", p, i, t0)
        if want(f"stock{N}_hf"):
            t0 = sync()
            p, i = generate_hf(x.img, x.q, N)
            row(f"stock{N}_hf", p, i, t0)
    return rows, bands


# ======================================================================================= selftest
class Recon:
    """Selftest of the read-outs: rebuild the layer's attention output at the last position from the read-out
    weights and the layer's values (softmax(q k) v -> o_proj) and compare with the module's actual output."""

    def __init__(self, r):
        self.r, self.on, self.cos, self.rel = r, False, None, None
        r.mod.register_forward_hook(self._h, with_kwargs=True)

    def _h(self, mod, a, kw, out):
        if not self.on: return
        v = G.repeat_kv(kw["shared_kv_states"][mod.layer_type][1].to(self.r.att.device), mod.num_key_value_groups)
        o = torch.einsum("bhk,bhkd->bhd", self.r.att, v.float())
        y = mod.o_proj(o.reshape(o.shape[0], 1, -1).to(v.dtype)).float().flatten()
        ref = out[0][:, -1:].float().flatten()
        self.cos = float(torch.nn.functional.cosine_similarity(y, ref, dim=0))
        self.rel = float((y - ref).norm() / ref.norm().clamp_min(1e-12))


if args.mode == "selftest":
    n_per = args.n or 10
    P1 = {(r["ds"], r["j"]): r for r in map(json.loads, open(args.p1)) if "j" in r}
    REC = {L: Recon(RO[L]) for L in RO}
    items = []
    for ds in SETS:                          # the first distinct images among S (as scripts/58's selftest)
        seen, k = set(), 0
        for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
            if k >= n_per: break
            if j % STRIDE[ds]: continue
            img = ex["image"].convert("RGB")
            key = hashlib.md5(img.resize((32, 32)).tobytes()).hexdigest()
            if key in seen: continue
            seen.add(key)
            items.append({"ds": ds, "j": j, "qid": str(ex["questionId"]), "img": img, "q": ex["question"], "answers": list(ex["answers"])})
            k += 1
    rows, fout = [], open(os.path.join(args.out, "selftest.jsonl"), "w")
    write_meta(fout)
    for it in items:
        x = Q(it["img"], it["q"])
        for B in args.pages:
            for r_ in REC.values(): r_.on = True
            try:
                cache, lg, rc, ti = step1(x, B)
            finally:
                for r_ in REC.values(): r_.on = False
            b29 = one_band(rc[29], x.cw)
            r = {"ds": it["ds"], "j": it["j"], "qid": it["qid"], "B": B, "recon_cos": {L: REC[L].cos for L in RO}, "recon_rel": {L: REC[L].rel for L in RO},
                 "bands": {L: list(one_band(rc[L], x.cw)) for L in RO}}
            # method rows vs P1's stored rows
            pristine = copy.deepcopy(cache)
            pred, ids = greedy_from(cache, lg.view(1, 1, -1))
            lz = chunk(cont_inputs(x.q, "c1", x.band(*b29).shape[0]), x.band(*b29), cache=pristine, use_cache=True, mode="fast").logits
            pz, _ = greedy_from(pristine, lz)
            p1 = P1[(it["ds"], it["j"])]["rows"]
            r.update({"stock_eq_p1": pred == p1[f"stock{B}_skip"]["pred"], "mt_eq_p1": pz == p1[f"mt_p{B}"]["pred"],
                      "band_eq_p1": list(b29) == [p1[f"stock{B}_skip"]["band_start"], p1[f"stock{B}_skip"]["band_rows"]],
                      "entropy_eq_p1": signals(lg)["entropy"] == p1[f"stock{B}_skip"]["entropy"]})
            # no-skip band and first token vs the skip pass
            _, lgp, rcp, _ = step1_plain(x, B)
            r.update({"noskip_band_eq": list(one_band(rcp, x.cw)) == list(b29), "noskip_first_tok_eq": int(lgp.argmax()) == int(lg.argmax()),
                      "noskip_max_abs_dlogit": float((lgp.float() - lg.float()).abs().max())})
            # density-X band: geometry and pixels vs the processor's page at budget X
            for X in (280, 560):
                Wt, Ht, r0, n = xband_rows(x.img, X, *b29, x.ch)
                ppv, ppos, pWp, pHp = page_pixels(x.img, X)
                assert (pWp, pHp) == (Wt // 16, Ht // 16), f"page-size arithmetic differs from the processor at {X}"
                pv, pos, Wp, Hp, _, _ = band_crop_x(x.img, X, *b29, x.ch)
                ref_pv, ref_pos = ppv[:, 3 * r0 * Wp:3 * (r0 + n) * Wp], ppos[:, 3 * r0 * Wp:3 * (r0 + n) * Wp]
                assert torch.equal(pos.to(ref_pos.dtype), ref_pos), f"band positions differ from the page's at {X}"
                d = (pv.float() - ref_pv.float()).abs()
                r[f"xband{X}"] = {"r0": r0, "n": n, "max_abs_px": float(d.max()) * 255, "frac_equal": float((d == 0).float().mean())}
            # method band (1120) pixels vs the aligned grid's rows (crop-first vs full resize)
            apv, _, aWp, _ = aligned_pix(x.img)
            bpv, _ = band_crop(x.img, x.Wt, x.Ht, *b29)
            d = (bpv.float() - apv[:, 6 * b29[0] * aWp:6 * (b29[0] + b29[1]) * aWp].float()).abs()
            r["band1120_px"] = {"max_abs_px": float(d.max()) * 255, "frac_equal": float((d == 0).float().mean())}
            if B == args.pages[-1]:
                c1120, lg1120, _, _ = step1(x, 1120, layers=(29,))
                p1120, _ = greedy_from(c1120, lg1120.view(1, 1, -1))
                r["stock1120_eq_p1"] = p1120 == p1["stock1120_skip"]["pred"]
            rows.append(r); fout.write(json.dumps(r) + "\n"); fout.flush()
            print(json.dumps(r), flush=True)
    fout.close()
    summ = {"pages": len(items), "checks": len(rows),
            "recon_cos_min": {L: min(r["recon_cos"][L] for r in rows) for L in RO}, "recon_rel_max": {L: max(r["recon_rel"][L] for r in rows) for L in RO},
            **{k: sum(r[k] for r in rows) for k in ("stock_eq_p1", "mt_eq_p1", "band_eq_p1", "entropy_eq_p1", "noskip_band_eq", "noskip_first_tok_eq")},
            "stock1120_eq_p1": sum(r.get("stock1120_eq_p1", False) for r in rows), "stock1120_checks": sum("stock1120_eq_p1" in r for r in rows),
            "noskip_max_abs_dlogit_max": max(r["noskip_max_abs_dlogit"] for r in rows),
            "xband_frac_equal_min": {X: min(r[f"xband{X}"]["frac_equal"] for r in rows) for X in (280, 560)},
            "xband_max_abs_px_max": {X: max(r[f"xband{X}"]["max_abs_px"] for r in rows) for X in (280, 560)},
            "band1120_frac_equal_min": min(r["band1120_px"]["frac_equal"] for r in rows), "band1120_max_abs_px_max": max(r["band1120_px"]["max_abs_px"] for r in rows),
            "example_c1": meta["c1_template_example"], "example_c3": meta["c3_template_example"]}
    # criteria fixed in notes/decisions.md before any result: read-out rebuild cosine >= 0.999 at every layer and check;
    # method rows (stock, zoom, band, entropy, Stock-1120) equal to P1's stored rows on every check
    summ["passed"] = bool(all(v >= 0.999 for v in summ["recon_cos_min"].values())
                          and all(summ[k] == len(rows) for k in ("stock_eq_p1", "mt_eq_p1", "band_eq_p1", "entropy_eq_p1"))
                          and summ["stock1120_eq_p1"] == summ["stock1120_checks"] and len(items) >= 2 * n_per)
    json.dump(summ, open(os.path.join(args.out, "selftest_summary.json"), "w"), indent=1)
    print("SELFTEST " + json.dumps(summ), flush=True)
    assert summ["passed"], "selftest failed"
    print("SELFTEST PASSED", flush=True)
    os._exit(0)


# ======================================================================================= eval
if args.mode == "eval":
    path = os.path.join(args.out, "preds.jsonl")
    done = {(r["ds"], r["j"]) for r in map(json.loads, open(path)) if "j" in r} if os.path.exists(path) else set()
    fout = open(path, "a")
    write_meta(fout)
    t0, n_q, agg, sec = time.time(), 0, {}, {}
    for ds, j, ex in s_stream(args.n or NS):
        if (ds, j) in done: continue
        golds = list(ex["answers"])
        qid = str(ex["questionId"])
        x = Q(ex["image"].convert("RGB"), ex["question"])
        rows, bands = question_rows(x, qid, golds)
        rec = {"ds": ds, "j": j, "qid": qid, "question": ex["question"], "answers": golds, "size": list(x.img.size),
               "grid_cells": [x.cw, x.ch], "bands": bands, "rows": rows}
        fout.write(json.dumps(rec) + "\n"); fout.flush(); n_q += 1
        for nm, v in rows.items():
            agg.setdefault((ds, nm), []).append(v["anls"]); sec.setdefault(nm, []).append(v.get("sec", 0.0))
        if n_q % 25 == 0 or n_q <= 3:
            line = "; ".join(f"{l} {sum(v) / len(v):.3f}" for (d, l), v in agg.items() if d == ds)
            print(f"[{n_q}] {ds} j={j} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.2f} s/question, peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB) | {line}", flush=True)
    fout.close()
    print("SEC_PER_ROW " + json.dumps({k: sum(v) / len(v) for k, v in sec.items()}), flush=True)
    print("FINAL " + "; ".join(f"{d}/{l} {sum(v) / len(v):.3f} (n={len(v)})" for (d, l), v in agg.items()), flush=True)
    print("CONT_STATS " + json.dumps(CONT_STATS), flush=True)
    print("DONE", flush=True)
    os._exit(0)


# ======================================================================================= timing (P2 protocol)
@torch.no_grad()
def t_stock(it, N):
    """scripts/58 t_stock: trimmed vision + prefill skip."""
    t0 = sync()
    b = stock_inputs(it["img"], it["q"], N)
    t1 = sync()
    w, h = token_grid(b["image_position_ids"][0], 3)
    n = 9 * w * h
    T = encode_pool3(b["pixel_values"][:, :n], b["image_position_ids"][:, :n], 3 * w, 3 * h)
    t2 = sync()
    lg = run_fast(b, proj(T), (b["pixel_values"], b["image_position_ids"])).logits[0, -1]
    tok = int(lg.argmax())
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0}, tok, {"tokens": w * h, "prompt_tokens": int(b["input_ids"].shape[1])}


@torch.no_grad()
def t_stock_trim(it, N):
    """scripts/56 t_stock(plain=True): trimmed vision, plain LLM forward (no skip)."""
    t0 = sync()
    b = stock_inputs(it["img"], it["q"], N)
    t1 = sync()
    w, h = token_grid(b["image_position_ids"][0], 3)
    n = 9 * w * h
    T = encode_pool3(b["pixel_values"][:, :n], b["image_position_ids"][:, :n], 3 * w, 3 * h)
    t2 = sync()
    tok = int(run_plain(b, proj(T)).logits[0, -1].argmax())
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0}, tok, {"tokens": w * h, "prompt_tokens": int(b["input_ids"].shape[1])}


@torch.no_grad()
def t_stock_hf(it, N):
    """Untouched HF path: processor -> model.generate(max_new_tokens=1); vision = the image-feature call (synced)."""
    vt_ms = []
    orig = core.get_image_features

    def timed(*a, **k):
        s = sync(); r = orig(*a, **k); vt_ms.append(sync() - s); return r
    t0 = sync()
    b = stock_inputs(it["img"], it["q"], N)
    t1 = sync()
    core.get_image_features = timed
    try:
        o = model.generate(**b, max_new_tokens=1, do_sample=False)
    finally:
        core.get_image_features = orig
    t2 = sync()
    v = sum(vt_ms)
    return ({"pre": t1 - t0, "vision": v, "llm": t2 - t1 - v, "total": t2 - t0}, int(o[0, -1]),
            {"prompt_tokens": int(b["input_ids"].shape[1])})


@torch.no_grad()
def t_mt(it, B, f=0.25, X=1120, mode="fast"):
    """Always-zoom c1 as deployed (scripts/58 t_mt with T = +inf for the defaults); f = band height fraction,
    X = band density (1120 = the method's aligned grid), mode plain = no layer skip in step 1 and step 2."""
    img, q = it["img"], it["q"]
    t0 = sync()
    ppv, ppos, pWp, pHp = page_pixels(img, B)
    pw, ph = pWp // 3, pHp // 3
    ti1 = text_fast(q, [pw * ph])
    t1 = sync()
    page = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
    t2 = sync()
    ro.on = True
    try:
        out = run_fast(ti1, page, TRIGGER, use_cache=True) if mode == "fast" else run_plain(ti1, page, use_cache=True)
    finally:
        ro.on = False
    lg = out.logits[0, -1]
    c = signals(lg)["neg_entropy"]
    t3 = sync()
    st = {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2}
    cache = out.past_key_values
    Wt, Ht = aligned_size(img)
    Wp, cw, ch = Wt // 16, Wt // 96, Ht // 96
    s, k = one_band(cell_row_scores(att_rows(ti1, pw, ph, ro.att), ph, ch), cw, f)
    if X == 1120:
        bpv, bpos = band_crop(img, Wt, Ht, s, k)
        bW, bH, nb = Wp, 6 * k, 2 * k * (Wp // 3)
    else:
        bpv, bpos, bW, bH, _, n = band_crop_x(img, X, s, k, ch)
        nb = n * (bW // 3)
    sfx = cont_inputs(q, "c1", nb)
    t4 = sync()
    S = proj(encode_pool3(bpv, bpos, bW, bH))[0]
    t5 = sync()
    tok = int(chunk(sfx, S, cache=cache, use_cache=True, mode=mode).logits[0, -1].argmax())
    t6 = sync()
    return ({**st, "band_pre": t4 - t3, "band_vision": t5 - t4, "llm2": t6 - t5, "total": t6 - t0}, tok,
            {"zoom": 1, "conf": c, "tokens": pw * ph + S.shape[0], "band_start": s, "band_rows": k,
             "prompt_tokens": int(ti1["input_ids"].shape[1] + sfx["input_ids"].shape[1])})


@torch.no_grad()
def t_twopass(it, B):
    """scripts/56 t_twopass (s29=False): first look, band, then [page][band][question] as a second LLM pass (skip)."""
    img, q = it["img"], it["q"]
    t0 = sync()
    ppv, ppos, pWp, pHp = page_pixels(img, B)
    pw, ph = pWp // 3, pHp // 3
    ti1 = text_fast(q, [pw * ph])
    t1 = sync()
    page = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
    t2 = sync()
    ro.on = True
    try:
        out = run_fast(ti1, page, TRIGGER)
    finally:
        ro.on = False
    signals(out.logits[0, -1])
    t3 = sync()
    Wt, Ht = aligned_size(img)
    Wp, cw, ch = Wt // 16, Wt // 96, Ht // 96
    s, k = one_band(cell_row_scores(att_rows(ti1, pw, ph, ro.att), ph, ch), cw)
    bpv, bpos = band_crop(img, Wt, Ht, s, k)
    ti2 = text_fast(q, [pw * ph, 2 * k * (Wp // 3)])
    t4 = sync()
    S = proj(encode_pool3(bpv, bpos, Wp, 6 * k))[0]
    t5 = sync()
    tok = int(run_fast(ti2, torch.cat([page, S], 0), TRIGGER).logits[0, -1].argmax())
    t6 = sync()
    return ({"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "band_pre": t4 - t3, "band_vision": t5 - t4, "llm2": t6 - t5, "total": t6 - t0},
            tok, {"tokens": pw * ph + S.shape[0], "band_start": s, "band_rows": k, "prompt_tokens": int(ti2["input_ids"].shape[1])})


SAMPLE = json.load(open(args.sample))
meta["sample_sha256"] = hashlib.sha256(open(args.sample, "rb").read()).hexdigest()
SAMP = {ds: set(SAMPLE["j"][ds][:args.sample_n]) for ds in SETS}
SETTINGS = [(f"stock{N}_skip", lambda it, N=N: t_stock(it, N)) for N in (280, 560, 1120)]
SETTINGS += [(f"stock{N}_trim", lambda it, N=N: t_stock_trim(it, N)) for N in (280, 560, 1120)]
SETTINGS += [(f"stock{N}_hf", lambda it, N=N: t_stock_hf(it, N)) for N in (280, 560, 1120)]
for B in args.pages:
    SETTINGS += [(f"mt_p{B}", lambda it, B=B: t_mt(it, B)), (f"E_noskip_p{B}", lambda it, B=B: t_mt(it, B, mode="plain")),
                 (f"E_ts_p{B}", lambda it, B=B: t_twopass(it, B)),
                 (f"B_f12_p{B}", lambda it, B=B: t_mt(it, B, f=0.125)), (f"B_f50_p{B}", lambda it, B=B: t_mt(it, B, f=0.5)),
                 (f"C_d280_p{B}", lambda it, B=B: t_mt(it, B, X=280)), (f"C_d560_p{B}", lambda it, B=B: t_mt(it, B, X=560))]
if args.scope == "trimmed":       # coordinator 19:40 UTC: timing of the (E) and (B) settings only; (C) not timed
    SETTINGS = [s_ for s_ in SETTINGS if not s_[0].startswith("C_")]
if args.settings:
    keep = set(args.settings.split(","))
    SETTINGS = [s for s in SETTINGS if s[0] in keep]
meta["settings"] = [n for n, _ in SETTINGS]
print(f"timing: sample {args.sample} (sha {meta['sample_sha256'][:12]}), {args.sample_n} per set; settings " + ", ".join(n for n, _ in SETTINGS), flush=True)
path = os.path.join(args.out, "raw.jsonl")
done = {(r["ds"], r["j"]) for r in map(json.loads, open(path)) if "setting" in r} if os.path.exists(path) else set()
fout = open(path, "a")
write_meta(fout)
warm, t_start, n_done = [], time.time(), 0


def time_item(it):
    global n_done
    for name, fn in SETTINGS:
        runs = [fn(it) for _ in range(args.reps)]
        ms = {k_: statistics.median(r[0][k_] for r in runs) * 1000 for k_ in runs[0][0]}
        fout.write(json.dumps({"ds": it["ds"], "j": it["j"], "qid": it["qid"], "setting": name, "size": it["size"], "ms": ms,
                               "first_token": runs[0][1], "first_tokens_reps": [r[1] for r in runs], **(runs[0][2] or {})}) + "\n")
    fout.flush()
    n_done += 1
    if n_done % 10 == 0:
        print(f"{n_done} questions timed, {time.time() - t_start:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


for ds in SETS:
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
        if j not in SAMP[ds] or (ds, j) in done: continue
        img = ex["image"].convert("RGB")
        it = {"ds": ds, "j": j, "qid": str(ex["questionId"]), "img": img, "q": ex["question"], "size": list(img.size)}
        if len(warm) < args.warmup:
            warm.append(it)
            if len(warm) == args.warmup:
                for w in warm:
                    for _, fn in SETTINGS:
                        fn(w)
                print(f"warm-up done on {len(warm)} questions", flush=True)
                for w in warm:
                    time_item(w)
            continue
        time_item(it)
if 0 < len(warm) < args.warmup:
    for w in warm:
        for _, fn in SETTINGS:
            fn(w)
    for w in warm:
        time_item(w)
fout.close()
print("DONE", flush=True)
os._exit(0)
