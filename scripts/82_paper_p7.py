"""Paper P7 "look and think": zoom with thinking mode ON (2026-11-18; rule in notes/decisions.md, entry "2026-11-18:
budget rule changed by the user; P7 'look and think' rule written before any row"). Nothing is trained.
THINKING MODE IS ON for the three new rows, by the user's decision for this run only (hard rule 5 is waived here
and only here); the gate rows with thinking off exist only to check the code path against P1.

Rows (InfographicVQA validation, all 2,801 questions, stream index j as in P1 / P0):
  zt_p1120  thinking system turn + [page 1120][question] + empty model turn + [band][question] + generation prompt;
            band = P1's method (layer-29 last-token attention of the NON-thinking 1120 first look, 25% of the rows of
            the aligned 1120 grid, crop-first), computed here and stored.
  zt_p560   the same with page 560; band = P1's stored band of `stock560_skip` (band_start / band_rows).
  t560      stock page 560 + thinking, no zoom: P0's code path verbatim (processor + stock vision tower, chunked).
The zt token sequence is P1's c1 sequence (stock prompt tokens + continuation tokens) with the leading thinking system
turn: asserted per question. zt rows run as a plain batched `generate` on the full sequence (left padding, injected
image features = P1's encode_pool3 page and band features), no KV-cache tricks, no prefill skip. Greedy, 2,048 new
tokens, answer = `tokenizer.parse_response(...)["content"]`, an unclosed thought channel = wrong (P0).
Batches: questions sorted by P0's stored thinking length (mean n_gen of t280 / t1120, descending) so that a batch's
rows end at similar steps; results keyed by (j, row), append-only, resume-safe.

Modes:  selftest  gate rows on the first 50 questions (thinking off: c1 at page 560 vs P1 `mt_p560`, page-only 560 vs
                  P1 `stock560_skip`, recomputed 560 band vs P1's stored band) and on the first 20 (thinking on: stock
                  1120 via P0's path and via the inject path vs P0's stored `t1120` answers); feature-path diff.
        smoke     the first --n questions (stream order, one batch per row), the three rows; throughput + raw outputs.
        eval      the full set, --rows, sorted batches.
Usage:  python scripts/82_paper_p7.py --mode eval --out DIR [--rows zt_p1120 zt_p560 t560] [--bs 64]
"""
import argparse, copy, gc, hashlib, io, json, math, os, random, statistics, sys, time

import torch
from datasets import Image as DImage, load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from merger.fovea import band_cells  # noqa: E402
from merger.mixed import SUFFIX, Injector, anls, image_runs, prompt_for, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill, Readout  # noqa: E402

ROWS_ALL = ["zt_p1120", "zt_p560", "t560"]
ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["selftest", "smoke", "eval"])
ap.add_argument("--out", required=True)
ap.add_argument("--rows", nargs="+", default=ROWS_ALL, choices=ROWS_ALL)
ap.add_argument("--n", type=int, default=64, help="smoke: first N questions")
ap.add_argument("--n-gate-n", type=int, default=50, help="selftest: questions for the thinking-off gate")
ap.add_argument("--n-gate-t", type=int, default=20, help="selftest: questions for the thinking-on stock check")
ap.add_argument("--bs", type=int, default=64, help="questions per generate call")
ap.add_argument("--bs-1120", type=int, default=32, help="questions per generate call for the page-1120 zoom row (prompt ~1,450 tokens: "
                "batch 64 does not fit 32 GB in the prefill)")
ap.add_argument("--max-new", type=int, default=32, help="thinking-off rows (P1)")
ap.add_argument("--max-new-t", type=int, default=2048, help="thinking rows (P0)")
ap.add_argument("--vchunk", type=int, default=8, help="images per vision-tower call on P0's path")
ap.add_argument("--limit", type=int, default=None, help="eval: only the first N questions of the sorted order (debug)")
ap.add_argument("--threads", type=int, default=None)
ap.add_argument("--p1", default=os.path.join(ROOT, "outputs/results/paper_p1/eval/preds.jsonl"))
ap.add_argument("--p0", default=os.path.join(ROOT, "outputs/results/paper_p0_thinking/eval/preds.jsonl"))
args = ap.parse_args()
DS, NVAL = "InfographicVQA", 2801
os.makedirs(args.out, exist_ok=True)

if args.threads:
    torch.set_num_threads(args.threads)
MID, dev = "google/gemma-4-E4B-it", "cuda"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cpu").eval()
# the audio tower never runs for image inputs (as scripts/52-60)
n_audio = sum(p.numel() for p in model.model.audio_tower.parameters()) if model.model.audio_tower is not None else 0
model.model.audio_tower = None
model.model.embed_audio = None
model.to(dev)
for p in model.parameters():
    p.requires_grad_(False)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert n_train == 0
print(f"trainable parameters: {n_train} (Gemma frozen, nothing trained); audio tower removed ({n_audio} params)", flush=True)
print("THINKING MODE ON for rows zt_p1120 / zt_p560 / t560 by the user's decision for P7 only (hard rule 5 waived for this run)", flush=True)
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
inj, fast, ro = Injector(model), FastPrefill(lm), Readout(lm, 29)
FIRST_SHARED = fast.first
tok = proc.tokenizer
img_tok = tok.convert_tokens_to_ids(proc.image_token)
IMG, BOI, EOI = proc.image_token, proc.boi_token, proc.eoi_token
TINY = Image.new("RGB", (96, 96), "white")
TEXT = ("input_ids", "attention_mask", "mm_token_type_ids")
EOS = model.generation_config.eos_token_id
EOS = set(EOS if isinstance(EOS, (list, tuple)) else [EOS])
SOC, EOC = tok.convert_tokens_to_ids("<|channel>"), tok.convert_tokens_to_ids("<channel|>")
THINK = tok.convert_tokens_to_ids("<|think|>")
assert tok.padding_side == "left", tok.padding_side

# P0's chunked vision tower (scripts/60 L77-90), wrapped AROUND the injector: with inj.feats None the stock tower runs
_orig_gif = core.get_image_features


def gif_chunked(pixel_values, image_position_ids=None, **kw):
    n, c = pixel_values.shape[0], args.vchunk
    if n <= c:
        return _orig_gif(pixel_values, image_position_ids, **kw)
    outs = [_orig_gif(pixel_values[i:i + c], image_position_ids[i:i + c], **kw) for i in range(0, n, c)]
    o = outs[0]
    o.pooler_output = tuple(t for x in outs for t in x.pooler_output)
    return o


core.get_image_features = gif_chunked
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "transformers": __import__("transformers").__version__, "mode": args.mode, "args": vars(args),
        "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(), "trainable_params": n_train, "audio_params_removed": n_audio,
        "first_kv_shared_layer": FIRST_SHARED, "eos": sorted(EOS), "soc": SOC, "eoc": EOC, "think_tok": THINK,
        "thinking": "ON for zt_p1120 / zt_p560 / t560 (user decision, P7 only)",
        "gpu_mem_total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "weights_gb": torch.cuda.memory_allocated() / 2**30, "variant": "c1 + thinking system turn"}


# ---------------------------------------------------------------------------------------------------------------
# scripts/58_paper_p1.py lines 100-410 VERBATIM (encoder, crop-first band, text paths, forwards, Q, c1, step1)
# ---------------------------------------------------------------------------------------------------------------
def sync():
    torch.cuda.synchronize(); return time.perf_counter()


def proj(x):
    return core.embed_vision(inputs_embeds=x)


@torch.no_grad()
def encode_pool3(pv, pos, Wp, Hp):
    """Stock encoder on the given patches, 3x3 pool, x sqrt(768) (as scripts/50, 52, 56)."""
    pad = torch.zeros(pos.shape[:2], dtype=torch.bool, device=dev)
    hs = vt.encoder(inputs_embeds=vt.patch_embedder(pv, pos, pad), attention_mask=~pad, pixel_position_ids=pos).last_hidden_state
    return (hs.float().reshape(1, Hp // 3, 3, Wp // 3, 3, -1).mean((2, 4)).reshape(1, -1, hs.shape[-1]) * vt.pooler.root_hidden_size).to(hs.dtype)


def page_pixels(img, B):
    b = proc.image_processor(images=[img], max_soft_tokens=B, pooling_kernel_size=3, return_tensors="pt")
    w, h = token_grid(b["image_position_ids"][0], 3)
    n = 9 * w * h
    return b["pixel_values"][:, :n].to(dev), b["image_position_ids"][:, :n].to(dev), 3 * w, 3 * h


# ------------------------------------------------------------------ crop-first band (copied from scripts/56, commit dfefbfc)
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


# ------------------------------------------------------------------ text paths (scripts/56)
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


for _q, _sz in (("What is the total?", [260]), ("Who signed the letter on page two?", [1081])):
    a, b = text_tiny(_q, ("image",) * len(_sz) + ("text",), _sz), text_fast(_q, _sz)
    assert all(torch.equal(a[k], b[k]) for k in TEXT), "text_fast differs from the processor's text"
print("text_fast == processor text (checked)", flush=True)


# ------------------------------------------------------------------ forwards (scripts/56)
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
def chunk(ti, feats, cache=None, use_cache=False, mode="plain"):
    """One forward of a chunk of the single un-padded sequence (no attention mask: the causal mask,
    offset by the cache, is built by transformers). mode: plain | fast (24-41 on the last position)."""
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
    """Greedy decoding continuing a filled cache (same stopping as generate: EOS or --max-new)."""
    ids, t = [], int(logits[0, -1].argmax())
    while True:
        ids.append(t)
        if t in EOS or len(ids) >= args.max_new:
            break
        o = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
        t = int(o.logits[0, -1].argmax())
    return proc.decode(ids, skip_special_tokens=True).strip(), ids


@torch.no_grad()
def generate(ti, feats):
    """HF greedy generate on the plain model (no prefill skip), batch 1 -> (answer, ids, first-step logits)."""
    kw = {k: ti[k] for k in TEXT if k in ti}
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        o = model.generate(**kw, pixel_values=TRIGGER[0], image_position_ids=TRIGGER[1], max_new_tokens=args.max_new,
                           do_sample=False, output_logits=True, return_dict_in_generate=True)
    finally:
        inj.feats = None
    ids = o.sequences[0, kw["input_ids"].shape[1]:].tolist()
    return proc.decode(ids, skip_special_tokens=True).strip(), ids, o.logits[0][0]


def signals(logits):
    p = torch.softmax(logits.float(), -1)
    t2 = p.topk(2).values
    ent = float(-(p * torch.log(p.clamp_min(1e-30))).sum())
    return {"maxp": float(t2[0]), "margin": float(t2[0] - t2[1]), "entropy": ent, "neg_entropy": -ent}


def att_rows(ti, pw, ph):
    s0, e0 = image_runs(ti["input_ids"][0], img_tok)[0]
    assert e0 - s0 == pw * ph
    return ro.att[0][:, s0:e0].float().mean(0).reshape(ph, pw).sum(1).cpu()


def cell_row_scores(r, ph, ch):
    ep, ec = torch.arange(ph + 1) / ph, torch.arange(ch + 1) / ch
    ov = (torch.minimum(ep[1:, None], ec[None, 1:]) - torch.maximum(ep[:-1, None], ec[None, :-1])).clamp_min(0) * ph
    return (r[:, None] * ov).sum(0)


def one_band(rc, cw, f=0.25):
    m = band_cells(rc, cw, f)
    rows = m.any(1).nonzero().flatten()
    return int(rows[0]), int(rows.numel())


def margin(lg):
    t = lg.float().topk(2).values
    return float(t[0] - t[1])


def maxdiff(a, b):
    return float((a.float() - b.float()).abs().max())


class ZeroPrompt:
    """Forward hooks on decoder layers 24..41 that zero every position but the last in the layer's
    output (selftest (i): prompt tokens' outputs of the KV-shared layers must be unused)."""

    def __init__(self):
        self.hs = []

    def __enter__(self):
        def h(mod, a, out):
            out = out.clone(); out[:, :-1] = 0; return out
        self.hs = [lm.layers[i].register_forward_hook(h) for i in range(FIRST_SHARED, len(lm.layers))]
        return self

    def __exit__(self, *e):
        for x in self.hs: x.remove()


class Q:
    """Per-question geometry and cached encodings (scripts/56)."""

    def __init__(self, img, q):
        self.img, self.q = img, q
        self.Wt, self.Ht = aligned_size(img)
        self.Wp, self.cw, self.ch = self.Wt // 16, self.Wt // 96, self.Ht // 96
        self.bands, self.pages = {}, {}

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

    def n_band(self):
        k = min(self.ch, max(1, round(0.25 * self.ch)))
        return 2 * k * (self.Wp // 3)


# ------------------------------------------------------------------ c1 continuation (scripts/56, variant c1 only)
def stock_str(q):
    return prompt_for(proc, q, ("image", "text"))


def conv_str(q):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]},
            {"role": "assistant", "content": [{"type": "text", "text": ""}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)


def cont_inputs(q, n_band):
    """Suffix inputs (empty model turn + band image + text + generation prompt) appended to the cache of
    the stock prompt. Asserts that the stock prompt is an exact string and token prefix of the rendering."""
    s0, full = stock_str(q), conv_str(q)
    assert full.startswith(s0), "stock prompt is not a prefix of the multi-turn rendering"
    rb = full[len(s0):].replace(IMG, BOI + IMG + EOI)
    ids = list(proc.tokenizer([rb], add_special_tokens=False)["input_ids"][0])
    f_ids = list(proc.tokenizer([full.replace(IMG, BOI + IMG + EOI)])["input_ids"][0])
    p_ids = list(proc.tokenizer([s0.replace(IMG, BOI + IMG + EOI)])["input_ids"][0])
    assert f_ids == p_ids + ids, "continuation tokens are not the exact token suffix of the rendering"
    assert ids.count(img_tok) == 1
    return expand(ids, [n_band])


meta["c1_template_example"] = conv_str("What is the total?")


@torch.no_grad()
def step1(x, B, use_cache=True):
    page, pw, ph = x.page(B)
    ti = text_fast(x.q, [pw * ph])
    ro.on = True
    try:
        out = run_fast(ti, page, TRIGGER, use_cache=use_cache)
    finally:
        ro.on = False
    lg = out.logits[0, -1]
    band = one_band(cell_row_scores(att_rows(ti, pw, ph), ph, x.ch), x.cw)
    return out.past_key_values, lg, band, ti


@torch.no_grad()
def zoom_logits(x, cache, band):
    S = x.band(*band)
    sfx = cont_inputs(x.q, S.shape[0])
    return chunk(sfx, S, cache=cache, use_cache=True, mode="fast").logits



# ---------------------------------------------------------------------------------------------------------------
# P7 additions
# ---------------------------------------------------------------------------------------------------------------
def prompt_t(q, mode):
    """P0's prompt (scripts/60 L94-96): stock prompt, thinking system turn iff mode == 't'."""
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=(mode == "t"))


def conv_str_mode(q, mode):
    """P1's c1 rendering (conv_str) with enable_thinking switched by mode."""
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]},
            {"role": "assistant", "content": [{"type": "text", "text": ""}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=(mode == "t"))


BOS = tok.bos_token
_qx = "What is the total?"
assert prompt_t(_qx, "n") == stock_str(_qx), "non-thinking prompt differs from P1's stock prompt"
assert conv_str_mode(_qx, "n") == conv_str(_qx), "non-thinking c1 rendering differs from P1's"
_pt, _pn = prompt_t(_qx, "t"), prompt_t(_qx, "n")
assert _pt.endswith(_pn[len(BOS):]) and _pn.startswith(BOS)
SYS_PREFIX = _pt[:len(_pt) - len(_pn) + len(BOS)]
assert "<|think|>" in SYS_PREFIX and "<|think|>" not in _pn
assert conv_str_mode(_qx, "t") == SYS_PREFIX + conv_str(_qx)[len(BOS):], "thinking c1 is not [bos + system turn] + P1's c1"
meta.update(thinking_system_prefix=SYS_PREFIX, zt_template_example=conv_str_mode(_qx, "t"), prompt_t_example=_pt)
print(json.dumps(meta), flush=True)
MAXNEW = {"n": args.max_new, "t": args.max_new_t}
# row -> (path, mode, zoom, page budget); band source: zt_p1120 computed (1120 first look), the 560 rows P1's stored band
ROW = {"zt_p1120": ("inject", "t", True, 1120), "zt_p560": ("inject", "t", True, 560), "t560": ("proc", "t", False, 560),
       "n_mt_p560": ("inject", "n", True, 560), "n_s560": ("inject", "n", False, 560),
       "t1120_proc": ("proc", "t", False, 1120), "t1120_inj": ("inject", "t", False, 1120)}


def seq_inject(q, mode, sizes):
    """Token inputs of one un-padded row for the inject path: page only (1 size) or c1 (2 sizes); text as text_fast."""
    s = conv_str_mode(q, mode) if len(sizes) == 2 else prompt_t(q, mode)
    tb = tok([s.replace(IMG, BOI + IMG + EOI)], padding=True, return_tensors="pt")
    tb = {"input_ids": tb["input_ids"], "attention_mask": tb["attention_mask"],
          "mm_token_type_ids": torch.tensor(proc.create_mm_token_type_ids(tb["input_ids"]))}
    return with_spans(tb, sizes, img_tok), s


def check_tokens(q, n_page, n_band):
    """zt sequence == P1's c1 tokens (stock prompt + continuation) with the thinking system turn in front."""
    p1 = text_fast(q, [n_page])["input_ids"][0].tolist() + cont_inputs(q, n_band)["input_ids"][0].tolist()
    n = seq_inject(q, "n", [n_page, n_band])[0]["input_ids"][0].tolist()
    t = seq_inject(q, "t", [n_page, n_band])[0]["input_ids"][0].tolist()
    d = len(t) - len(n)
    ok = (n == p1 and d > 0 and t[0] == n[0] and t[d + 1:] == n[1:] and tok.decode(t[:d + 1]) == SYS_PREFIX)
    po = text_fast(q, [n_page])["input_ids"][0].tolist()
    pt = seq_inject(q, "t", [n_page])[0]["input_ids"][0].tolist()
    ok_page = pt[len(pt) - len(po) + 1:] == po[1:] and seq_inject(q, "n", [n_page])[0]["input_ids"][0].tolist() == po
    return ok, ok_page, d


def pad_left(rows):
    L = max(r["input_ids"].shape[1] for r in rows)
    out = {}
    for k, v in (("input_ids", tok.pad_token_id), ("attention_mask", 0), ("mm_token_type_ids", 0)):
        out[k] = torch.cat([torch.cat([torch.full((1, L - r[k].shape[1]), v, dtype=r[k].dtype), r[k]], 1) for r in rows]).to(dev)
    return out


def parse_row(ids, mode, prompt_str):
    """scripts/60 parse_row verbatim. ids = generated ids of one row (after the prompt, padding after EOS included)."""
    cut = next((i for i, t in enumerate(ids) if t in EOS), None)
    ids = ids[:cut + 1] if cut is not None else ids
    body = ids[:-1] if cut is not None else ids
    raw = proc.decode(ids, skip_special_tokens=False)
    r = {"n_gen": len(ids), "eos": ids[cut] if cut is not None else None, "hit_cap": cut is None, "raw": raw}
    opened, closed = SOC in body, EOC in body
    if opened and closed:
        nt = body.index(EOC) + 1
    elif opened:
        nt = len(body)
    else:
        nt = 0
    r.update(think_opened=opened, finished_thinking=(not opened) or closed, think_tokens=nt, answer_tokens=len(body) - nt)
    if mode == "n":
        r["answer"] = proc.decode(ids, skip_special_tokens=True).strip()
    else:
        parsed = tok.parse_response(raw, prefix=prompt_str)
        r["answer"] = (parsed.get("content") or "").strip()
        r["thinking_text_len"] = len(parsed.get("thinking") or "")
    return r


@torch.no_grad()
def gen(items, row):
    """One batched greedy generate for `row` over items (dicts with x = Q, band). -> list of (parsed row, info)."""
    path, mode, zoom, B = ROW[row]
    if path == "proc":                                   # P0's generate (scripts/60 L141-159)
        ps = [prompt_t(it["x"].q, mode) for it in items]
        b = proc(text=ps, images=[[it["x"].img] for it in items], max_soft_tokens=B, pooling_kernel_size=3,
                 padding=True, return_tensors="pt").to(dev)
        kw, feats = dict(b), None
        tinfo = [{} for _ in items]
    else:
        seqs, feats, ps, tinfo = [], [], [], []
        for it in items:
            page, pw, ph = it["x"].page(B)
            sizes, f = [pw * ph], [page]
            if zoom:
                S = it["x"].band(*it["band"])
                sizes.append(S.shape[0]); f.append(S)
            ti, s = seq_inject(it["x"].q, mode, sizes)
            seqs.append(ti); feats += f; ps.append(s)
            tinfo.append({"page_tokens": sizes[0], "band_tokens": sizes[1] if zoom else 0})
        kw = pad_left(seqs)
        kw["pixel_values"], kw["image_position_ids"] = TRIGGER
    if len(items) > 1:
        assert bool(kw["attention_mask"][:, -1].all()), "expected left padding"
    if feats is not None:
        inj.feats = [torch.cat(feats, 0)]
    try:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        o = model.generate(**kw, max_new_tokens=MAXNEW[mode], do_sample=False)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
    finally:
        inj.feats = None
    L0 = kw["input_ids"].shape[1]
    lens = kw["attention_mask"].sum(1).tolist()
    info = {"batch_size": len(items), "batch_wall_s": wall, "batch_steps": int(o.shape[1] - L0)}
    out = []
    for i in range(len(items)):
        r = parse_row(o[i, L0:].tolist(), mode, ps[i])
        r["prompt_tokens"] = int(lens[i]); r.update(tinfo[i])
        out.append((r, info))
    return out


def gen_safe(items, row):
    """gen with OOM fallback: halve the batch and retry (logged), as scripts/60. The retry runs AFTER the except block,
    so the failed attempt's frames (and their activations) are released first (the in-handler retry of the first P7 smoke
    kept them alive and failed down to batch 1)."""
    try:
        return gen(items, row)
    except torch.OutOfMemoryError:
        pass
    inj.feats = None
    gc.collect(); torch.cuda.empty_cache()
    assert len(items) > 1, "OOM at batch 1"
    h = len(items) // 2
    print(f"OOM at batch {len(items)} (row {row}); splitting into {h} + {len(items) - h}", flush=True)
    return gen_safe(items[:h], row) + gen_safe(items[h:], row)


# ------------------------------------------------------------------ data and stored rows
def load_set(limit=None):
    """InfographicVQA validation in stream order (P1 / P0): questions + image bytes by md5 (decoded on use)."""
    s = load_dataset("lmms-lab/DocVQA", DS, split="validation", streaming=True).cast_column("image", DImage(decode=False))
    Qs, IM = [], {}
    for j, ex in enumerate(s):
        if limit is not None and j >= limit: break
        bts = ex["image"]["bytes"]
        h = hashlib.md5(bts).hexdigest()
        IM.setdefault(h, bts)
        Qs.append({"j": j, "qid": str(ex["questionId"]), "q": ex["question"], "answers": list(ex["answers"]), "md5": h})
    if limit is None:
        assert len(Qs) == NVAL, f"stream has {len(Qs)} questions, expected {NVAL}"
    return Qs, IM


def decode(bts):
    return Image.open(io.BytesIO(bts)).convert("RGB")


P1 = {r["j"]: r for r in map(json.loads, open(args.p1)) if r.get("ds") == DS and "j" in r}
P0T = {(r["j"], r["budget"]): r for r in map(json.loads, open(args.p0)) if r.get("ds") == DS and r.get("mode") == "t"}
assert len(P1) == NVAL and sum(1 for k in P0T if k[1] == 1120) == NVAL and sum(1 for k in P0T if k[1] == 280) == NVAL
KEYS = json.load(open(os.path.join(ROOT, "outputs/results/paper_p1/image_keys.json")))["sets"][DS]["rows"]
KEYS = {r["j"]: r for r in KEYS}
SORTKEY = {j: 0.5 * (P0T[(j, 280)]["n_gen"] + P0T[(j, 1120)]["n_gen"]) for j in range(NVAL)}
meta.update(p1_sha256=hashlib.sha256(open(args.p1, "rb").read()).hexdigest(), p0_sha256=hashlib.sha256(open(args.p0, "rb").read()).hexdigest())


def check_qids(Qs):
    for x in Qs:
        j = x["j"]
        assert P1[j]["qid"] == x["qid"] and P0T[(j, 1120)]["qid"] == x["qid"] and KEYS[j]["qid"] == x["qid"], f"qid mismatch at j={j}"
        assert KEYS[j]["md5"] == x["md5"], f"image md5 differs from P1's image_keys.json at j={j}"


def make_item(x, IM):
    return {"j": x["j"], "qid": x["qid"], "answers": x["answers"], "q": x["q"], "x": Q(decode(IM[x["md5"]]), x["q"])}


def stored_band(j):
    r = P1[j]["rows"]["stock560_skip"]
    return (r["band_start"], r["band_rows"])


@torch.no_grad()
def first_look(it, B):
    """P1's step 1 (non-thinking stock prompt, layer-29 band, first-token entropy); the cache is dropped."""
    _, lg, band, _ = step1(it["x"], B)
    return band, signals(lg), int(lg.argmax())


def prepare(items, row):
    for it in items:
        if not ROW[row][2]:
            it["band"], it["band_source"] = None, None
        elif ROW[row][3] == 1120:
            band, sg, ft = first_look(it, 1120)
            it["band"], it["band_source"], it["fl1120"] = band, "computed: 1120 first look, layer 29", {"entropy": sg["entropy"], "first_tok": ft}
        else:
            it["band"], it["band_source"] = stored_band(it["j"]), "P1 stored (stock560_skip)"


def record(it, row, r, info):
    path, mode, zoom, B = ROW[row]
    golds = it["answers"]
    score = anls(r["answer"], golds) if r["finished_thinking"] else 0.0
    rec = {"ds": DS, "qid": it["qid"], "j": it["j"], "row": row, "page": B, "mode": mode, "zoom": zoom, "path": path,
           "question": it["q"], "answers": golds, "raw": r["raw"], "answer": r["answer"], "anls": score,
           "anls_if_parsed": anls(r["answer"], golds), "n_gen": r["n_gen"], "think_tokens": r["think_tokens"],
           "answer_tokens": r["answer_tokens"], "think_opened": r["think_opened"], "finished_thinking": r["finished_thinking"],
           "hit_cap": r["hit_cap"], "eos": r["eos"], "prompt_tokens": r["prompt_tokens"], **info,
           "time_s": info["batch_wall_s"] / info["batch_size"], "sort_key": SORTKEY[it["j"]]}
    for k in ("page_tokens", "band_tokens", "thinking_text_len"):
        if k in r: rec[k] = r[k]
    if zoom:
        rec.update(band_start=it["band"][0], band_rows=it["band"][1], band_source=it["band_source"])
    if "fl1120" in it:
        rec["first_look_1120"] = it["fl1120"]
    return rec


ROW_BS = {"zt_p1120": args.bs_1120}


def run_rows(items, rows, fout, agg, t0):
    for row in rows:
        b = ROW_BS.get(row, args.bs)
        res = []
        for i in range(0, len(items), b):
            prepare(items[i:i + b], row)
            res += gen_safe(items[i:i + b], row)
        for it, (r, info) in zip(items, res):
            rec = record(it, row, r, info)
            fout.write(json.dumps(rec) + "\n")
            a = agg.setdefault(row, {"n": 0, "anls": 0.0, "t": 0.0, "unf": 0, "tok": 0, "nothink": 0})
            a["n"] += 1; a["anls"] += rec["anls"]; a["t"] += rec["time_s"]; a["unf"] += int(not rec["finished_thinking"])
            a["tok"] += rec["n_gen"]; a["nothink"] += int(not rec["think_opened"])
        fout.flush()
    print(f"[{time.time() - t0:.0f}s] peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB | " + "; ".join(
        f"{row}: n={a['n']} anls {a['anls'] / a['n']:.3f} {a['t'] / a['n']:.2f} s/q {a['tok'] / a['n']:.0f} tok unf {a['unf']} nothink {a['nothink']}"
        for row, a in agg.items()), flush=True)


# ======================================================================================= selftest
if args.mode == "selftest":
    N = max(args.n_gate_n, args.n_gate_t)
    Qs, IM = load_set(N)
    check_qids(Qs)
    items = [make_item(x, IM) for x in Qs]
    out = open(os.path.join(args.out, "selftest.jsonl"), "w")
    out.write(json.dumps({"meta": meta}) + "\n")
    summ = {"n_gate_n": args.n_gate_n, "n_gate_t": args.n_gate_t}
    # (1) token sequences, bands, first looks
    tokc, bandc, ent560, b1120 = [], [], [], []
    for it in items[:args.n_gate_n]:
        x = it["x"]
        band, sg, ft = first_look(it, 560)
        st = P1[it["j"]]["rows"]["stock560_skip"]
        bandc.append(list(band) == [st["band_start"], st["band_rows"]])
        ent560.append(abs(sg["entropy"] - st["entropy"]))
        S = x.band(*stored_band(it["j"]))
        ok, okp, d = check_tokens(x.q, x.page(560)[1] * x.page(560)[2], S.shape[0])
        tokc.append(ok and okp)
        b2, sg2, ft2 = first_look(it, 1120)
        s11 = P1[it["j"]]["rows"]["stock1120_skip"]
        b1120.append({"j": it["j"], "band1120": list(b2), "band560_stored": list(stored_band(it["j"])), "first_tok_eq_p1": ft2 == s11["first_tok"],
                      "d_entropy_p1": abs(sg2["entropy"] - s11["entropy"])})
        out.write(json.dumps({"check": "tokens_band", "j": it["j"], "tokens_ok": ok, "tokens_page_ok": okp, "sys_prefix_tokens": d,
                              "band560": list(band), "band560_p1": [st["band_start"], st["band_rows"]], "d_entropy560": ent560[-1], **b1120[-1]}) + "\n")
    summ["tokens_eq"] = sum(tokc)
    summ["band560_eq_p1"] = sum(bandc)
    summ["max_d_entropy560"] = max(ent560)
    summ["first_tok1120_eq_p1"] = sum(b["first_tok_eq_p1"] for b in b1120)
    summ["max_d_entropy1120"] = max(b["d_entropy_p1"] for b in b1120)
    print(json.dumps(summ), flush=True)
    assert summ["tokens_eq"] == args.n_gate_n, "zt token sequence differs from P1's c1 + thinking system turn"
    # (2) feature paths: P0's stock tower (processor, padded) vs P1's encode_pool3 page at 560 / 1120
    fd = []
    for it in items[:3]:
        for B in (560, 1120):
            b = proc(text=[prompt_t(it["q"], "n")], images=[[it["x"].img]], max_soft_tokens=B, pooling_kernel_size=3, return_tensors="pt").to(dev)
            with torch.no_grad():
                f = inj._orig(b["pixel_values"], b["image_position_ids"]).pooler_output[0]
            pg = it["x"].page(B)[0]
            fd.append({"j": it["j"], "B": B, "shape_proc": list(f.shape), "shape_inject": list(pg.shape),
                       "maxdiff": maxdiff(f, pg) if f.shape == pg.shape else None})
    summ["feature_path_diff"] = fd
    print(json.dumps(fd), flush=True)
    # (3) thinking off: batched c1 / page-only vs P1's stored predictions
    G = items[:args.n_gate_n]
    for it in G:
        it["band"], it["band_source"] = stored_band(it["j"]), "P1 stored (stock560_skip)"
    res = {}
    for row, ref in (("n_mt_p560", "mt_p560"), ("n_s560", "stock560_skip")):
        rr = []
        for i in range(0, len(G), args.bs):
            rr += gen_safe(G[i:i + args.bs], row)
        eq = 0
        for it, (r, info) in zip(G, rr):
            p = P1[it["j"]]["rows"][ref]["pred"]
            eq += int(r["answer"] == p)
            out.write(json.dumps({"check": row, "j": it["j"], "answer": r["answer"], "p1_pred": p, "eq": r["answer"] == p,
                                  "n_gen": r["n_gen"], "batch_size": info["batch_size"]}) + "\n")
        res[row] = eq
        print(f"[selftest] {row} == P1 {ref}: {eq} / {len(G)}", flush=True)
    summ["n_mt_p560_eq_p1"] = res["n_mt_p560"]
    summ["n_s560_eq_p1"] = res["n_s560"]
    # (4) thinking on: stock 1120 on the first 20, P0's path and the inject path, vs P0's stored t1120 answers
    T = items[:args.n_gate_t]
    for row in ("t1120_proc", "t1120_inj"):
        rr = gen_safe(T, row)
        eq = raweq = 0
        for it, (r, info) in zip(T, rr):
            p0 = P0T[(it["j"], 1120)]
            eq += int(r["answer"] == p0["answer"]); raweq += int(r["raw"] == p0["raw"])
            out.write(json.dumps({"check": row, "j": it["j"], "answer": r["answer"], "p0_answer": p0["answer"], "eq": r["answer"] == p0["answer"],
                                  "raw_eq": r["raw"] == p0["raw"], "n_gen": r["n_gen"], "p0_n_gen": p0["n_gen"], "anls": anls(r["answer"], it["answers"]) if r["finished_thinking"] else 0.0,
                                  "p0_anls": p0["anls"], "batch_wall_s": info["batch_wall_s"]}) + "\n")
        summ[f"{row}_eq_p0"], summ[f"{row}_raw_eq_p0"] = eq, raweq
        print(f"[selftest] {row} == P0 t1120: answers {eq} / {len(T)}, raw {raweq} / {len(T)}", flush=True)
    out.close()
    summ["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    summ["passed"] = bool(summ["band560_eq_p1"] == args.n_gate_n and summ["n_mt_p560_eq_p1"] >= args.n_gate_n - 2)
    json.dump(summ, open(os.path.join(args.out, "selftest_summary.json"), "w"), indent=1)
    print("SELFTEST " + json.dumps(summ), flush=True)
    assert summ["passed"], "selftest gate failed (band 560 must equal P1 on every question; c1 thinking-off >= n - 2 equal to P1 mt_p560)"
    print("SELFTEST PASSED", flush=True)
    os._exit(0)

# ======================================================================================= smoke
if args.mode == "smoke":
    Qs, IM = load_set(args.n)
    check_qids(Qs)
    items = [make_item(x, IM) for x in Qs]
    bandc = []
    for it in items:
        band, _, _ = first_look(it, 560)
        bandc.append(list(band) == list(stored_band(it["j"])))
    print(f"[smoke] recomputed band 560 == P1 stored band: {sum(bandc)} / {len(bandc)}", flush=True)
    path = os.path.join(args.out, "preds.jsonl")
    fout = open(path, "w")
    fout.write(json.dumps({"meta": meta, "band560_eq_p1": sum(bandc), "n": len(bandc)}) + "\n")
    agg, t0 = {}, time.time()
    for i in range(0, len(items), args.bs):
        run_rows(items[i:i + args.bs], args.rows, fout, agg, t0)
    fout.close()
    json.dump({"band560_eq_p1": sum(bandc), "n": len(bandc), "agg": agg, "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
               "wall_s": time.time() - t0}, open(os.path.join(args.out, "smoke_summary.json"), "w"), indent=1)
    assert sum(bandc) == len(bandc), "recomputed 560 band differs from P1's stored band"
    print("DONE", flush=True)
    os._exit(0)

# ======================================================================================= eval
Qs, IM = load_set()
check_qids(Qs)
QJ = {x["j"]: x for x in Qs}
print(f"loaded {len(Qs)} questions, {len(IM)} distinct images ({sum(len(b) for b in IM.values()) / 2**20:.0f} MB)", flush=True)
order = sorted(range(NVAL), key=lambda j: (-SORTKEY[j], j))
if args.limit:
    order = order[:args.limit]
path = os.path.join(args.out, "preds.jsonl")
done = {(r["j"], r["row"]) for r in map(json.loads, open(path)) if "row" in r} if os.path.exists(path) else set()
fout = open(path, "a")
fout.write(json.dumps({"meta" if not done else "meta_resume": meta, "done_rows": len(done)}) + "\n"); fout.flush()
agg, t0 = {}, time.time()
for row in args.rows:
    pend = [j for j in order if (j, row) not in done]
    print(f"row {row}: {len(pend)} pending of {len(order)}", flush=True)
    b = ROW_BS.get(row, args.bs)
    for i in range(0, len(pend), b):
        items = [make_item(QJ[j], IM) for j in pend[i:i + b]]
        run_rows(items, [row], fout, agg, t0)
        del items
fout.close()
print("FINAL " + "; ".join(f"{row} {a['anls'] / a['n']:.4f} (n={a['n']}, {a['t'] / a['n']:.2f} s/q, unfinished {a['unf']})" for row, a in agg.items()), flush=True)
print("DONE", flush=True)
os._exit(0)
