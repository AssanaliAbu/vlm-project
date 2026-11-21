"""Paper P10 phase 1 "think longer or look closer" (2026-11-18): the GPU rows. Rule and spec: notes/decisions.md, entry
"2026-11-18: P10 'think longer or look closer' (merged run ...)"; implementation details in the P10 implementation entry
written before any row. Gemma 4 E4B fully frozen; the only trained component is the small gate (scripts/86, CPU / GPU,
src/merger/p10gate.py). THINKING MODE IS ON only for the rows t280 / t560 / t1120 / t1120pool6 / zt_p1120 / ctl_rep /
ctl_rand (and the selftest's thinking checks), as the P10 rule names them; every other row is non-thinking (hard rule 5).

Method code: scripts/70_paper_p3.py lines 104-420 VERBATIM (the P1 method of scripts/58 with the task's full user text:
encoder, crop-first band, text paths, forwards, Q, c1 continuation, step 1, zoom), checked with `diff` in the
implementation entry. Text of the user turn: InfographicVQA / DocVQA (and their train questions) = question + P1's SUFFIX
(asserted equal to P1's prompt); ChartQA = lmms-eval's ChartQA text (scripts/70_lmms_metrics.doc_text), as P3.

Rows / passes (results keyed, append-only, resume-safe):
  H        (2026-11-20 amendment) the last-position hidden state at the output of decoder layer 29 at the stage-1 prompt and at the
           stage-2 (band) prompt, read by a forward hook inside the two stage12 forwards (no extra pass), float16 in hidden_TAG.f16.
  stage12  (non-thinking, single prefill, P1's path) page 560 first look with the layer-29 read-out: a1, e1, maxp1, margin1,
           band, attention map 1 (page tokens); c1 zoom continuation on a copy of the cache with the read-out on: a2, e2,
           maxp2, margin2, attention map 2 (band tokens). Maps stored as 16 x 16 (src/merger/p10gate.map16).
  fl1120   non-thinking 1120 first look (P1 step 1): entropy (B2's signal) and the 1120 band (for zt_p1120 / controls).
  thinking rows (batched HF generate, left padding, greedy, 2,048 new tokens, parser = tokenizer.parse_response, unclosed
           thought channel = wrong, as P0 / P7):
           t280 / t560 / t1120   P0's path (processor + stock vision tower in chunks), stock prompt + thinking system turn;
           t1120pool6            the same with the processor at max_soft_tokens=280, pooling_kernel_size=6 (= the 1120 pixel
                                 budget, 10,080 patches) and the tower's pooling kernel set to 6 (about 280 tokens);
           zt_p1120              P7's inject path: thinking system turn + P1's c1 sequence, page 1120 + the 1120 band;
           ctl_rep / ctl_rand    thinking-skip control: [page 1120][text] + empty model turn + [text] (no band) / the zt
                                 sequence with a random band of the same height.
Modes:
  selftest  gates before any row (see the implementation entry): per set the first 50 listed questions: stage12 vs stored P1 /
            P3 rows (a1, e1 bit-equal, band, a2), stock 280 / 1120 answers and entropies; thinking: t1120 on the first 20
            InfographicVQA questions via P0's path (hard: >= 19 / 20 equal to P0) and the inject path; bit-checks reported for
            P0 t280, P7 zt_p1120 / t560 on 50; zt / ctl token sequences; pool6 token counts and feature-path diff.
  smoke     the first --n questions of a few row types (projection only; rows kept in smoke_TAG/, not reused).
  fit       gate-fitting set (2026-11-20 amendment: --n-fit 3,000 per source): The Cauldron infographic_vqa / docvqa / chartqa train
            by P1's calibration procedure (the first 1,000 infographic / docvqa ones are compared with P1's stored calibration rows);
            a source with fewer usable images than --n-fit (infographic_vqa: 2,118 rows) gets further QAs of the same images;
            every image de-duplicated by dHash against InfographicVQA val, DocVQA val (stored hashes) and ChartQA test
            (computed here); pass A = stage12 + fl1120; pass B = zt_p1120 (thinking) on all.
  feat      stage12 on every listed evaluation question (gate features; agreement with the stored rows reported).
  think     --set S --rows R...: thinking rows on the set's list (pool6: the pool6 list; ctl_*: the control list).
  timing    batch 1, PIL image -> last answer token, the 100 listed questions per set, 5 warm-ups: non-thinking stock
            280 / 560 / 1120 and the cascade components (median of 3), thinking rows (one run each), the trained gates' own
            time, and lbt50 with G-ent executed for real (one run).
Usage: python scripts/84_paper_p10.py --mode think --set DocVQA --rows t280 zt_p1120 --out DIR --tag a
"""
import argparse, copy, gc, hashlib, io, json, math, os, random, statistics, sys, time
from importlib import import_module

import numpy as np
import torch
from datasets import Image as DImage, load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from merger.fovea import band_cells  # noqa: E402
from merger.mixed import SUFFIX, Injector, anls, image_runs, prompt_for, with_spans  # noqa: E402
from merger.patch_gemma import set_pooling_kernel, token_grid  # noqa: E402
from merger.prefill import FastPrefill, Readout  # noqa: E402
from merger import p10gate as G10  # noqa: E402
M = import_module("70_lmms_metrics")

ALL_SETS = ["ChartQA", "TextVQA", "POPE"]          # only used by the verbatim P3 block's template example
SETS = ["InfographicVQA", "DocVQA", "ChartQA"]
DSPEC = {"InfographicVQA": ("lmms-lab/DocVQA", "InfographicVQA", "validation", "539088ef8a8ada01ac8e2e6d4e372586748a265e", 2801),
         "DocVQA": ("lmms-lab/DocVQA", "DocVQA", "validation", "539088ef8a8ada01ac8e2e6d4e372586748a265e", 5349),
         "ChartQA": ("lmms-lab-encoder/ChartQA", None, "test", "9e63b7df1592a1c2158e735cc1725454aef0d6d9", 2500)}
TROWS = ["t280", "t560", "t1120", "t1120pool6", "zt_p1120", "ctl_rep", "ctl_rand", "t280inj", "t280ref"]

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["selftest", "smoke", "fit", "feat", "think", "timing"])
ap.add_argument("--out", required=True, help="results root ($RES)")
ap.add_argument("--tag", default="a", help="pod tag; per-pod file names")
ap.add_argument("--set", default=None, choices=SETS)
ap.add_argument("--sets", nargs="+", default=SETS, choices=SETS)
ap.add_argument("--rows", nargs="+", default=[], choices=TROWS)
ap.add_argument("--samples", default=os.path.join(ROOT, "outputs/results/paper_p10/samples.json"))
ap.add_argument("--gate-dir", default=None, help="timing: the gate directory (gate.json + weights) for the gate time and real lbt50")
ap.add_argument("--n", type=int, default=64, help="smoke: questions per row type")
ap.add_argument("--n-fit", type=int, default=3000, help="fit: questions per source (2026-11-20 amendment: 3,000; cost cut: 2,000)")
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--bs-1120", type=int, default=32, help="batch for the page-1120 inject rows (zt_p1120 / ctl_*), as P7")
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--max-new-t", type=int, default=2048)
ap.add_argument("--vchunk", type=int, default=8)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--timing-n", type=int, default=100)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--threads", type=int, default=None)
ap.add_argument("--refiner-ckpt", default=os.path.join(ROOT, "outputs/ckpt_refiner/rung280/conv_0_final.pt"),
                help="F19 CNN refiner (rows t280inj / t280ref, 2026-11-21 entry; .pt files are not in git: copied to the pod)")
ap.add_argument("--cache-dir", default="/root/local/p10_images", help="image bytes cache on the pod disk (not results)")
args = ap.parse_args()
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
assert n_train == 0, "Gemma must be fully frozen"
print(f"trainable Gemma parameters: {n_train} (Gemma frozen); audio tower removed ({n_audio} params)", flush=True)
print("THINKING MODE ON only for rows " + ", ".join(TROWS) + " (P10 rule); stage12 / fl1120 / stock rows are non-thinking", flush=True)
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
inj, fast, ro = Injector(model), FastPrefill(lm), Readout(lm, 29)
FIRST_SHARED = fast.first
tok = proc.tokenizer
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
IMG, BOI, EOI = proc.image_token, proc.boi_token, proc.eoi_token
TINY = Image.new("RGB", (96, 96), "white")
TEXT = ("input_ids", "attention_mask", "mm_token_type_ids")
EOS = model.generation_config.eos_token_id
EOS = set(EOS if isinstance(EOS, (list, tuple)) else [EOS])
SOC, EOC = tok.convert_tokens_to_ids("<|channel>"), tok.convert_tokens_to_ids("<channel|>")
assert tok.padding_side == "left", tok.padding_side

# P0's chunked vision tower (scripts/60 L77-90), wrapped around the injector (inj.feats None -> stock tower)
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
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "tag": args.tag, "torch": torch.__version__,
        "transformers": __import__("transformers").__version__, "datasets": __import__("datasets").__version__, "mode": args.mode,
        "args": vars(args), "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(), "trainable_gemma_params": n_train,
        "audio_params_removed": n_audio, "first_kv_shared_layer": FIRST_SHARED, "eos": sorted(EOS), "soc": SOC, "eoc": EOC,
        "thinking": "ON only for " + ", ".join(TROWS), "gpu_mem_total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "weights_gb": torch.cuda.memory_allocated() / 2**30}


# ---------------------------------------------------------------------------------------------------------------
# scripts/70_paper_p3.py lines 104-420 VERBATIM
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


# ------------------------------------------------------------------ text paths (scripts/58, with the task's full user text)
def prompt_text(text, layout):
    """Chat-template rendering, non-thinking; `text` is the task's full doc_to_text string (prompt included)."""
    content = [{"type": "image"} if p == "image" else {"type": "text", "text": text} for p in layout]
    return proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False, enable_thinking=False)


_TRIG = proc(text=[prompt_text("x", ("image", "text"))], images=[[TINY]], max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
TRIGGER = (_TRIG["pixel_values"].to(dev), _TRIG["image_position_ids"].to(dev))


def text_tiny(q, layout, sizes):
    tb = proc(text=[prompt_text(q, layout)], images=[[TINY] * len(sizes)], max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


def text_fast(q, sizes):
    s = prompt_text(q, ("image",) * len(sizes) + ("text",)).replace(IMG, BOI + IMG + EOI)
    tb = proc.tokenizer([s], padding=True, return_tensors="pt")
    tb = {"input_ids": tb["input_ids"], "attention_mask": tb["attention_mask"],
          "mm_token_type_ids": torch.tensor(proc.create_mm_token_type_ids(tb["input_ids"]))}
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


def expand(ids, sizes):
    t = torch.tensor([ids])
    tb = {"input_ids": t, "attention_mask": torch.ones_like(t), "mm_token_type_ids": torch.tensor(proc.create_mm_token_type_ids([ids]))}
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


for _q, _sz in ((M.doc_text("ChartQA", {"question": "What is the total?"}), [260]),
                (M.doc_text("TextVQA", {"question": "who signed the letter on page two?"}), [1081]),
                (M.doc_text("POPE", {"question": "Is there a dog in the image?"}), [130])):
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


# ------------------------------------------------------------------ c1 continuation (scripts/58, the task's full user text in both turns)
def stock_str(q):
    return prompt_text(q, ("image", "text"))


def conv_str(q):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]},
            {"role": "assistant", "content": [{"type": "text", "text": ""}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)


def cont_inputs(q, n_band):
    s0, full = stock_str(q), conv_str(q)
    assert full.startswith(s0), "stock prompt is not a prefix of the multi-turn rendering"
    rb = full[len(s0):].replace(IMG, BOI + IMG + EOI)
    ids = list(proc.tokenizer([rb], add_special_tokens=False)["input_ids"][0])
    f_ids = list(proc.tokenizer([full.replace(IMG, BOI + IMG + EOI)])["input_ids"][0])
    p_ids = list(proc.tokenizer([s0.replace(IMG, BOI + IMG + EOI)])["input_ids"][0])
    assert f_ids == p_ids + ids, "continuation tokens are not the exact token suffix of the rendering"
    assert ids.count(img_tok) == 1
    return expand(ids, [n_band])


meta["c1_template_example"] = {d: conv_str(M.doc_text(d, {"question": "what is shown?"})) for d in ALL_SETS}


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
# P10 additions
# ---------------------------------------------------------------------------------------------------------------
BOS = tok.bos_token
HDIM = lm.config.hidden_size


class HCap:
    """Feature group H (2026-11-20 amendment): the LLM's last-position hidden state at the output of decoder layer 29, read by a
    forward hook on the original layer module while `.on` (it also fires inside FastPrefill's last-position wrapper). It reads
    the passes the cascade already runs (stage-1 prompt, stage-2 band prompt): no extra forward."""

    def __init__(self, layer):
        self.on, self.h = False, None
        fast.orig[layer].register_forward_hook(self._hook)

    def _hook(self, mod, a, out):
        if self.on:
            o = out[0] if isinstance(out, tuple) else out
            self.h = o[0, -1].detach().clone()


hc = HCap(29)
HREC = 2 * HDIM * 2          # bytes per question: (stage-1 H, stage-2 H) as float16


class HStore:
    """Append-only float16 file of H records (2 x HDIM per question); the row's `h_off` is its record index. A partial record
    left by a crash is truncated at open; records without a row (crash between the two writes) are never referenced."""

    def __init__(self, path):
        self.path = path
        n = os.path.getsize(path) if os.path.exists(path) else 0
        if n % HREC:
            with open(path, "r+b") as f: f.truncate(n - n % HREC)
            n -= n % HREC
        self.n = n // HREC
        self.f = open(path, "ab")

    def add(self, h1, h2):
        self.f.write(torch.stack([h1, h2]).to(torch.float16).cpu().numpy().tobytes()); self.f.flush()
        self.n += 1
        return self.n - 1


EMPTY = {"role": "assistant", "content": [{"type": "text", "text": ""}]}


def tmpl(msgs, mode):
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=(mode == "t"))


def user(text, image=True):
    return {"role": "user", "content": ([{"type": "image"}] if image else []) + [{"type": "text", "text": text}]}


def prompt_t(text, mode):
    return tmpl([user(text)], mode)


def conv_t(text, mode):
    return tmpl([user(text), EMPTY, user(text)], mode)


def rep_t(text, mode):
    """Thinking-skip control (ii): the c1 form with the second user turn's image removed (question repeated, no band)."""
    return tmpl([user(text), EMPTY, user(text, image=False)], mode)


for _q in ("What is the total?", "Who signed the letter on page two?"):
    _x = _q + SUFFIX
    assert prompt_t(_x, "n") == prompt_for(proc, _q, ("image", "text")) == stock_str(_x), "P10 prompt differs from P1's"
    assert conv_t(_x, "n") == conv_str(_x)
for _x in ("What is the total?" + SUFFIX, M.doc_text("ChartQA", {"question": "What is the total?"})):
    _pt, _pn = prompt_t(_x, "t"), prompt_t(_x, "n")
    assert _pn.startswith(BOS) and _pt.endswith(_pn[len(BOS):])
    SYS_PREFIX = _pt[:len(_pt) - len(_pn) + len(BOS)]
    assert "<|think|>" in SYS_PREFIX and "<|think|>" not in _pn
    assert conv_t(_x, "t") == SYS_PREFIX + conv_str(_x)[len(BOS):], "thinking c1 is not [bos + system turn] + P1's c1"
    assert rep_t(_x, "t") == SYS_PREFIX + rep_t(_x, "n")[len(BOS):]
_xe = "What is the total?" + SUFFIX
meta.update(thinking_system_prefix=SYS_PREFIX, rendered={"t1120": prompt_t(_xe, "t"), "zt_p1120 (iii)": conv_t(_xe, "t"),
                                                          "ctl_rep (ii)": rep_t(_xe, "t"), "chartqa_text": M.doc_text("ChartQA", {"question": "What is the total?"})})
MAXNEW = {"n": args.max_new, "t": args.max_new_t}
# row -> (path, mode, kind, max_soft_tokens, pooling kernel)
ROWDEF = {"t280": ("proc", "t", "page", 280, 3), "t560": ("proc", "t", "page", 560, 3), "t1120": ("proc", "t", "page", 1120, 3),
          "t1120pool6": ("proc", "t", "page", 280, 6), "zt_p1120": ("inject", "t", "zoom", 1120, 3), "ctl_rep": ("inject", "t", "rep", 1120, 3),
          "ctl_rand": ("inject", "t", "zoom", 1120, 3),
          # selftest only
          "t1120_inj": ("inject", "t", "page", 1120, 3), "n_pool6": ("proc", "n", "page", 280, 6),
          # 2026-11-21, reported only: budget 280 through scripts/37's feature path (stock tower -> pooled grid -> [F19 CNN refiner]
          # -> embed_vision -> injected), thinking on; n280* = the same with thinking off (check against the stored F19 rows)
          "t280inj": ("refiner", "t", "stock", 280, 3), "t280ref": ("refiner", "t", "ref", 280, 3),
          "n280inj": ("refiner", "n", "stock", 280, 3), "n280ref": ("refiner", "n", "ref", 280, 3)}
_REF = {}


def refiner_mod():
    """The F19 CNN refiner (scripts/37: ck['arch'], ck['state_dict'], rung 280), loaded once."""
    if "m" not in _REF:
        from merger.refiner import build_refiner
        ck = torch.load(args.refiner_ckpt, map_location="cpu", weights_only=False)        # our own F19 checkpoint (scripts/36)
        assert ck["rung"] == 280 and ck["spec"] == "conv:0", (ck.get("rung"), ck.get("spec"))
        m = build_refiner(ck["arch"]).to(dev).eval(); m.load_state_dict(ck["state_dict"])
        for p_ in m.parameters(): p_.requires_grad_(False)
        _REF["m"], _REF["sha256"] = m, sha(args.refiner_ckpt)
        meta["refiner"] = {"ckpt": args.refiner_ckpt, "sha256": _REF["sha256"], "spec": ck["spec"], "arch": ck["arch"], "params": sum(p_.numel() for p_ in m.parameters())}
        print("refiner " + json.dumps(meta["refiner"]), flush=True)
    return _REF["m"]


@torch.no_grad()
def refiner_feats(img, text, mode, use_ref):
    """scripts/37 L57-66 for one image: processor at 280, stock vision tower, pooled grid [h, w, 768], the refiner (or not), then
    embed_vision. -> (LLM-space features [h*w, 2560], processor batch of this row's prompt)."""
    b = proc(text=[prompt_t(text, mode)], images=[[img]], max_soft_tokens=280, pooling_kernel_size=3, return_tensors="pt").to(dev)
    w, h = token_grid(b["image_position_ids"][0], 3)
    T_ = vt(pixel_values=b["pixel_values"], pixel_position_ids=b["image_position_ids"]).last_hidden_state
    grid = T_.reshape(h, w, -1)
    rows = refiner_mod()(grid) if use_ref else grid.float()
    f = core.embed_vision(inputs_embeds=rows.reshape(1, h * w, -1).to(T_.dtype))[0]
    assert int((b["input_ids"][0] == img_tok).sum()) == h * w
    return f, b
ROW_BS = {"zt_p1120": args.bs_1120, "ctl_rep": args.bs_1120, "ctl_rand": args.bs_1120}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def score_of(kind, gold, pred):
    """InfographicVQA / DocVQA (and their train questions): ANLS; ChartQA: lmms-eval relaxed accuracy."""
    if kind in ("ChartQA", "chartqa"):
        return float(M.score("ChartQA", gold, pred)["score"])
    return float(anls(pred, gold))


@torch.no_grad()
def encode_pool6(pv, pos, Wp, Hp):
    """Stock encoder, 6x6 average pool, x sqrt(768) (encode_pool3 with k = 6; timing path of t1120pool6)."""
    pad = torch.zeros(pos.shape[:2], dtype=torch.bool, device=dev)
    hs = vt.encoder(inputs_embeds=vt.patch_embedder(pv, pos, pad), attention_mask=~pad, pixel_position_ids=pos).last_hidden_state
    return (hs.float().reshape(1, Hp // 6, 6, Wp // 6, 6, -1).mean((2, 4)).reshape(1, -1, hs.shape[-1]) * vt.pooler.root_hidden_size).to(hs.dtype)


def seq_ids(s, sizes):
    """Token inputs of one rendered string (image placeholders expanded to `sizes`), as text_fast does."""
    tb = tok([s.replace(IMG, BOI + IMG + EOI)], padding=True, return_tensors="pt")
    tb = {"input_ids": tb["input_ids"], "attention_mask": tb["attention_mask"],
          "mm_token_type_ids": torch.tensor(proc.create_mm_token_type_ids(tb["input_ids"]))}
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


class PoolK:
    """Context: the vision tower pools k x k (config.vision_config.pooling_kernel_size, src/merger/patch_gemma)."""

    def __init__(self, k):
        self.k = k

    def __enter__(self):
        if self.k != 3: set_pooling_kernel(model, self.k)

    def __exit__(self, *e):
        set_pooling_kernel(model, 3)


# ------------------------------------------------------------------ data: evaluation lists, cached image bytes
SAMPLES = json.load(open(args.samples))
meta["samples_sha256"] = sha(args.samples)
LIST = {s: SAMPLES["sets"][s]["j"] for s in SETS}
P1KEYS = json.load(open(os.path.join(ROOT, "outputs/results/paper_p1/image_keys.json")))["sets"]
os.makedirs(args.cache_dir, exist_ok=True)
_STORED = {}


def stored(ds):
    """P1 (InfographicVQA, DocVQA) / P3 (ChartQA) non-thinking rows by j."""
    if ds not in _STORED:
        p = "outputs/results/paper_p3/eval/preds.jsonl" if ds == "ChartQA" else "outputs/results/paper_p1/eval/preds.jsonl"
        _STORED[ds] = {r["j"]: r for r in jl(os.path.join(ROOT, p)) if r.get("ds") == ds and "j" in r}
    return _STORED[ds]


def st_score(r):
    return r["anls"] if "anls" in r else r["score"]


def load_set(ds):
    """Every listed question of `ds` (stream order) with its text, gold, image md5 and key; image bytes cached on disk."""
    idx = os.path.join(args.cache_dir, f"index_{ds}.json")
    if os.path.exists(idx):
        Qs = json.load(open(idx))
        if all(os.path.exists(os.path.join(args.cache_dir, q["md5"])) for q in Qs):
            return Qs
    path, name, split, rev, n_exp = DSPEC[ds]
    want = set(LIST[ds])
    s = load_dataset(path, name, split=split, streaming=True, revision=rev).cast_column("image", DImage(decode=False))
    Qs, n = [], 0
    keys = {r["j"]: r for r in P1KEYS[ds]["rows"]} if ds != "ChartQA" else None
    for j, ex in enumerate(s):
        n += 1
        if j not in want: continue
        b = ex["image"]["bytes"]
        md5 = hashlib.md5(b).hexdigest()
        cp = os.path.join(args.cache_dir, md5)
        if not os.path.exists(cp):
            open(cp + ".tmp", "wb").write(b); os.replace(cp + ".tmp", cp)
        if ds == "ChartQA":
            q = {"j": j, "qid": f"chartqa-test-{j}", "question": ex["question"], "text": M.doc_text("ChartQA", ex),
                 "gold": {"answer": ex["answer"], "type": ex["type"]}, "md5": md5, "key": md5}
            sr = stored(ds)[j]
            assert sr["qid"] == q["qid"] and sr["image_md5"] == md5 and sr["text"] == q["text"], f"ChartQA j={j} differs from P3"
        else:
            q = {"j": j, "qid": str(ex["questionId"]), "question": ex["question"], "text": ex["question"] + SUFFIX,
                 "gold": list(ex["answers"]), "md5": md5, "key": keys[j]["key"]}
            assert keys[j]["qid"] == q["qid"] and keys[j]["md5"] == md5, f"{ds} j={j} differs from P1's image_keys.json"
        Qs.append(q)
    assert n == n_exp, f"{ds}: stream has {n} rows, expected {n_exp}"
    assert [q["j"] for q in Qs] == sorted(want)
    json.dump(Qs, open(idx + ".tmp", "w")); os.replace(idx + ".tmp", idx)
    return Qs


def img_of(md5):
    return Image.open(io.BytesIO(open(os.path.join(args.cache_dir, md5), "rb").read())).convert("RGB")


def make_item(q, ds):
    return {**q, "ds": ds, "x": Q(img_of(q["md5"]), q["text"])}


# ------------------------------------------------------------------ stage 1 + 2 (non-thinking) and the 1120 first look
@torch.no_grad()
def stage12(x):
    """P1's single-prefill path at page 560 (step 1 + c1 zoom on a copy of the cache), with the layer-29 read-out kept
    as gate features. a1 / e1 / band / a2 are computed exactly as scripts/58 (eval mode) computes them."""
    page, pw, ph = x.page(560)
    ti = text_fast(x.q, [pw * ph])
    ro.on = hc.on = True
    try:
        out = run_fast(ti, page, TRIGGER, use_cache=True)
    finally:
        ro.on = hc.on = False
    h1 = hc.h
    lg = out.logits[0, -1]
    band = one_band(cell_row_scores(att_rows(ti, pw, ph), ph, x.ch), x.cw)
    s0, e0 = image_runs(ti["input_ids"][0], img_tok)[0]
    att1 = ro.att[0].float().mean(0)
    map1 = att1[s0:e0].reshape(ph, pw)
    cache = out.past_key_values
    c0 = copy.deepcopy(cache)
    a1, ids1 = greedy_from(cache, lg.view(1, 1, -1))
    S = x.band(*band)
    assert S.shape[0] == 2 * band[1] * (x.Wp // 3)
    sfx = cont_inputs(x.q, S.shape[0])
    L1 = ti["input_ids"].shape[1]
    ro.on = hc.on = True
    try:
        lz = chunk(sfx, S, cache=c0, use_cache=True, mode="fast").logits
    finally:
        ro.on = hc.on = False
    h2 = hc.h
    att2 = ro.att[0].float().mean(0)
    assert att2.shape[0] == L1 + sfx["input_ids"].shape[1], "band-turn read-out does not cover the cached prefix"
    b0, b1 = image_runs(sfx["input_ids"][0], img_tok)[0]
    map2 = att2[L1 + b0:L1 + b1].reshape(2 * band[1], x.Wp // 3)
    a2, ids2 = greedy_from(c0, lz)
    g1, g2 = signals(lg), signals(lz[0, -1])
    return {"a1": a1, "n_new1": len(ids1), "first_tok1": ids1[0], "e1": g1["entropy"], "maxp1": g1["maxp"], "margin1": g1["margin"],
            "band_start": band[0], "band_rows": band[1], "a2": a2, "n_new2": len(ids2), "first_tok2": ids2[0], "e2": g2["entropy"],
            "maxp2": g2["maxp"], "margin2": g2["margin"], "map1": G10.enc16(G10.map16(map1)), "map2": G10.enc16(G10.map16(map2)),
            "mass1": float(map1.sum()), "mass2_band": float(map2.sum()), "mass2_page": float(att2[s0:e0].sum()),
            "page_tokens": pw * ph, "band_tokens": int(S.shape[0]), "_h": (h1, h2)}


def put_h(r, store):
    """Moves stage12's H pair into the float16 store; the row keeps the record index and the file name."""
    h1, h2 = r.pop("_h")
    r["h_off"], r["h_file"] = store.add(h1, h2), os.path.basename(store.path)
    return r


@torch.no_grad()
def fl1120(x):
    """P1's step 1 at 1120 (non-thinking stock prompt): first-token signals (B2's gate) and the 1120 band (zt_p1120, P7)."""
    _, lg, band, _ = step1(x, 1120)
    g = signals(lg)
    return {"e1120": g["entropy"], "maxp1120": g["maxp"], "margin1120": g["margin"], "first_tok1120": int(lg.argmax()),
            "band1120": [band[0], band[1]]}


# ------------------------------------------------------------------ thinking rows (batched generate; scripts/82)
def pad_left(rows):
    L = max(r["input_ids"].shape[1] for r in rows)
    out = {}
    for k, v in (("input_ids", tok.pad_token_id), ("attention_mask", 0), ("mm_token_type_ids", 0)):
        out[k] = torch.cat([torch.cat([torch.full((1, L - r[k].shape[1]), v, dtype=r[k].dtype, device=r[k].device), r[k]], 1) for r in rows]).to(dev)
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


def inject_seq(it, row):
    path, mode, kind, B, k = ROWDEF[row]
    page, pw, ph = it["x"].page(B)
    sizes, f = [pw * ph], [page]
    if kind == "zoom":
        S = it["x"].band(*it["band"])
        sizes.append(S.shape[0]); f.append(S)
        s = conv_t(it["text"], mode)
    elif kind == "rep":
        s = rep_t(it["text"], mode)
    else:
        s = prompt_t(it["text"], mode)
    return seq_ids(s, sizes), s, f, {"page_tokens": sizes[0], "band_tokens": sizes[1] if kind == "zoom" else 0}


@torch.no_grad()
def gen(items, row):
    path, mode, kind, B, k = ROWDEF[row]
    with PoolK(k):
        if path == "proc":                                   # P0's generate (scripts/60 L141-159)
            ps = [prompt_t(it["text"], mode) for it in items]
            b = proc(text=ps, images=[[it["x"].img] for it in items], max_soft_tokens=B, pooling_kernel_size=k,
                     padding=True, return_tensors="pt").to(dev)
            kw, feats = dict(b), None
            tinfo = [{"page_tokens": int((b["input_ids"][i] == img_tok).sum())} for i in range(len(items))]
        elif path == "refiner":
            seqs, feats, ps, tinfo = [], [], [], []
            for it in items:
                f, bi = refiner_feats(it["x"].img, it["text"], mode, kind == "ref")
                mm_ = bi["mm_token_type_ids"] if "mm_token_type_ids" in bi else torch.tensor(proc.create_mm_token_type_ids(bi["input_ids"].cpu()), device=dev)
                seqs.append({"input_ids": bi["input_ids"], "attention_mask": bi["attention_mask"], "mm_token_type_ids": mm_})
                feats.append(f); ps.append(prompt_t(it["text"], mode))
                tinfo.append({"page_tokens": int(f.shape[0])})
            kw = pad_left(seqs)
            kw["pixel_values"], kw["image_position_ids"] = TRIGGER
        else:
            seqs, feats, ps, tinfo = [], [], [], []
            for it in items:
                ti, s, f, inf = inject_seq(it, row)
                seqs.append(ti); feats += f; ps.append(s); tinfo.append(inf)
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
    """gen with OOM fallback (halve the batch; retry outside the except block, as scripts/82)."""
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


def prepare(items, row):
    """Bands of the page-1120 inject rows: zt_p1120 = the 1120 first-look band (P7); ctl_rand = a random start with the same
    height (seeded by set and j); ctl_rep has no band."""
    kind = ROWDEF[row][2]
    for it in items:
        if kind != "zoom" or it.get("band") is not None and row == "zt_p1120":
            continue
        if "fl" not in it:
            it["fl"] = fl1120(it["x"])
        s, k = it["fl"]["band1120"]
        if row == "zt_p1120":
            it["band"] = (s, k)
        else:
            rng = random.Random(f"ctl_rand-{it['ds']}-{it['j']}")
            it["band"] = (rng.randint(0, it["x"].ch - k), k)


def record(it, row, r, info, kind):
    golds = it["gold"]
    sc = score_of(kind, golds, r["answer"]) if r["finished_thinking"] else 0.0
    rec = {"ds": it.get("ds"), "src": it.get("src"), "k": it.get("k"), "j": it.get("j"), "qid": it.get("qid"), "row": row,
           "mode": ROWDEF[row][1], "question": it.get("question"), "gold": golds, "raw": r["raw"], "answer": r["answer"], "score": sc,
           "score_if_parsed": score_of(kind, golds, r["answer"]), "n_gen": r["n_gen"], "think_tokens": r["think_tokens"],
           "answer_tokens": r["answer_tokens"], "think_opened": r["think_opened"], "finished_thinking": r["finished_thinking"],
           "hit_cap": r["hit_cap"], "eos": r["eos"], "prompt_tokens": r["prompt_tokens"], **info, "time_s": info["batch_wall_s"] / info["batch_size"]}
    for k_ in ("page_tokens", "band_tokens", "thinking_text_len"):
        if k_ in r: rec[k_] = r[k_]
    if it.get("band") is not None and ROWDEF[row][2] == "zoom":
        rec.update(band_start=it["band"][0], band_rows=it["band"][1])
    if "fl" in it:
        rec["fl1120"] = it["fl"]
    return rec


def run_batches(items, row, fout, kind, agg, t0, sort_key=None):
    b = ROW_BS.get(row, args.bs)
    for i in range(0, len(items), b):
        part = items[i:i + b]
        prepare(part, row)
        for it, (r, info) in zip(part, gen_safe(part, row)):
            rec = record(it, row, r, info, kind if kind else it["ds"])
            if sort_key is not None: rec["sort_key"] = sort_key(it)
            fout.write(json.dumps(rec) + "\n")
            a = agg.setdefault(row, {"n": 0, "score": 0.0, "t": 0.0, "unf": 0, "tok": 0, "nothink": 0})
            a["n"] += 1; a["score"] += rec["score"]; a["t"] += rec["time_s"]; a["unf"] += int(not rec["finished_thinking"])
            a["tok"] += rec["n_gen"]; a["nothink"] += int(not rec["think_opened"])
        fout.flush()
        for it in part:
            it.pop("x", None)
        print(f"[{time.time() - t0:.0f}s] peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB | " + "; ".join(
            f"{w}: n={a['n']} score {a['score'] / a['n']:.3f} {a['t'] / a['n']:.2f} s/q {a['tok'] / a['n']:.0f} tok unf {a['unf']} nothink {a['nothink']}"
            for w, a in agg.items()), flush=True)


def sort_key_of(ds):
    """Batch order (rows of a batch end at similar steps): InfographicVQA = P0's stored thinking length (mean n_gen of t280 /
    t1120, as P7); DocVQA / ChartQA = the stored non-thinking stock-1120 first-token entropy (F37: thinking length tracks it)."""
    if ds == "InfographicVQA":
        P0T = {(r["j"], r["budget"]): r for r in jl(os.path.join(ROOT, "outputs/results/paper_p0_thinking/eval/preds.jsonl"))
               if r.get("ds") == ds and r.get("mode") == "t"}
        return lambda it: 0.5 * (P0T[(it["j"], 280)]["n_gen"] + P0T[(it["j"], 1120)]["n_gen"])
    S = stored(ds)
    return lambda it: S[it["j"]]["rows"]["stock1120_skip"]["entropy"]


def p7_rows():
    return {(r["j"], r["row"]): r for r in jl(os.path.join(ROOT, "outputs/results/paper_p7_lookthink/eval/preds.jsonl")) if "row" in r}


def done_eval_keys():
    d = set()
    ed = os.path.join(args.out, "eval")
    if os.path.isdir(ed):
        for f in os.listdir(ed):
            if f.startswith("preds_") and f.endswith(".jsonl"):
                d |= {(r["ds"], r["j"], r["row"]) for r in jl(os.path.join(ed, f)) if "row" in r}
    return d


# ------------------------------------------------------------------ fitting set (train splits only)
def strip_dot(a):
    """The Cauldron answers end with a period ("13.", "Yes."); one trailing period is removed for scoring."""
    return a[:-1].strip() if a.endswith(".") and len(a) > 1 else a


def fit_items():
    fdir = os.path.join(args.out, "fit")
    os.makedirs(fdir, exist_ok=True)
    ip = os.path.join(fdir, "items.jsonl")
    if os.path.exists(ip):
        its = jl(ip)
        if len(its) == 3 * args.n_fit and all(os.path.exists(os.path.join(args.cache_dir, i["md5"])) for i in its):
            return its
    dhash = import_module("06_eval_hashes").dhash
    eh = json.load(open(os.path.join(ROOT, "outputs/results/smoke_armA/data/eval_hashes.json")))
    for spec, n in (("lmms-lab/DocVQA:InfographicVQA:validation", 2801), ("lmms-lab/DocVQA:DocVQA:validation", 5349)):
        assert eh["report"][spec]["questions"] == n
    ev_iv = set(eh["hashes"])
    # ChartQA test: dHash of every image (all 2,500 questions)
    cp = os.path.join(fdir, "chartqa_test_dhash.json")
    if not os.path.exists(cp):
        path, name, split, rev, n_exp = DSPEC["ChartQA"]
        hs, seen_md5, n = {}, set(), 0
        for ex in load_dataset(path, name, split=split, streaming=True, revision=rev).cast_column("image", DImage(decode=False)):
            n += 1
            b = ex["image"]["bytes"]; m5 = hashlib.md5(b).hexdigest()
            if m5 in seen_md5: continue
            seen_md5.add(m5)
            hs[m5] = dhash(Image.open(io.BytesIO(b)).convert("RGB"))
        assert n == n_exp
        json.dump({"questions": n, "images_md5": len(hs), "dhash": hs}, open(cp, "w"))
    ct = json.load(open(cp))
    ev_c = set(ct["dhash"].values())
    eval_all = ev_iv | ev_c
    eval_md5 = {r["md5"] for s in ("InfographicVQA", "DocVQA") for r in P1KEYS[s]["rows"]} | set(ct["dhash"])
    P1C = {(r["src"], r["k"]): r for r in jl(os.path.join(ROOT, "outputs/results/paper_p1/calib/rows.jsonl")) if "src" in r}
    rep = {"eval_hashes": {"InfographicVQA+DocVQA validation (stored, scripts/06)": len(ev_iv), "ChartQA test (computed)": len(ev_c),
                           "union": len(eval_all)}, "hash": "dHash 256-bit (scripts/06_eval_hashes.py); md5 of the image bytes checked as well",
           "source": "HuggingFaceM4/the_cauldron train, streaming shuffle(seed=0, buffer_size=1000), random.Random(0) per source, one QA per image (P1 calib procedure); further QAs of the same images (random.Random(pass - 1)) only when a source has fewer usable images than n_fit",
           "per_source": {}}
    items = []
    try:
        from datasets import List as DList
    except ImportError:
        from datasets import Sequence as DList

    def stream_src(src, st):
        """(ex, img, bytes, dhash) over the shuffled train stream, single-image rows only (P1's calib order)."""
        d = load_dataset("HuggingFaceM4/the_cauldron", src, split="train", streaming=True)
        raw = True
        try:
            d = d.cast_column("images", DList(DImage(decode=False)))
        except Exception as e:                                    # fall back: decoded images, stored losslessly as PNG
            print(f"cast to raw bytes failed ({e}); storing PNG", flush=True); raw = False
        for ex in d.shuffle(seed=0, buffer_size=1000):
            if st is not None: st["scanned"] += 1
            ims = ex["images"]
            if len(ims) != 1:
                if st is not None: st["multi_image"] += 1
                continue
            if raw:
                bb = ims[0]["bytes"]; img = Image.open(io.BytesIO(bb)).convert("RGB")
            else:
                img = ims[0].convert("RGB"); buf = io.BytesIO(); img.save(buf, format="PNG", compress_level=1); bb = buf.getvalue()
            yield ex, img, bb, dhash(img)

    def parse_qa(qa):
        q = qa["user"].strip()
        q = q.rsplit("\n", 1)[0].strip() if "\n" in q else q
        return q, qa["assistant"].strip()

    for src in ("infographic_vqa", "docvqa", "chartqa"):
        rng = random.Random(0)
        st = {"scanned": 0, "dup_eval": 0, "dup_eval_chartqa_test": 0, "dup_within": 0, "multi_image": 0, "bad": 0, "kept": 0,
              "images": 0, "extra_qa_passes": 0, "equal_to_p1_calib": 0, "differs_from_p1_calib": 0}
        seen, used, order = set(), {}, []

        def keep(src, k, q, a, h, bb, img, qi, pas):
            md5 = hashlib.md5(bb).hexdigest()
            cpath = os.path.join(args.cache_dir, md5)
            if not os.path.exists(cpath):
                open(cpath + ".tmp", "wb").write(bb); os.replace(cpath + ".tmp", cpath)
            g = strip_dot(a)
            items.append({"src": src, "k": k, "question": q, "answer_raw": a, "img_id": h, "qa_index": qi, "qa_pass": pas,
                          "text": M.doc_text("ChartQA", {"question": q}) if src == "chartqa" else q + SUFFIX,
                          "gold": {"answer": g, "type": "train"} if src == "chartqa" else [g], "dhash": h, "md5": md5, "size": list(img.size)})

        # pass 1: P1's procedure (one QA per image)
        for ex, img, bb, h in stream_src(src, st):
            if st["kept"] >= args.n_fit: break
            if h in eval_all:
                st["dup_eval"] += 1; st["dup_eval_chartqa_test"] += int(h in ev_c); continue
            if h in seen: st["dup_within"] += 1; continue
            qa = rng.choice(ex["texts"])
            q, a = parse_qa(qa)
            if not q: st["bad"] += 1; continue
            seen.add(h)
            k = st["kept"]; st["kept"] += 1
            used[h] = {ex["texts"].index(qa)}; order.append(h)
            p1 = P1C.get((src, k))
            if src != "chartqa" and k < 1000:
                eq = bool(p1 and p1["dhash"] == h and p1["question"] == q and p1["answer"] == a)
                st["equal_to_p1_calib"] += int(eq); st["differs_from_p1_calib"] += int(not eq)
            keep(src, k, q, a, h, bb, img, min(used[h]), 1)
        st["images"] = len(order)
        # passes 2, 3, ...: only when the source has fewer usable images than n_fit (The Cauldron infographic_vqa: 2,118 rows):
        # the same images in the same stream order, one further unused QA each (random.Random(pass - 1)), until n_fit
        pas = 1
        while st["kept"] < args.n_fit and pas < 10:
            pas += 1; st["extra_qa_passes"] += 1
            r2, before, seen2 = random.Random(pas - 1), st["kept"], set()
            for ex, img, bb, h in stream_src(src, None):
                if st["kept"] >= args.n_fit: break
                if h not in used or h in seen2: continue
                seen2.add(h)
                free = [i for i in range(len(ex["texts"])) if i not in used[h] and parse_qa(ex["texts"][i])[0]]
                if not free: continue
                qi = r2.choice(free); used[h].add(qi)
                q, a = parse_qa(ex["texts"][qi])
                k = st["kept"]; st["kept"] += 1
                keep(src, k, q, a, h, bb, img, qi, pas)
            if st["kept"] == before: break
        rep["per_source"][src] = st
        print(src, st, flush=True)
    ov = {"dhash_in_eval": sum(i["dhash"] in eval_all for i in items), "md5_in_eval": sum(i["md5"] in eval_md5 for i in items)}
    rep["final_overlap_with_evaluation_images"] = ov
    rep["n_items"] = len(items)
    json.dump(rep, open(os.path.join(fdir, "dedup_report.json"), "w"), indent=1)
    assert ov["dhash_in_eval"] == 0 and ov["md5_in_eval"] == 0, "fitting set overlaps an evaluation image"
    assert len(items) == 3 * args.n_fit
    with open(ip + ".tmp", "w") as f:
        for i in items: f.write(json.dumps(i) + "\n")
    os.replace(ip + ".tmp", ip)
    return items


# ======================================================================================= timing functions (batch 1)
def T():
    torch.cuda.synchronize(); return time.perf_counter()


@torch.no_grad()
def decode_loop(cache, logits, cap):
    """greedy_from with a cap: EOS or `cap` tokens; the first token is the argmax of `logits`."""
    ids, t = [], int(logits[0, -1].argmax())
    while True:
        ids.append(t)
        if t in EOS or len(ids) >= cap:
            break
        o = model(input_ids=torch.tensor([[t]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
        t = int(o.logits[0, -1].argmax())
    return ids


@torch.no_grad()
def t_stock(it, B):
    """Non-thinking stock skip path (P1 t_mt step 1 without the read-out) to the LAST answer token."""
    img, q = it["img"], it["text"]
    t0 = T()
    ppv, ppos, pWp, pHp = page_pixels(img, B)
    ti = text_fast(q, [(pWp // 3) * (pHp // 3)])
    t1 = T()
    page = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
    t2 = T()
    out = run_fast(ti, page, TRIGGER, use_cache=True)
    lg = out.logits[0, -1]
    t3 = T()
    ids = decode_loop(out.past_key_values, lg.view(1, 1, -1), args.max_new)
    t4 = T()
    return ({"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "ft": t3 - t0, "dec": t4 - t3, "total": t4 - t0},
            {"n_new": len(ids), "answer": proc.decode(ids, skip_special_tokens=True).strip(), "entropy": signals(lg)["entropy"]})


class GateRT:
    """The gate arms on the GPU for the timing of their own cost (seed-0 weights from the gate file, or random init in the
    smoke); each arm's time = decode a1 / a2 strings + scalars + maps (if used) + H standardisation (if used) + forward."""

    def __init__(self, gdir):
        self.arms = {}
        if gdir:
            from safetensors.torch import load_file
            g = json.load(open(os.path.join(gdir, "gate.json")))
            self.g = g
            self.mean = torch.tensor(g["scaler"]["mean"], device=dev); self.std = torch.tensor(g["scaler"]["std"], device=dev)
            hs = load_file(os.path.join(gdir, g["scaler_h"]["file"]))
            self.hmean, self.hstd = hs["mean"].to(dev), hs["std"].to(dev)
            for arm, a in g["arms"].items():
                m = G10.ARMS[arm]().to(dev).eval()
                m.load_state_dict(load_file(os.path.join(gdir, a["seeds"]["0"]["file"])))
                self.arms[arm] = m
        else:
            self.g = None
            self.mean, self.std = torch.zeros(7, device=dev), torch.ones(7, device=dev)
            self.hmean, self.hstd = torch.zeros(2, HDIM, device=dev), torch.ones(2, HDIM, device=dev)
            for arm, c in G10.ARMS.items():
                torch.manual_seed(0); self.arms[arm] = c().to(dev).eval()

    @torch.no_grad()
    def time_all(self, map1, map2, ids1, ids2, g1, g2, h1, h2):
        res, p = {}, None
        for arm, m in self.arms.items():
            t0 = T()
            a1 = proc.decode(ids1, skip_special_tokens=True).strip(); a2 = proc.decode(ids2, skip_special_tokens=True).strip()
            s = torch.tensor([[g1["entropy"], g2["entropy"], g1["maxp"], g2["maxp"], g1["margin"], g2["margin"], float(a1 == a2)]], device=dev)
            s = (s - self.mean) / self.std
            mm = G10.map_input(torch.stack([G10.map16(map1), G10.map16(map2)])[None]) if G10.USES_MAPS[arm] else None
            hh = ((torch.stack([h1, h2]).to(torch.float16).float() - self.hmean) / self.hstd)[None] if G10.USES_H[arm] else None
            p = float(torch.sigmoid(m(s, mm, hh))[0])
            res[arm] = T() - t0
        return res, p


@torch.no_grad()
def t_casc(it, gates):
    """Cascade components at page 560: stage 1 (read-out on) to the first token; a1 decoded on the cache (a copy of the cache
    is taken outside the timed regions: a deployed system would branch it); stage 2 (band, c1 continuation, read-out on)
    on the copy to its first token; a2 decoded; the trained gates' own time (map extraction + forward)."""
    img, q = it["img"], it["text"]
    t0 = T()
    ppv, ppos, pWp, pHp = page_pixels(img, 560)
    pw, ph = pWp // 3, pHp // 3
    ti1 = text_fast(q, [pw * ph])
    page = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
    ro.on = hc.on = True
    try:
        out = run_fast(ti1, page, TRIGGER, use_cache=True)
    finally:
        ro.on = hc.on = False
    lg = out.logits[0, -1]
    g1 = signals(lg)
    att1, h1 = ro.att, hc.h
    t1 = T()
    c0 = copy.deepcopy(out.past_key_values)
    t2 = T()
    ids1 = decode_loop(out.past_key_values, lg.view(1, 1, -1), args.max_new)
    t3 = T()
    Wt, Ht = aligned_size(img)
    Wp, cw, ch = Wt // 16, Wt // 96, Ht // 96
    s, k = one_band(cell_row_scores(att_rows(ti1, pw, ph), ph, ch), cw)
    bpv, bpos = band_crop(img, Wt, Ht, s, k)
    sfx = cont_inputs(q, 2 * k * (Wp // 3))
    S = proj(encode_pool3(bpv, bpos, Wp, 6 * k))[0]
    ro.on = hc.on = True
    try:
        lz = chunk(sfx, S, cache=c0, use_cache=True, mode="fast").logits
    finally:
        ro.on = hc.on = False
    g2 = signals(lz[0, -1])
    att2, h2 = ro.att, hc.h
    t4 = T()
    ids2 = decode_loop(c0, lz, args.max_new)
    t5 = T()
    s0, e0 = image_runs(ti1["input_ids"][0], img_tok)[0]
    L1 = ti1["input_ids"].shape[1]
    b0, b1 = image_runs(sfx["input_ids"][0], img_tok)[0]
    map1 = att1[0].float().mean(0)[s0:e0].reshape(ph, pw)
    map2 = att2[0].float().mean(0)[L1 + b0:L1 + b1].reshape(2 * k, Wp // 3)
    gt, _ = gates.time_all(map1, map2, ids1, ids2, g1, g2, h1, h2)
    return ({"s1_ft": t1 - t0, "a1_dec": t3 - t2, "s2_ft": t4 - t3, "a2_dec": t5 - t4, **{f"gate_{a}": v for a, v in gt.items()}},
            {"e1": g1["entropy"], "e2": g2["entropy"], "band": [s, k], "a1": proc.decode(ids1, skip_special_tokens=True).strip(),
             "a2": proc.decode(ids2, skip_special_tokens=True).strip(), "n_new1": len(ids1), "n_new2": len(ids2)})


@torch.no_grad()
def t_think(it, row):
    """Thinking row at batch 1, PIL image -> last answer token (fast prefill, then the greedy loop, 2,048-token cap)."""
    img, text = it["img"], it["text"]
    fl = 0.0
    t0 = T()
    if row == "t1120pool6":
        b = proc.image_processor(images=[img], max_soft_tokens=280, pooling_kernel_size=6, return_tensors="pt")
        w, h = token_grid(b["image_position_ids"][0], 6)
        n = 36 * w * h
        pv, pos = b["pixel_values"][:, :n].to(dev), b["image_position_ids"][:, :n].to(dev)
        s = prompt_t(text, "t"); ti = seq_ids(s, [w * h])
        t1 = T()
        feats = proj(encode_pool6(pv, pos, 6 * w, 6 * h))[0]
        t2 = T()
    elif row in ("t280", "t560", "t1120"):
        ppv, ppos, pWp, pHp = page_pixels(img, int(row[1:]))
        s = prompt_t(text, "t"); ti = seq_ids(s, [(pWp // 3) * (pHp // 3)])
        t1 = T()
        feats = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
        t2 = T()
    else:                                                         # zt_p1120: 1120 first look (band) + band + c1 with thinking
        ppv, ppos, pWp, pHp = page_pixels(img, 1120)
        pw, ph = pWp // 3, pHp // 3
        ti0 = text_fast(text, [pw * ph])
        t1 = T()
        page = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
        ta = T()
        ro.on = True
        try:
            run_fast(ti0, page, TRIGGER, use_cache=False)
        finally:
            ro.on = False
        Wt, Ht = aligned_size(img)
        Wp, cw, ch = Wt // 16, Wt // 96, Ht // 96
        sb, kb = one_band(cell_row_scores(att_rows(ti0, pw, ph), ph, ch), cw)
        tb_ = T(); fl = tb_ - ta
        bpv, bpos = band_crop(img, Wt, Ht, sb, kb)
        S = proj(encode_pool3(bpv, bpos, Wp, 6 * kb))[0]
        s = conv_t(text, "t"); ti = seq_ids(s, [pw * ph, S.shape[0]])
        feats = torch.cat([page, S], 0)
        t2 = T()
    out = run_fast(ti, feats, TRIGGER, use_cache=True)
    lg = out.logits[0, -1]
    t3 = T()
    ids = decode_loop(out.past_key_values, lg.view(1, 1, -1), args.max_new_t)
    t4 = T()
    r = parse_row(ids, "t", s)
    return ({"pre": t1 - t0, "vision": t2 - t1 - fl, "first_look": fl, "prefill": t3 - t2, "ft": t3 - t0, "dec": t4 - t3, "total": t4 - t0},
            {"n_gen": r["n_gen"], "think_tokens": r["think_tokens"], "think_opened": r["think_opened"], "finished": r["finished_thinking"],
             "hit_cap": r["hit_cap"], "answer": r["answer"], "prompt_tokens": int(ti["input_ids"].shape[1]),
             "ms_per_decoded_token": 1000 * (t4 - t3) / max(1, len(ids) - 1)})


@torch.no_grad()
def t_real(it, T1, T2):
    """lbt50 with G-ent executed for real: stage 1; stop if e1 <= T1; stage 2; stop if e2 <= T2; else zt_p1120 (t_think)."""
    img, q = it["img"], it["text"]
    t0 = T()
    ppv, ppos, pWp, pHp = page_pixels(img, 560)
    pw, ph = pWp // 3, pHp // 3
    ti1 = text_fast(q, [pw * ph])
    page = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
    ro.on = True
    try:
        out = run_fast(ti1, page, TRIGGER, use_cache=True)
    finally:
        ro.on = False
    lg = out.logits[0, -1]
    e1 = signals(lg)["entropy"]
    if e1 <= T1:
        decode_loop(out.past_key_values, lg.view(1, 1, -1), args.max_new)
        return T() - t0, 1
    Wt, Ht = aligned_size(img)
    Wp, cw, ch = Wt // 16, Wt // 96, Ht // 96
    s, k = one_band(cell_row_scores(att_rows(ti1, pw, ph), ph, ch), cw)
    bpv, bpos = band_crop(img, Wt, Ht, s, k)
    sfx = cont_inputs(q, 2 * k * (Wp // 3))
    S = proj(encode_pool3(bpv, bpos, Wp, 6 * k))[0]
    lz = chunk(sfx, S, cache=out.past_key_values, use_cache=True, mode="fast").logits
    if signals(lz[0, -1])["entropy"] <= T2:
        decode_loop(out.past_key_values, lz, args.max_new)
        return T() - t0, 2
    t1 = T()
    ms, _ = t_think(it, "zt_p1120")
    return t1 - t0 + ms["total"], 3


def timing(path, sets, n, gdir, reps):
    gates = GateRT(gdir)
    real = None
    if gates.g is not None:
        real = (gates.g["T1"], gates.g["gent"]["lbt50"])
        meta["gate_sha256"] = sha(os.path.join(gdir, "gate.json"))
    meta["timing_real_lbt50"] = real
    done = {(r["ds"], r["j"]) for r in jl(path) if r.get("setting") == "END"}
    fout = open(path, "a")
    fout.write(json.dumps({"meta": meta}) + "\n"); fout.flush()
    NT = [("stock280", lambda it: t_stock(it, 280)), ("stock560", lambda it: t_stock(it, 560)), ("stock1120", lambda it: t_stock(it, 1120)),
          ("casc", lambda it: t_casc(it, gates))]
    TH = ["t280", "t560", "t1120", "t1120pool6", "zt_p1120"]

    def run_all(it, write):
        for name, fn in NT:
            runs = [fn(it) for _ in range(reps)]
            ms = {k_: statistics.median(r[0][k_] for r in runs) * 1000 for k_ in runs[0][0]}
            if write: fout.write(json.dumps({"ds": it["ds"], "j": it["j"], "qid": it["qid"], "setting": name, "ms": ms, **runs[0][1]}) + "\n")
        for row in TH:
            ms, info = t_think(it, row)
            if write: fout.write(json.dumps({"ds": it["ds"], "j": it["j"], "qid": it["qid"], "setting": row, "ms": {k_: v * 1000 for k_, v in ms.items()}, **info}) + "\n")
        if real is not None:
            tt, stg = t_real(it, *real)
            if write: fout.write(json.dumps({"ds": it["ds"], "j": it["j"], "qid": it["qid"], "setting": "real_lbt50_gent", "ms": {"total": 1000 * tt}, "stage": stg}) + "\n")
        if write:
            fout.write(json.dumps({"ds": it["ds"], "j": it["j"], "qid": it["qid"], "setting": "END"}) + "\n"); fout.flush()

    t_start, k_done, warmed = time.time(), 0, False
    for ds in sets:
        Qs = {q["j"]: q for q in load_set(ds)}
        for j in SAMPLES["sets"][ds]["timing"][:n]:
            if (ds, j) in done: continue
            it = {**Qs[j], "ds": ds, "img": img_of(Qs[j]["md5"])}
            if not warmed:                                      # warm-up: the first --warmup pending questions, all settings, not written
                wl = [j2 for j2 in SAMPLES["sets"][ds]["timing"][:n] if (ds, j2) not in done][:args.warmup]
                for j2 in wl:
                    run_all({**Qs[j2], "ds": ds, "img": img_of(Qs[j2]["md5"])}, False)
                warmed = True
                print(f"warm-up done on {len(wl)} questions", flush=True)
            run_all(it, True)
            k_done += 1
            print(f"timed {ds} j={j} ({k_done}), {time.time() - t_start:.0f}s", flush=True)
    fout.close()


# ======================================================================================= modes
def write_meta(f):
    f.write(json.dumps({"meta": meta}) + "\n"); f.flush()


if args.mode == "selftest":
    od = os.path.join(args.out, f"selftest_{args.tag}")
    os.makedirs(od, exist_ok=True)
    out = open(os.path.join(od, "selftest.jsonl"), "w")
    write_meta(out)
    summ = {"gpu": meta["gpu"], "sets": {}}
    strict = "Server Edition" in meta["gpu"]
    summ["strict_nonthinking_gates"] = strict
    for ds in SETS:
        Qs = load_set(ds)[:50]
        S = stored(ds)
        c = {"n": len(Qs), "a1_eq": 0, "e1_eq": 0, "band_eq": 0, "a2_eq": 0, "a280_eq": 0, "e280_eq": 0, "a1120_eq": 0, "e1120_eq": 0,
             "tokens_zt_eq": 0, "max_d_e1": 0.0, "map1_sum_ok": 0}
        for q in Qs:
            it = make_item(q, ds); x = it["x"]
            r = stage12(x)
            h1, h2 = r.pop("_h")
            c["h_ok"] = c.get("h_ok", 0) + int(h1.shape == (HDIM,) and h2.shape == (HDIM,) and bool(torch.isfinite(h1).all() and torch.isfinite(h2).all())
                                               and not torch.equal(h1, h2))
            st = S[q["j"]]["rows"]
            c["a1_eq"] += r["a1"] == st["stock560_skip"]["pred"]; c["e1_eq"] += r["e1"] == st["stock560_skip"]["entropy"]
            c["max_d_e1"] = max(c["max_d_e1"], abs(r["e1"] - st["stock560_skip"]["entropy"]))
            c["band_eq"] += [r["band_start"], r["band_rows"]] == [st["stock560_skip"]["band_start"], st["stock560_skip"]["band_rows"]]
            c["a2_eq"] += r["a2"] == st["mt_p560"]["pred"]
            c["map1_sum_ok"] += abs(float(G10.dec16(r["map1"]).sum()) - 1) < 1e-2
            for B in (280, 1120):
                cache, lg, band, ti = step1(x, B)
                p, ids = greedy_from(cache, lg.view(1, 1, -1))
                c[f"a{B}_eq"] += p == st[f"stock{B}_skip"]["pred"]; c[f"e{B}_eq"] += signals(lg)["entropy"] == st[f"stock{B}_skip"]["entropy"]
            # zt token sequence == P1's c1 tokens with the thinking system turn in front
            pg = x.page(1120); nP = pg[1] * pg[2]; nB = x.n_band()
            p1 = text_fast(x.q, [nP])["input_ids"][0].tolist() + cont_inputs(x.q, nB)["input_ids"][0].tolist()
            nn = seq_ids(conv_t(x.q, "n"), [nP, nB])["input_ids"][0].tolist()
            tt = seq_ids(conv_t(x.q, "t"), [nP, nB])["input_ids"][0].tolist()
            d_ = len(tt) - len(nn)
            c["tokens_zt_eq"] += (nn == p1 and d_ > 0 and tt[0] == nn[0] and tt[d_ + 1:] == nn[1:] and tok.decode(tt[:d_ + 1]) == SYS_PREFIX)
            out.write(json.dumps({"check": "stage12", "ds": ds, "j": q["j"], **{k_: v for k_, v in r.items() if not k_.startswith("map")},
                                  "stored_a1": st["stock560_skip"]["pred"], "stored_e1": st["stock560_skip"]["entropy"], "stored_a2": st["mt_p560"]["pred"]}) + "\n")
        summ["sets"][ds] = c
        print(f"[selftest] {ds} {json.dumps(c)}", flush=True)
    # thinking: t1120 on the first 20 InfographicVQA questions, P0's path and the inject path (one batch each, as P7)
    P0T = {(r["j"], r["budget"]): r for r in jl(os.path.join(ROOT, "outputs/results/paper_p0_thinking/eval/preds.jsonl"))
           if r.get("ds") == "InfographicVQA" and r.get("mode") == "t"}
    QI = load_set("InfographicVQA")
    T20 = [make_item(q, "InfographicVQA") for q in QI[:20]]
    for row in ("t1120", "t1120_inj"):
        rr = gen_safe(T20, row)
        eq = sum(r["answer"] == P0T[(it["j"], 1120)]["answer"] for it, (r, _) in zip(T20, rr))
        raweq = sum(r["raw"] == P0T[(it["j"], 1120)]["raw"] for it, (r, _) in zip(T20, rr))
        summ[f"{row}_eq_p0_t1120"], summ[f"{row}_raw_eq_p0_t1120"] = eq, raweq
        for it, (r, info) in zip(T20, rr):
            out.write(json.dumps({"check": row, "j": it["j"], "answer": r["answer"], "p0_answer": P0T[(it["j"], 1120)]["answer"], "n_gen": r["n_gen"]}) + "\n")
        print(f"[selftest] {row} == P0 t1120: {eq} / 20 (raw {raweq})", flush=True)
    # stored thinking rows, reported: P0 t280 on the first 50; P7 zt_p1120 on the first 50; P7 t560 on 50 of its 384
    P7 = p7_rows()
    I50 = [make_item(q, "InfographicVQA") for q in QI[:50]]
    for row, ref in (("t280", lambda j: P0T[(j, 280)]), ("zt_p1120", lambda j: P7[(j, "zt_p1120")])):
        rr = []
        b = ROW_BS.get(row, args.bs)
        for i in range(0, 50, b):
            prepare(I50[i:i + b], row); rr += gen_safe(I50[i:i + b], row)
        summ[f"{row}_eq_stored"] = sum(r["answer"] == ref(it["j"])["answer"] for it, (r, _) in zip(I50, rr))
        summ[f"{row}_raw_eq_stored"] = sum(r["raw"] == ref(it["j"])["raw"] for it, (r, _) in zip(I50, rr))
        if row == "zt_p1120":
            summ["band1120_eq_p7"] = sum(list(it["band"]) == [P7[(it["j"], "zt_p1120")]["band_start"], P7[(it["j"], "zt_p1120")]["band_rows"]] for it in I50)
            summ["e1120_eq_p7"] = sum(it["fl"]["e1120"] == P7[(it["j"], "zt_p1120")]["first_look_1120"]["entropy"] for it in I50)
        print(f"[selftest] {row} == stored: answers {summ[f'{row}_eq_stored']} / 50, raw {summ[f'{row}_raw_eq_stored']} / 50", flush=True)
    j560 = sorted(j for (j, w) in P7 if w == "t560")[:50]
    QIj = {q["j"]: q for q in QI}
    I560 = [make_item(QIj[j], "InfographicVQA") for j in j560]
    rr = gen_safe(I560, "t560")
    summ["t560_eq_p7"] = sum(r["answer"] == P7[(it["j"], "t560")]["answer"] for it, (r, _) in zip(I560, rr))
    print(f"[selftest] t560 == P7 stored: {summ['t560_eq_p7']} / {len(I560)}", flush=True)
    # pool6: thinking-off rows on 20 (token count, sanity score) and the feature paths (stock tower k=6 vs encode_pool6)
    rr = gen_safe(I50[:20], "n_pool6")
    summ["pool6_tokens"] = [r["page_tokens"] for r, _ in rr]
    summ["pool6_nothink_anls20"] = float(np.mean([score_of("InfographicVQA", it["gold"], r["answer"]) for it, (r, _) in zip(I50[:20], rr)]))
    summ["stock1120_nothink_anls20_stored"] = float(np.mean([stored("InfographicVQA")[it["j"]]["rows"]["stock1120_skip"]["anls"] for it in I50[:20]]))
    fd = []
    for it in I50[:3]:
        with PoolK(6):
            b = proc(text=[prompt_t(it["text"], "n")], images=[[it["x"].img]], max_soft_tokens=280, pooling_kernel_size=6, return_tensors="pt").to(dev)
            f = inj._orig(b["pixel_values"], b["image_position_ids"]).pooler_output[0]
        b2 = proc.image_processor(images=[it["x"].img], max_soft_tokens=280, pooling_kernel_size=6, return_tensors="pt")
        w, h = token_grid(b2["image_position_ids"][0], 6)
        n = 36 * w * h
        pg = proj(encode_pool6(b2["pixel_values"][:, :n].to(dev), b2["image_position_ids"][:, :n].to(dev), 6 * w, 6 * h))[0]
        fd.append({"j": it["j"], "tokens_proc": list(f.shape), "tokens_encode": list(pg.shape), "maxdiff": maxdiff(f, pg) if f.shape == pg.shape else None})
    summ["pool6_feature_paths"] = fd
    # ChartQA thinking parse inspection (8 questions, t1120)
    C8 = [make_item(q, "ChartQA") for q in load_set("ChartQA")[:8]]
    rr = gen_safe(C8, "t1120")
    summ["chartqa_t1120_8"] = {"parsed_nonempty": sum(r["answer"] != "" for r, _ in rr), "score": float(np.mean([score_of("ChartQA", it["gold"], r["answer"]) for it, (r, _) in zip(C8, rr)])),
                               "think_opened": sum(r["think_opened"] for r, _ in rr)}
    for it, (r, _) in zip(C8, rr):
        out.write(json.dumps({"check": "chartqa_t1120", "j": it["j"], "raw": r["raw"], "answer": r["answer"], "gold": it["gold"]}) + "\n")
    summ["rendered"] = meta["rendered"]
    summ["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    hard = {"tokens_zt": all(c["tokens_zt_eq"] == c["n"] for c in summ["sets"].values()),
            "hidden_h_ok": all(c.get("h_ok", 0) == c["n"] for c in summ["sets"].values()),
            "t1120_p0_path_ge_19": summ["t1120_eq_p0_t1120"] >= 19}
    if strict:
        hard.update({"e1_eq_50": all(c["e1_eq"] == c["n"] for c in summ["sets"].values()),
                     "band_eq_50": all(c["band_eq"] == c["n"] for c in summ["sets"].values()),
                     "a2_ge_48": all(c["a2_eq"] >= c["n"] - 2 for c in summ["sets"].values()),
                     "a1_ge_48": all(c["a1_eq"] >= c["n"] - 2 for c in summ["sets"].values())})
    summ["hard"] = hard
    summ["passed"] = all(hard.values())
    out.close()
    json.dump(summ, open(os.path.join(od, "selftest_summary.json"), "w"), indent=1)
    print("SELFTEST " + json.dumps(summ), flush=True)
    assert summ["passed"], f"selftest gates failed: {hard}"
    print("SELFTEST PASSED", flush=True)
    os._exit(0)

if args.mode == "smoke":
    od = os.path.join(args.out, f"smoke_{args.tag}")
    os.makedirs(od, exist_ok=True)
    fout = open(os.path.join(od, "preds.jsonl"), "w")
    write_meta(fout)
    res, t0 = {"rows": {}, "stage12": {}, "fl1120": {}}, time.time()
    for ds, row in (("DocVQA", "t280"), ("DocVQA", "zt_p1120"), ("ChartQA", "t280"), ("ChartQA", "zt_p1120"), ("InfographicVQA", "t1120pool6"),
                    ("InfographicVQA", "ctl_rep")):
        lst = set(SAMPLES["sets"][ds]["pool6"]) if row == "t1120pool6" else (set(SAMPLES["sets"][ds]["control"]) if row.startswith("ctl") else None)
        Qs = [q for q in load_set(ds) if lst is None or q["j"] in lst][:args.n]
        items = [make_item(q, ds) for q in Qs]
        agg, ts = {}, time.time()
        run_batches(items, row, fout, None, agg, t0)
        a = agg[row]
        res["rows"][f"{ds}/{row}"] = {"n": a["n"], "wall_s": time.time() - ts, "s_per_q": (time.time() - ts) / a["n"], "score": a["score"] / a["n"],
                                      "mean_gen": a["tok"] / a["n"], "unfinished": a["unf"], "no_thought": a["nothink"]}
        print(f"[smoke] {ds}/{row} {res['rows'][f'{ds}/{row}']}", flush=True)
    for ds in SETS:
        Qs = load_set(ds)[:32]
        ts = time.time()
        for q in Qs:
            r = stage12(make_item(q, ds)["x"])
            r.pop("_h")
            fout.write(json.dumps({"ds": ds, "j": q["j"], "smoke": "stage12", **r}) + "\n")
        res["stage12"][ds] = (time.time() - ts) / len(Qs)
        ts = time.time()
        for q in Qs:
            fl1120(make_item(q, ds)["x"])
        res["fl1120"][ds] = (time.time() - ts) / len(Qs)
    fout.close()
    ts = time.time()
    tp = os.path.join(od, "timing.jsonl")
    if os.path.exists(tp): os.remove(tp)
    timing(tp, SETS, 2, None, args.reps)
    res["timing_wall_s_6q_plus_warmup"] = time.time() - ts
    res["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    json.dump(res, open(os.path.join(od, "smoke_summary.json"), "w"), indent=1)
    print("SMOKE " + json.dumps(res), flush=True)
    print("DONE", flush=True)
    os._exit(0)

if args.mode == "fit":
    items = fit_items()
    fdir = os.path.join(args.out, "fit")
    pa = os.path.join(fdir, "rows.jsonl")
    done = {(r["src"], r["k"]) for r in jl(pa) if "src" in r}
    fout = open(pa, "a"); write_meta(fout)
    hs = HStore(os.path.join(fdir, f"hidden_{args.tag}.f16"))
    t0, n = time.time(), 0
    for it in items:
        if (it["src"], it["k"]) in done: continue
        x = Q(img_of(it["md5"]), it["text"])
        r = put_h(stage12(x), hs)
        f = fl1120(x)
        rec = {"src": it["src"], "k": it["k"], "img_id": it["img_id"], **r, **f, "s1": score_of(it["src"], it["gold"], r["a1"]), "s2": score_of(it["src"], it["gold"], r["a2"])}
        fout.write(json.dumps(rec) + "\n"); fout.flush(); n += 1
        if n % 100 == 0:
            print(f"[fit A] {n} rows, {(time.time() - t0) / n:.3f} s/q", flush=True)
    fout.close()
    A = {(r["src"], r["k"]): r for r in jl(pa) if "src" in r}
    assert len(A) == len(items)
    pb = os.path.join(fdir, "think.jsonl")
    doneb = {(r["src"], r["k"]) for r in jl(pb) if "src" in r}
    fout = open(pb, "a"); write_meta(fout)
    pend = sorted((it for it in items if (it["src"], it["k"]) not in doneb), key=lambda it: (-A[(it["src"], it["k"])]["e1120"], it["src"], it["k"]))
    if args.limit: pend = pend[:args.limit]
    agg, t0 = {}, time.time()
    b = args.bs_1120
    for i in range(0, len(pend), b):
        part = []
        for it in pend[i:i + b]:
            a = A[(it["src"], it["k"])]
            part.append({**it, "x": Q(img_of(it["md5"]), it["text"]), "band": tuple(a["band1120"]),
                         "fl": {k_: a[k_] for k_ in ("e1120", "maxp1120", "margin1120", "first_tok1120", "band1120")}})
        for it, (r, info) in zip(part, gen_safe(part, "zt_p1120")):
            rec = record(it, "zt_p1120", r, info, it["src"])
            fout.write(json.dumps(rec) + "\n")
            ag = agg.setdefault("zt", {"n": 0, "score": 0.0, "nothink": 0})
            ag["n"] += 1; ag["score"] += rec["score"]; ag["nothink"] += int(not rec["think_opened"])
        fout.flush()
        print(f"[fit B] {agg} {time.time() - t0:.0f}s", flush=True)
    fout.close()
    print("DONE", flush=True)
    os._exit(0)

if args.mode == "feat":
    os.makedirs(os.path.join(args.out, "eval"), exist_ok=True)
    path = os.path.join(args.out, "eval", f"feat_{args.tag}.jsonl")
    done = {(r["ds"], r["j"]) for r in jl(path) if "j" in r}
    fout = open(path, "a"); write_meta(fout)
    hs = HStore(os.path.join(args.out, "eval", f"hidden_{args.tag}.f16"))
    for ds in args.sets:
        S = stored(ds)
        t0, n, eq = time.time(), 0, {"a1": 0, "e1": 0, "band": 0, "a2": 0}
        for q in load_set(ds):
            if (ds, q["j"]) in done: continue
            r = put_h(stage12(Q(img_of(q["md5"]), q["text"])), hs)
            st = S[q["j"]]["rows"]
            c = {"eq_a1": r["a1"] == st["stock560_skip"]["pred"], "eq_e1": r["e1"] == st["stock560_skip"]["entropy"],
                 "eq_band": [r["band_start"], r["band_rows"]] == [st["stock560_skip"]["band_start"], st["stock560_skip"]["band_rows"]],
                 "eq_a2": r["a2"] == st["mt_p560"]["pred"]}
            fout.write(json.dumps({"ds": ds, "j": q["j"], "qid": q["qid"], **r, **c, "s1": score_of(ds, q["gold"], r["a1"]),
                                   "s2": score_of(ds, q["gold"], r["a2"])}) + "\n")
            n += 1
            for k_ in eq: eq[k_] += c[f"eq_{k_}"]
            if n % 100 == 0:
                fout.flush(); print(f"[feat] {ds} {n} {(time.time() - t0) / n:.3f} s/q equal to stored {eq}", flush=True)
        fout.flush()
        print(f"[feat] {ds} done {n}, equal to stored {eq}", flush=True)
    fout.close()
    print("DONE", flush=True)
    os._exit(0)

if args.mode == "think":
    ds = args.set
    assert ds is not None and args.rows
    os.makedirs(os.path.join(args.out, "eval"), exist_ok=True)
    path = os.path.join(args.out, "eval", f"preds_{args.tag}.jsonl")
    done = done_eval_keys()
    if ds == "InfographicVQA":
        assert not set(args.rows) & {"t280", "t1120", "zt_p1120"}, "stored rows (P0 / P7) are reused, not recomputed"
        done |= {("InfographicVQA", j, w) for (j, w) in p7_rows() if w == "t560"}
    Qs = load_set(ds)
    if set(args.rows) & {"t280inj", "t280ref"}:
        assert ds == "InfographicVQA"
        cp = os.path.join(args.out, "eval", f"refcheck_{args.tag}.json")
        if not os.path.exists(cp):
            # check before the rows (reported, count only): thinking off, this path vs the stored F19 rung-280 predictions
            F19 = {r["qid"]: r for r in jl(os.path.join(ROOT, "outputs/results/refiner_run/refiner/rung280/preds.jsonl")) if r.get("ds") == ds}
            ctl = set(SAMPLES["sets"][ds]["control"])
            C20 = [make_item(q, ds) for q in Qs if q["j"] in ctl and q["qid"] in F19][:20]
            chk = {"n": len(C20), "f19_file_sha256": sha(os.path.join(ROOT, "outputs/results/refiner_run/refiner/rung280/preds.jsonl"))}
            for row, ref in (("n280inj", "stock"), ("n280ref", "conv:0")):
                rr = []
                for it in C20:
                    rr += gen_safe([it], row)                     # batch 1 (F19 ran its rows in one batch of 12 identical prompts)
                chk[f"{row}_eq_f19_{ref}"] = sum(r["answer"] == F19[it["qid"]]["rows"][ref]["pred"] for it, (r, _) in zip(C20, rr))
                chk[f"{row}_answers"] = [[it["j"], r["answer"], F19[it["qid"]]["rows"][ref]["pred"]] for it, (r, _) in zip(C20, rr)]
            chk["refiner"] = meta.get("refiner")
            json.dump(chk, open(cp, "w"), indent=1)
            print("REFCHECK " + json.dumps({k_: v for k_, v in chk.items() if not k_.endswith("_answers")}), flush=True)
    fout = open(path, "a"); write_meta(fout)
    skey = sort_key_of(ds)
    agg, t0 = {}, time.time()
    for row in args.rows:
        lst = (SAMPLES["sets"][ds]["pool6"] if row == "t1120pool6" else SAMPLES["sets"][ds]["control"] if (row.startswith("ctl") or row in ("t280inj", "t280ref"))
               else LIST[ds])
        lst = set(lst)
        pend = sorted((q for q in Qs if q["j"] in lst and (ds, q["j"], row) not in done), key=lambda q: (-skey(q), q["j"]))
        if args.limit: pend = pend[:args.limit]
        print(f"row {ds}/{row}: {len(pend)} pending of {len(lst)}", flush=True)
        b = ROW_BS.get(row, args.bs)
        for i in range(0, len(pend), b):
            items = [make_item(q, ds) for q in pend[i:i + b]]
            run_batches(items, row, fout, None, agg, t0, sort_key=skey)
            del items
    fout.close()
    print("DONE", flush=True)
    os._exit(0)

if args.mode == "timing":
    os.makedirs(os.path.join(args.out, "timing"), exist_ok=True)
    timing(os.path.join(args.out, "timing", "raw.jsonl"), args.sets, args.timing_n, args.gate_dir, args.reps)
    print("DONE", flush=True)
    os._exit(0)
