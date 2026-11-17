"""Paper P4: P1 + P2 repeated on a second model, the frozen Gemma 4 E2B (2026-11-17; rule and procedure in
notes/decisions.md, "P4 second model, Gemma 4 E2B", fixed before results). NEW copy of
scripts/58_paper_p1.py (58 is not edited); differences from 58, nothing else changed:
  - --model / --revision (default google/gemma-4-E2B-it at a pinned hub revision);
  - every layer number is derived from the model config: first KV-shared layer F = num_hidden_layers -
    num_kv_shared_layers (E4B 24, E2B 15); the zeroing self-test hooks layers F .. L-1; the band layer = the
    FIRST full-attention layer >= F (P4 rule; E4B gives 29, asserted when the model is E4B);
  - step 0 source/config facts (layer types, shared layers, layers that store the shared K/V, no k/v
    projections in shared layers, modeling file sha256) are asserted and written to the meta line;
  - calib: P1's calibration questions are rebuilt by the identical stream procedure and asserted equal to
    P1's rows (src, k, dhash, question, answer) via --calib-ref, so E2B sees exactly P1's questions.
Method otherwise unchanged from F27 / P1 (continuation c1, 25% band, band budget = B, crop-first, skip path).

STEP 1  the exact stock prompt at budget B ([page][question + instruction] + generation prompt), one
        forward with use_cache=True and the prefill skip (layers F..L-1 on the last position only):
        first-answer logits (gate signal = first-token entropy) and the band (band-layer attention of
        the last prompt token, 25% full-width band of the aligned 1120 grid, crop-first).
STEP 2  (zoom, c1) on the SAME cache: empty model turn + new user turn [band][question + instruction]
        + generation prompt, prefill skip, greedy answer (32 new tokens).
Modes:
  selftest  distinct val pages (--n per set) x B in {280, 560}: (i) bitwise check of the KV-shared layers (zeroing
            every non-last position at the outputs of layers F..L-1 leaves the last logits bitwise
            equal), on the stock prompt and on the full c1 sequence; (ii) step-1 band (cache) == the
            two-pass read-out (no cache); (iii) skip-stock vs HF `generate` first token and answer
            (also at 1120); c1 cached-skip vs plain no-cache zoom token (reported).
  calib     1,000 + 1,000 TRAIN-split questions (The Cauldron infographic_vqa / docvqa, seed-0 shuffled
            stream, one QA per image, instruction line dropped), images de-duplicated by dHash against
            both FULL validation sets (outputs/results/smoke_armA/data/eval_hashes.json) and within the
            set; per question the skip-stock first look at 280 and 560: entropy, first token, band.
  eval      the FULL validation sets (InfoVQA 2,801, DocVQA 5,349), stream index j kept; per question:
            skip-stock answer + first-token entropy at 280 / 560 / 1120, band and always-zoom answer
            mt_p280 / mt_p560. No gating here (offline). Rows appended and flushed; resumes on (ds, j).
  timing    the seeded random sample (timing_sample.json, the same on every device), batch 1, PIL image
            -> first token of the final answer, --warmup questions, median of --reps; settings
            stock280/560/1120 (skip path), mt_p280, mt_p560 (always zoom) and g50r_p280, g50r_p560 (the
            g50 gate executed for real, thresholds.json). Resumes on (ds, j).
Usage: python scripts/72_paper_p4.py --mode eval --out DIR
"""
import argparse, copy, hashlib, json, math, os, random, statistics, sys, time
from importlib import import_module

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from merger.fovea import band_cells  # noqa: E402
from merger.mixed import SUFFIX, Injector, anls, image_runs, prompt_for, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill, Readout  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["selftest", "calib", "eval", "timing"])
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=None, help="selftest: pages per set (30); calib: questions per set (1000); eval: limit per set (smoke)")
ap.add_argument("--pages", type=int, nargs="+", default=[280, 560])
ap.add_argument("--sample", default=os.path.join(ROOT, "outputs/results/paper_p1/timing_sample.json"))
ap.add_argument("--sample-n", type=int, default=300, help="timing: first N of the sample per set (drop order item 2: 150)")
ap.add_argument("--thresholds", default=None, help="timing: thresholds.json (g50 executed for real); omit = no real check")
ap.add_argument("--thresholds-sha", default=None, help="timing: expected sha256 of the thresholds file")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--threads", type=int, default=None)
ap.add_argument("--device-tag", default="a")
ap.add_argument("--model", default="google/gemma-4-E2B-it")
ap.add_argument("--revision", default=None, help="hub revision; default: the pinned E2B revision read on 2026-11-17 if --model is E2B, else the latest")
ap.add_argument("--calib-ref", default=os.path.join(ROOT, "outputs/results/paper_p1/calib/rows.jsonl"),
                help="calib: P1's calibration rows; the rebuilt questions must equal them (src, k, dhash, question, answer)")
args = ap.parse_args()
SETS = ["InfographicVQA", "DocVQA"]
NVAL = {"InfographicVQA": 2801, "DocVQA": 5349}
STRIDE = {"InfographicVQA": 5, "DocVQA": 10}
os.makedirs(args.out, exist_ok=True)

if args.threads:
    torch.set_num_threads(args.threads)
E2B_REV = "4adf15748de9e1a0097b6274cee9c15836c41c37"
MID, dev = args.model, "cuda"
REV = args.revision or (E2B_REV if MID == "google/gemma-4-E2B-it" else None)
proc = AutoProcessor.from_pretrained(MID, revision=REV)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, revision=REV, dtype=torch.bfloat16, device_map="cpu").eval()
# the audio tower never runs for image inputs; removing it lets E4B fit a 16 GB card (same on every device)
n_audio = sum(p.numel() for p in model.model.audio_tower.parameters()) if getattr(model.model, "audio_tower", None) is not None else 0
model.model.audio_tower = None
model.model.embed_audio = None
model.to(dev)
# ---- SDPA fix (2026-11-17, notes/decisions.md "P4 SDPA last-row bug"): with ONE KV head (E2B) transformers'
# repeat_kv returns K/V with a stride-0 head dim; torch SDPA with an explicit mask then returns a wrong LAST query row
# whenever the query length is 1 mod 32 (sliding prefill > 512 tokens, cache continuations). Contiguous K/V fix it.
# For >= 2 KV heads (E4B) repeat_kv already copies, so .contiguous() is a no-op (bit-identical).
_SA = import_module("transformers.integrations.sdpa_attention")
_repeat_kv_orig = _SA.repeat_kv
_SA.repeat_kv = lambda h, n: _repeat_kv_orig(h, n).contiguous()


def _sdpa_lastrow_check(patched=True):
    """Synthetic check at the failing shapes (model's KV heads and head dims, query 257 rows after 284 cached
    positions, explicit causal mask): last-row max |error| of sdpa_attention_forward against an fp32 reference."""
    out = {}
    for D, ng in sorted({(L_.self_attn.head_dim, L_.self_attn.num_key_value_groups) for L_ in model.model.language_model.layers}):
        g_ = torch.Generator(device=dev).manual_seed(0)
        Qn, past, H = 257, 284, model.model.language_model.config.num_attention_heads
        Hkv = H // ng
        q = torch.randn(1, Qn, H, D, device=dev, dtype=torch.bfloat16, generator=g_).transpose(1, 2)
        k = torch.randn(1, Hkv, Qn + past, D, device=dev, dtype=torch.bfloat16, generator=g_)
        v = torch.randn(1, Hkv, Qn + past, D, device=dev, dtype=torch.bfloat16, generator=g_)
        m = (torch.arange(Qn + past, device=dev)[None] <= torch.arange(past, Qn + past, device=dev)[:, None])[None, None]
        mod = type("M", (), {"num_key_value_groups": H // Hkv, "is_causal": True})()
        sc = D ** -0.5
        _SA.repeat_kv = (lambda h, n: _repeat_kv_orig(h, n).contiguous()) if patched else _repeat_kv_orig
        try:
            o = _SA.sdpa_attention_forward(mod, q, k, v, m, scaling=sc)[0][:, -1]
        finally:
            _SA.repeat_kv = lambda h, n: _repeat_kv_orig(h, n).contiguous()
        kr, vr = (_repeat_kv_orig(t, H // Hkv).float() for t in (k, v))
        ref = (torch.softmax(q[:, :, -1:].float() @ kr.transpose(-1, -2) * sc + torch.where(m[..., -1:, :], 0.0, float("-inf")), -1) @ vr)[:, :, 0]
        out[f"head_dim{D}_kvheads{Hkv}"] = float((o.float() - ref).abs().max())
    if patched:
        assert all(v_ < 0.1 for v_ in out.values()), f"SDPA last-row check failed: {out}"
    return out


for p in model.parameters():
    p.requires_grad_(False)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert n_train == 0
print(f"trainable parameters: {n_train} (Gemma frozen, nothing trained); audio tower removed ({n_audio} params)", flush=True)
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
# ---- step 0: layer facts from the config, checked against the instantiated modules (P4 rule)
TC = lm.config
NL = len(lm.layers)
assert NL == TC.num_hidden_layers
fast = FastPrefill(lm)
FIRST_SHARED = fast.first                                   # num_hidden_layers - num_kv_shared_layers
LT = list(TC.layer_types)
FULL = [i for i, t in enumerate(LT) if t == "full_attention"]
SHARED = [i for i in range(NL) if lm.layers[i].self_attn.is_kv_shared_layer]
STORE = [i for i in range(NL) if lm.layers[i].self_attn.store_full_length_kv]
assert SHARED == list(range(FIRST_SHARED, NL)), "KV-shared layers are not the contiguous tail"
for i in SHARED:
    a_ = lm.layers[i].self_attn
    assert not any(hasattr(a_, nm) for nm in ("k_proj", "v_proj", "k_norm", "v_norm")), f"shared layer {i} has k/v weights"
    assert a_.layer_type == LT[i] and any(j in STORE and LT[j] == LT[i] for j in range(FIRST_SHARED)), f"no K/V source for layer {i}"
for j in STORE:                                              # the last non-shared layer of each type stores the shared K/V
    assert j < FIRST_SHARED and all(LT[x] != LT[j] for x in range(j + 1, FIRST_SHARED))
BAND_LAYER = next(i for i in FULL if i >= FIRST_SHARED)      # P4 rule: first full-attention layer inside the sharing region
if MID.endswith("gemma-4-E4B-it"):
    assert (FIRST_SHARED, BAND_LAYER) == (24, 29), "rule does not reproduce E4B's layer 29"
inj, ro = Injector(model), Readout(lm, BAND_LAYER)
LAYERS = {"model": MID, "revision": REV, "num_hidden_layers": NL, "num_kv_shared_layers": TC.num_kv_shared_layers,
          "first_kv_shared_layer": FIRST_SHARED, "full_attention_layers": FULL, "kv_shared_layers": SHARED,
          "store_full_length_kv_layers": STORE, "band_layer": BAND_LAYER, "sliding_window": TC.sliding_window,
          "hidden_size": TC.hidden_size, "use_double_wide_mlp": getattr(TC, "use_double_wide_mlp", None),
          "modeling_gemma4_sha256": hashlib.sha256(open(sys.modules[Gemma4ForConditionalGeneration.__module__].__file__, "rb").read()).hexdigest(),
          "vision": {"hidden_size": core.config.vision_config.hidden_size, "pooling_kernel_size": core.config.vision_config.pooling_kernel_size,
                     "patch_size": core.config.vision_config.patch_size}}
assert LAYERS["vision"] == {"hidden_size": 768, "pooling_kernel_size": 3, "patch_size": 16}, "vision tower differs from E4B's"
print("LAYERS " + json.dumps(LAYERS), flush=True)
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
        "layers": LAYERS, "band_layer": BAND_LAYER,
        "gpu_mem_total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "weights_gb": torch.cuda.memory_allocated() / 2**30, "variant": "c1",
        "sdpa_lastrow_check": {"unpatched": _sdpa_lastrow_check(False), "patched": _sdpa_lastrow_check(True)}}
print(json.dumps(meta), flush=True)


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
    offset by the cache, is built by transformers). mode: plain | fast (layers F..L-1 on the last position)."""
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
    """Forward hooks on the KV-shared decoder layers FIRST_SHARED..L-1 that zero every position but the last in the layer's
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


def val_stream(ds):
    """(j, example) over the full validation set in stream order (j = stream index)."""
    return enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True))


def write_meta(fout):
    fout.write(json.dumps({"meta": meta}) + "\n"); fout.flush()


# ======================================================================================= selftest
if args.mode == "selftest":
    n_per = args.n or 30
    items = []
    for ds in SETS:
        seen, k = set(), 0
        for j, ex in val_stream(ds):
            if k >= n_per: break
            if j % STRIDE[ds] != 0: continue
            img = ex["image"].convert("RGB")
            key = hashlib.md5(img.resize((32, 32)).tobytes()).hexdigest()
            if key in seen: continue
            seen.add(key)
            items.append({"ds": ds, "j": j, "qid": str(ex["questionId"]), "img": img, "q": ex["question"]})
            k += 1
    rows, fout = [], open(os.path.join(args.out, "selftest.jsonl"), "w")
    write_meta(fout)
    for it in items:
        x = Q(it["img"], it["q"])
        for B in args.pages + [1120]:
            cache, lg, band, ti = step1(x, B)
            page = x.page(B)[0]
            sk_pred, sk_ids = greedy_from(copy.deepcopy(cache), lg.view(1, 1, -1))
            g_pred, g_ids, g_lg = generate(ti, page)
            r = {"ds": it["ds"], "j": it["j"], "qid": it["qid"], "B": B, "first_tok_skip": sk_ids[0], "first_tok_gen": g_ids[0],
                 "pred_skip": sk_pred, "pred_gen": g_pred, "margin_gen": margin(g_lg), "d_skip_gen_first": maxdiff(lg, g_lg)}
            if B != 1120:
                _, lg_nc, band_nc, _ = step1(x, B, use_cache=False)       # = the two-pass first look of scripts/52
                S = x.band(*band)
                sfx = cont_inputs(x.q, S.shape[0])
                lz = chunk(sfx, S, cache=copy.deepcopy(cache), use_cache=True, mode="fast").logits[0, -1]
                full = {k_: torch.cat([ti[k_], sfx[k_]], 1) for k_ in ("input_ids", "mm_token_type_ids")}
                feats = torch.cat([page, S], 0)
                lnc = chunk(full, feats).logits[0, -1]
                with ZeroPrompt():
                    lzp = chunk(full, feats).logits[0, -1]
                stock_ti = {k_: ti[k_] for k_ in ("input_ids", "mm_token_type_ids")}
                l_st = chunk(stock_ti, page).logits[0, -1]
                with ZeroPrompt():
                    l_stz = chunk(stock_ti, page).logits[0, -1]
                r.update({"band": list(band), "band_twopass_live": list(band_nc), "step1_logits_equal_cache_nocache": bool(torch.equal(lg, lg_nc)),
                          "bitwise_full_c1": bool(torch.equal(lzp, lnc)), "bitwise_full_c1_maxdiff": maxdiff(lzp, lnc),
                          "bitwise_stock": bool(torch.equal(l_stz, l_st)), "bitwise_stock_maxdiff": maxdiff(l_stz, l_st),
                          "zoom_tok_c1": int(lz.argmax()), "zoom_tok_c1_nocache": int(lnc.argmax()), "d_c1_nocache": maxdiff(lz, lnc)})
            rows.append(r); fout.write(json.dumps(r) + "\n"); fout.flush()
            print(json.dumps(r), flush=True)
    fout.close()
    summ = {"pages": len(items), "checks": len(rows), "per_budget": {}}
    ok = True
    for B in args.pages + [1120]:
        rb = [r for r in rows if r["B"] == B]
        e = {"n": len(rb), "first_tok_skip_eq_gen": sum(r["first_tok_skip"] == r["first_tok_gen"] for r in rb),
             "pred_skip_eq_gen": sum(r["pred_skip"] == r["pred_gen"] for r in rb),
             "first_tok_mismatch_margins_gen": [r["margin_gen"] for r in rb if r["first_tok_skip"] != r["first_tok_gen"]]}
        if B != 1120:
            e.update({"bitwise_full_c1": sum(r["bitwise_full_c1"] for r in rb), "bitwise_full_c1_maxdiff_max": max(r["bitwise_full_c1_maxdiff"] for r in rb),
                      "bitwise_stock": sum(r["bitwise_stock"] for r in rb), "bitwise_stock_maxdiff_max": max(r["bitwise_stock_maxdiff"] for r in rb),
                      "band_eq_twopass_live": sum(r["band"] == r["band_twopass_live"] for r in rb),
                      "step1_logits_equal_cache_nocache": sum(r["step1_logits_equal_cache_nocache"] for r in rb),
                      "zoom_c1_cache_eq_nocache": sum(r["zoom_tok_c1"] == r["zoom_tok_c1_nocache"] for r in rb),
                      "d_c1_nocache_max": max(r["d_c1_nocache"] for r in rb)})
            # criteria fixed in notes/decisions.md before any result: (i) bitwise on every check; (ii) band equal on
            # every check; (iii) skip-stock first token == generate first token on >= 90% of the pages per budget
            e["pass"] = (e["bitwise_full_c1"] == e["n"] and e["bitwise_stock"] == e["n"] and e["band_eq_twopass_live"] == e["n"]
                         and e["first_tok_skip_eq_gen"] >= math.ceil(0.9 * e["n"]))
            ok &= e["pass"]
        summ["per_budget"][str(B)] = e
    summ["example_c1"] = meta["c1_template_example"]
    summ["layers"] = LAYERS
    summ["passed"] = bool(ok and len(items) >= 2 * min(n_per, 25))
    json.dump(summ, open(os.path.join(args.out, "selftest_summary.json"), "w"), indent=1)
    print("SELFTEST " + json.dumps(summ), flush=True)
    assert summ["passed"], "selftest failed"
    print("SELFTEST PASSED", flush=True)
    os._exit(0)


# ======================================================================================= calib
if args.mode == "calib":
    dhash = import_module("06_eval_hashes").dhash
    eh = json.load(open(os.path.join(ROOT, "outputs/results/smoke_armA/data/eval_hashes.json")))
    for spec in ("lmms-lab/DocVQA:InfographicVQA:validation", "lmms-lab/DocVQA:DocVQA:validation"):
        assert eh["report"][spec]["questions"] == NVAL[spec.split(":")[1]], "eval hashes do not cover the full validation set"
    eval_hashes = set(eh["hashes"])
    n_per = args.n or 1000
    REF = {(r["src"], r["k"]): r for r in map(json.loads, open(args.calib_ref)) if "src" in r}
    meta["calib_ref_sha256"] = hashlib.sha256(open(args.calib_ref, "rb").read()).hexdigest()
    path = os.path.join(args.out, "rows.jsonl")
    done = {(r["src"], r["k"]) for r in map(json.loads, open(path)) if "src" in r} if os.path.exists(path) else set()
    fout = open(path, "a")
    if not done:
        write_meta(fout)
    rep = {"eval_hashes": len(eval_hashes), "eval_sets": eh["report"], "hash": "dHash 256-bit (scripts/06_eval_hashes.py)",
           "identical_to_P1_calib": args.calib_ref, "calib_ref_sha256": meta["calib_ref_sha256"],
           "source": "HuggingFaceM4/the_cauldron train, streaming shuffle(seed=0, buffer_size=1000)", "per_source": {}}
    t0 = time.time()
    for src in ("infographic_vqa", "docvqa"):
        rng = random.Random(0)
        st = {"scanned": 0, "dup_eval": 0, "dup_calib": 0, "multi_image": 0, "bad": 0, "kept": 0}
        seen = set()
        for ex in load_dataset("HuggingFaceM4/the_cauldron", src, split="train", streaming=True).shuffle(seed=0, buffer_size=1000):
            if st["kept"] >= n_per: break
            st["scanned"] += 1
            if len(ex["images"]) != 1: st["multi_image"] += 1; continue
            img = ex["images"][0].convert("RGB")
            h = dhash(img)
            if h in eval_hashes: st["dup_eval"] += 1; continue
            if h in seen: st["dup_calib"] += 1; continue
            qa = rng.choice(ex["texts"])
            q = qa["user"].strip()
            q = q.rsplit("\n", 1)[0].strip() if "\n" in q else q        # drop the Cauldron instruction line (scripts/06, 56_encoder_exit)
            a = qa["assistant"].strip()
            if not q: st["bad"] += 1; continue
            seen.add(h)
            k = st["kept"]; st["kept"] += 1
            ref = REF[(src, k)]
            assert (ref["dhash"], ref["question"], ref["answer"], ref["size"]) == (h, q, a, list(img.size)), f"calib question {(src, k)} differs from P1's"
            if (src, k) in done: continue
            x = Q(img, q)
            rec = {"src": src, "k": k, "dhash": h, "size": list(img.size), "question": q, "answer": a, "rows": {}}
            with torch.no_grad():
                for B in args.pages:
                    _, lg, band, _ = step1(x, B)
                    rec["rows"][f"stock{B}_skip"] = {"first_tok": int(lg.argmax()), **signals(lg), "band_start": band[0], "band_rows": band[1]}
            fout.write(json.dumps(rec) + "\n"); fout.flush()
            if st["kept"] % 100 == 0:
                print(f"{src} {st} {time.time() - t0:.0f}s", flush=True)
        rep["per_source"][src] = st
        print(src, st, flush=True)
    fout.close()
    json.dump(rep, open(os.path.join(args.out, "dedup_report.json"), "w"), indent=1)
    print("DEDUP " + json.dumps(rep["per_source"]), flush=True)
    print("DONE", flush=True)
    os._exit(0)


# ======================================================================================= eval
if args.mode == "eval":
    path = os.path.join(args.out, "preds.jsonl")
    done = {(r["ds"], r["j"]) for r in map(json.loads, open(path)) if "j" in r} if os.path.exists(path) else set()
    fout = open(path, "a")
    write_meta(fout)                        # one meta line per (re)start, so every restart is logged with its commit
    t0, n_q, agg = time.time(), 0, {}
    for ds in SETS:
        n_seen = 0
        for j, ex in val_stream(ds):
            n_seen = j + 1
            if args.n is not None and j >= args.n: break
            if (ds, j) in done: continue
            golds = list(ex["answers"])
            x = Q(ex["image"].convert("RGB"), ex["question"])
            rec = {"ds": ds, "j": j, "qid": str(ex["questionId"]), "question": ex["question"], "answers": golds,
                   "size": list(x.img.size), "rows": {}}
            with torch.no_grad():
                for B in args.pages:
                    cache, lg, band, ti = step1(x, B)
                    c0 = copy.deepcopy(cache)
                    pred, ids = greedy_from(cache, lg.view(1, 1, -1))
                    rec["rows"][f"stock{B}_skip"] = {"pred": pred, "anls": anls(pred, golds), "first_tok": ids[0], "n_new": len(ids), **signals(lg),
                                                     "band_start": band[0], "band_rows": band[1], "page_tokens": int(x.page(B)[1] * x.page(B)[2])}
                    lz = zoom_logits(x, c0, band)
                    pz, idz = greedy_from(c0, lz)
                    rec["rows"][f"mt_p{B}"] = {"pred": pz, "anls": anls(pz, golds), "first_tok": idz[0], "n_new": len(idz), "variant": "c1",
                                               "tokens": int(x.page(B)[1] * x.page(B)[2] + x.n_band()), "band_start": band[0], "band_rows": band[1]}
                c1120, lg1120, _, _ = step1(x, 1120)
                p1120, i1120 = greedy_from(c1120, lg1120.view(1, 1, -1))
                rec["rows"]["stock1120_skip"] = {"pred": p1120, "anls": anls(p1120, golds), "first_tok": i1120[0], "n_new": len(i1120), **signals(lg1120),
                                                 "page_tokens": int(x.page(1120)[1] * x.page(1120)[2])}
            fout.write(json.dumps(rec) + "\n"); fout.flush(); n_q += 1
            for nm, v in rec["rows"].items(): agg.setdefault((ds, nm), []).append(v["anls"])
            if n_q % 25 == 0:
                line = "; ".join(f"{l} {sum(v) / len(v):.3f}" for (d, l), v in agg.items() if d == ds)
                print(f"[{n_q}] {ds} j={j} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.3f} s/question, peak "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB) | {line}", flush=True)
        if args.n is None:
            assert n_seen == NVAL[ds], f"{ds}: stream has {n_seen} questions, expected {NVAL[ds]}"
    fout.close()
    print("FINAL " + "; ".join(f"{d}/{l} {sum(v) / len(v):.3f} (n={len(v)})" for (d, l), v in agg.items()), flush=True)
    print("DONE", flush=True)
    os._exit(0)


# ======================================================================================= timing
@torch.no_grad()
def t_stock(it, N):
    """Stock skip path (scripts/56 t_stock): processor, stock encoder, fast prefill, first token."""
    t0 = sync()
    b = proc(text=[prompt_for(proc, it["q"], ("image", "text"))], images=[[it["img"]]], max_soft_tokens=N,
             pooling_kernel_size=3, return_tensors="pt").to(dev)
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
def t_mt(it, B, T):
    """Multi-turn zoom c1 as deployed (scripts/56 t_mt, variant c1): step 1 (stock prompt, cache, skip,
    read-out, gate signal); if -entropy >= T answer from step 1; else empty model turn + band + text on the
    same cache. T = -inf never zooms, +inf always zooms; g50: T = -(entropy threshold), i.e. zoom iff entropy > threshold."""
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
        out = run_fast(ti1, page, TRIGGER, use_cache=True)
    finally:
        ro.on = False
    lg = out.logits[0, -1]
    c = signals(lg)["neg_entropy"]
    t3 = sync()
    st = {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2}
    if c >= T:
        return {**st, **z, "total": t3 - t0}, int(lg.argmax()), {"zoom": 0, "conf": c, "tokens": pw * ph, "prompt_tokens": int(ti1["input_ids"].shape[1])}
    cache = out.past_key_values
    Wt, Ht = aligned_size(img)
    Wp, cw, ch = Wt // 16, Wt // 96, Ht // 96
    s, k = one_band(cell_row_scores(att_rows(ti1, pw, ph), ph, ch), cw)
    bpv, bpos = band_crop(img, Wt, Ht, s, k)
    sfx = cont_inputs(q, 2 * k * (Wp // 3))
    t4 = sync()
    S = proj(encode_pool3(bpv, bpos, Wp, 6 * k))[0]
    t5 = sync()
    tok = int(chunk(sfx, S, cache=cache, use_cache=True, mode="fast").logits[0, -1].argmax())
    t6 = sync()
    return ({**st, "band_pre": t4 - t3, "band_vision": t5 - t4, "llm2": t6 - t5, "total": t6 - t0}, tok,
            {"zoom": 1, "conf": c, "tokens": pw * ph + S.shape[0], "band_start": s, "band_rows": k,
             "prompt_tokens": int(ti1["input_ids"].shape[1] + sfx["input_ids"].shape[1])})


SAMPLE = json.load(open(args.sample))
meta["sample_sha256"] = hashlib.sha256(open(args.sample, "rb").read()).hexdigest()
SAMP = {ds: set(SAMPLE["j"][ds][:args.sample_n]) for ds in SETS}
INF = float("inf")
SETTINGS = [(f"stock{N}", lambda it, N=N: t_stock(it, N)) for N in (280, 560, 1120)]
SETTINGS += [(f"mt_p{B}", lambda it, B=B: t_mt(it, B, INF)) for B in args.pages]
if args.thresholds:
    raw = open(args.thresholds, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    meta["thresholds_sha256"] = sha
    if args.thresholds_sha:
        assert sha == args.thresholds_sha, f"thresholds file sha256 {sha} != expected {args.thresholds_sha}"
    THR = json.loads(raw)["T"]
    meta["g50_thresholds"] = {B: THR[str(B)]["g50"] for B in args.pages}
    SETTINGS += [(f"g50r_p{B}", lambda it, B=B: t_mt(it, B, -THR[str(B)]["g50"])) for B in args.pages]
print(f"timing: sample {args.sample} (sha {meta['sample_sha256'][:12]}), {args.sample_n} per set; settings " + ", ".join(n for n, _ in SETTINGS), flush=True)
path = os.path.join(args.out, "raw.jsonl")
done = {(r["ds"], r["j"]) for r in map(json.loads, open(path)) if "setting" in r} if os.path.exists(path) else set()
fout = open(path, "a")
write_meta(fout)
warm, t_start, n_done, agg = [], time.time(), 0, {}


def time_item(it):
    global n_done
    for name, fn in SETTINGS:
        runs = [fn(it) for _ in range(args.reps)]
        ms = {k_: statistics.median(r[0][k_] for r in runs) * 1000 for k_ in runs[0][0]}
        fout.write(json.dumps({"ds": it["ds"], "j": it["j"], "qid": it["qid"], "setting": name, "size": it["size"], "ms": ms,
                               "first_token": runs[0][1], "first_tokens_reps": [r[1] for r in runs],
                               "zoom_reps": [r[2].get("zoom") for r in runs], **(runs[0][2] or {})}) + "\n")
        agg.setdefault((it["ds"], name), []).append(ms["total"])
    fout.flush()
    n_done += 1
    if n_done % 10 == 0:
        print(f"{n_done} questions timed, {time.time() - t_start:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


pending = []
for ds in SETS:
    for j, ex in val_stream(ds):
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
if 0 < len(warm) < args.warmup:                       # fewer pending questions than warm-up questions (smoke / resume tail)
    for w in warm:
        for _, fn in SETTINGS:
            fn(w)
    for w in warm:
        time_item(w)
fout.close()
for (ds, name), v in agg.items():
    print(f"{ds} {name}: total {sum(v) / len(v):.1f} ms (n={len(v)})", flush=True)
print("DONE", flush=True)
os._exit(0)
