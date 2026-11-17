"""Prefill zoom v2, "multi-turn zoom", on the frozen Gemma 4 E4B (2026-11-17; rule, continuation-choice
procedure and settings in notes/decisions.md, "Prefill zoom v2", fixed before results). Nothing is trained.

STEP 1  the exact stock prompt at budget B ([page][question + instruction] + generation prompt), one
        forward with use_cache=True and the prefill skip (layers 24-41 on the last position only).
        Gives the first-answer logits (gate signal: F25's -entropy) and the band (layer-29 attention
        of the last prompt token, 25% full-width band of the aligned 1120 grid, crop-first) = the
        two-pass selector of scripts/52.
STEP 2  (zoom) on the SAME cache: continuation + [band image][text] + generation prompt, prefill skip,
        greedy answer. Continuations: c1 empty model turn; c2 model turn "Let me look at that part more
        closely."; c3 model turn = the greedy first-look answer (decoded on the cache) and a user text
        saying the band is a zoomed crop of the same page. The text is rendered by the chat template.
Modes:  selftest (distinct timing pages), eval --split calib (all three variants) | test (--variant),
        timing (--variant; one session with all reference rows).
Usage: python scripts/56_prefill_zoom_v2.py --mode eval --split calib --out DIR --n 300
"""
import argparse, contextlib, copy, hashlib, json, math, os, statistics, sys, time

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.fovea import band_cells  # noqa: E402
from merger.mixed import SUFFIX, Injector, anls, image_runs, prompt_for, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill, Readout  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["selftest", "eval", "timing"])
ap.add_argument("--split", choices=["calib", "test"], default="test")
ap.add_argument("--out", required=True)
ap.add_argument("--stored", default=os.path.join(ROOT, "outputs/results/gated_zoom/test/preds.jsonl"),
                help="gated-zoom test file (stock generate and two-pass rows copied from it)")
ap.add_argument("--stored-v1", default=os.path.join(ROOT, "outputs/results/prefill_zoom/eval/preds.jsonl"),
                help="prefill-zoom v1 eval file (ap_pB_skip rows copied from it)")
ap.add_argument("--gate", default=os.path.join(ROOT, "outputs/results/gated_zoom/gate.json"))
ap.add_argument("--variant", choices=["c1", "c2", "c3"], default=None, help="test / timing: the continuation chosen on calibration")
ap.add_argument("--n", type=int, default=500, help="eval: questions per set; selftest: pages per set")
ap.add_argument("--pages", type=int, nargs="+", default=[280, 560])
ap.add_argument("--timing-n", type=int, default=60)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--first", default="InfographicVQA", choices=["InfographicVQA", "DocVQA"])
ap.add_argument("--threads", type=int, default=None)
ap.add_argument("--device-tag", default="a")
args = ap.parse_args()
SETS = [args.first] + [d for d in ("InfographicVQA", "DocVQA") if d != args.first]
STRIDE = {"InfographicVQA": 5, "DocVQA": 10}
os.makedirs(args.out, exist_ok=True)

if args.threads:
    torch.set_num_threads(args.threads)
MID, dev = "google/gemma-4-E4B-it", "cuda"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cpu").eval()
# the audio tower never runs for image inputs; removing it lets E4B fit a 16 GB card (same on every device)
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
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
IMG, BOI, EOI = proc.image_token, proc.boi_token, proc.eoi_token
TINY = Image.new("RGB", (96, 96), "white")
TEXT = ("input_ids", "attention_mask", "mm_token_type_ids")
EOS = model.generation_config.eos_token_id
EOS = set(EOS if isinstance(EOS, (list, tuple)) else [EOS])
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "device_tag": args.device_tag,
        "torch": torch.__version__, "mode": args.mode, "args": vars(args), "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(), "trainable_params": n_train, "audio_params_removed": n_audio,
        "sliding_window": getattr(lm.config, "sliding_window", None), "first_kv_shared_layer": FIRST_SHARED, "eos": sorted(EOS),
        "gpu_mem_total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "weights_gb": torch.cuda.memory_allocated() / 2**30}
print(json.dumps(meta), flush=True)


def sync():
    torch.cuda.synchronize(); return time.perf_counter()


def proj(x):
    return core.embed_vision(inputs_embeds=x)


@torch.no_grad()
def encode_pool3(pv, pos, Wp, Hp):
    """Stock encoder on the given patches, 3x3 pool, x sqrt(768) (as scripts/50, 52)."""
    pad = torch.zeros(pos.shape[:2], dtype=torch.bool, device=dev)
    hs = vt.encoder(inputs_embeds=vt.patch_embedder(pv, pos, pad), attention_mask=~pad, pixel_position_ids=pos).last_hidden_state
    return (hs.float().reshape(1, Hp // 3, 3, Wp // 3, 3, -1).mean((2, 4)).reshape(1, -1, hs.shape[-1]) * vt.pooler.root_hidden_size).to(hs.dtype)


def page_pixels(img, B):
    b = proc.image_processor(images=[img], max_soft_tokens=B, pooling_kernel_size=3, return_tensors="pt")
    w, h = token_grid(b["image_position_ids"][0], 3)
    n = 9 * w * h
    return b["pixel_values"][:, :n].to(dev), b["image_position_ids"][:, :n].to(dev), 3 * w, 3 * h


# ------------------------------------------------------------------ crop-first band (copied from scripts/52, commit ede9ba2)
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


# ------------------------------------------------------------------ text paths
_TRIG = proc(text=[prompt_for(proc, "x", ("image", "text"))], images=[[TINY]], max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
TRIGGER = (_TRIG["pixel_values"].to(dev), _TRIG["image_position_ids"].to(dev))


def text_tiny(q, layout, sizes):
    tb = proc(text=[prompt_for(proc, q, layout)], images=[[TINY] * len(sizes)], max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


def text_fast(q, sizes):
    """Two-pass / stock layout [image]*len(sizes) + [text] (scripts/52)."""
    s = prompt_for(proc, q, ("image",) * len(sizes) + ("text",)).replace(IMG, BOI + IMG + EOI)
    tb = proc.tokenizer([s], padding=True, return_tensors="pt")
    tb = {"input_ids": tb["input_ids"], "attention_mask": tb["attention_mask"],
          "mm_token_type_ids": torch.tensor(proc.create_mm_token_type_ids(tb["input_ids"]))}
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


AP_LAYOUT = ("image", "text", "image", "text")


def ap_ids(q):
    """Token ids (one image token per image) of the full single-turn sequence and of step 1's prefix.
    The prefix string ends right after the first question text; if the tokenizer merges across the
    cut, step 1 ends `back` tokens earlier so that its tokens are an exact prefix (asserted)."""
    s = prompt_for(proc, q, AP_LAYOUT).replace(IMG, BOI + IMG + EOI)
    i1 = s.index(IMG)
    qt = q + SUFFIX
    if s.find(qt, i1) < 0:
        qt = qt.strip()
    end = s.index(qt, i1) + len(qt)
    assert s.find(IMG, end) > 0, "second image must follow the first question"
    full = list(proc.tokenizer([s])["input_ids"][0])
    pre = list(proc.tokenizer([s[:end]])["input_ids"][0])
    back = 0
    while full[:len(pre)] != pre:
        pre, back = pre[:-1], back + 1
        assert back <= 3, f"no token-prefix found for {q!r}"
    assert pre.count(img_tok) == 1 and full.count(img_tok) == 2, (pre.count(img_tok), full.count(img_tok))
    return full, pre, back


def expand(ids, sizes):
    t = torch.tensor([ids])
    tb = {"input_ids": t, "attention_mask": torch.ones_like(t), "mm_token_type_ids": torch.tensor(proc.create_mm_token_type_ids([ids]))}
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


def ap_texts(q, n_page, n_band):
    """-> prefix inputs, full inputs, suffix inputs, P (expanded prefix length), back."""
    full, pre, back = ap_ids(q)
    tp, tf = expand(pre, [n_page]), expand(full, [n_page, n_band])
    P = tp["input_ids"].shape[1]
    assert P == len(pre) + n_page - 1
    assert torch.equal(tf["input_ids"][:, :P], tp["input_ids"]), "step 1 tokens are not an exact prefix of the full sequence"
    sfx = {k: v[:, P:] for k, v in tf.items()}
    return tp, tf, sfx, P, back


for _q, _sz in (("What is the total?", [260, 520]), ("Who signed the letter on page two?", [1081])):
    a, b = text_tiny(_q, ("image",) * len(_sz) + ("text",), _sz), text_fast(_q, _sz)
    assert all(torch.equal(a[k], b[k]) for k in TEXT), "text_fast differs from the processor's text"
for _q in ("What is the total?", "Who signed the letter on page two?"):
    full_, pre_, back_ = ap_ids(_q)
    a = text_tiny(_q, AP_LAYOUT, [260, 130])
    b = expand(full_, [260, 130])
    assert all(torch.equal(a[k], b[k]) for k in TEXT), "ap full text differs from the processor's text"
_s = prompt_for(proc, "What is the total?", AP_LAYOUT)
print("text paths == processor text (checked). ap template:", json.dumps(_s), flush=True)
meta["ap_template_example"] = _s


# ------------------------------------------------------------------ forwards
@torch.no_grad()
def run_fast(ti, feats, pix, cache=None, use_cache=False, stop_after=None):
    """scripts/52's stock / two-pass forward (fast prefill), with the full attention mask."""
    kw = {k: ti[k] for k in TEXT if k in ti}
    kw["pixel_values"], kw["image_position_ids"] = pix
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        with fast(stop_after):
            return model(**kw, past_key_values=cache, use_cache=use_cache)
    finally:
        inj.feats = None


@torch.no_grad()
def run_plain_full(ti, feats):
    kw = {k: ti[k] for k in TEXT if k in ti}
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        return model(**kw, pixel_values=TRIGGER[0], image_position_ids=TRIGGER[1], logits_to_keep=1)
    finally:
        inj.feats = None


@torch.no_grad()
def chunk(ti, feats, cache=None, use_cache=False, mode="plain", attn_mask=None):
    """One forward of a chunk of the single sequence. No attention mask by default (one un-padded
    sequence: the causal mask, offset by the cache, is built by transformers); `attn_mask` only for
    the F25 mask check. mode: plain | fast (24-41 on the last position) | fast29 (24-29 last, 30-41 skipped)."""
    kw = {"input_ids": ti["input_ids"], "mm_token_type_ids": ti["mm_token_type_ids"]}
    if attn_mask is not None:
        kw["attention_mask"] = attn_mask
    if feats is not None:
        kw["pixel_values"], kw["image_position_ids"] = TRIGGER
        inj.feats = [feats.reshape(-1, feats.shape[-1])]
    ctx = fast(None) if mode == "fast" else fast(29) if mode == "fast29" else contextlib.nullcontext()
    try:
        with ctx:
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
    """HF greedy generate, batch 1 -> (answer, ids, first-step logits)."""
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
    return {"maxp": float(t2[0]), "margin": float(t2[0] - t2[1]), "neg_entropy": -ent}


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


def timing_items():
    items = []
    for ds in SETS:
        seen, k = set(), 0
        for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
            if k >= args.timing_n: break
            if j % STRIDE[ds] != 0: continue
            img = ex["image"].convert("RGB")
            key = hashlib.md5(img.resize((32, 32)).tobytes()).hexdigest()
            if key in seen: continue
            seen.add(key)
            items.append({"ds": ds, "qid": str(ex["questionId"]), "img": img, "q": ex["question"], "size": list(img.size)})
            k += 1
    return items


class Q:
    """Per-question geometry and cached encodings."""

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


@torch.no_grad()
def prefix_pass(x, B, mode, use_cache=True, attn=False):
    page, pw, ph = x.page(B)
    tp, tf, sfx, P, back = ap_texts(x.q, pw * ph, x.n_band())
    ro.on = True
    try:
        out = chunk(tp, page, use_cache=use_cache, mode=mode)
    finally:
        ro.on = False
    s, k = one_band(cell_row_scores(att_rows(tp, pw, ph), ph, x.ch), x.cw)
    assert 2 * k * (x.Wp // 3) == x.n_band()
    return out, (s, k), tp, tf, sfx, P, back


# ======================================================================================= v2 helpers
REM = 0 if args.split == "test" else 1
GATE = json.load(open(args.gate))
assert GATE["signal"] == "neg_entropy"
TH = {int(B): v for B, v in GATE["T"].items()}
C2_TEXT = "Let me look at that part more closely."
ZOOM_NOTE = "The image above is a zoomed-in crop of part of the same page.\n"
VARIANTS = ("c1", "c2", "c3")
meta["gate"] = GATE["T"]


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
    """Suffix inputs (continuation + band image + text + generation prompt) to append to the cache of
    the stock prompt (c1, c2) or of the stock prompt + the first-look answer tokens (c3). Asserts that the
    stock prompt is an exact string prefix of the rendered conversation and (c1, c2) that its tokens are
    an exact token prefix."""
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
def decode_answer(cache, lg):
    """Greedy first-look answer on the cache; afterwards the cache holds every answer token except a
    final EOS (a non-EOS last token, reached at --max-new, is fed so the cache holds it too)."""
    pred, ids = greedy_from(cache, lg.view(1, 1, -1))
    if ids[-1] in EOS:
        a_ids = ids[:-1]
    else:
        model(input_ids=torch.tensor([[ids[-1]]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
        a_ids = ids
    return pred, ids, proc.decode(a_ids, skip_special_tokens=True).strip(), a_ids


@torch.no_grad()
def zoom_logits(x, cache, variant, band, answer=None, a_ids=None):
    S = x.band(*band)
    sfx = cont_inputs(x.q, variant, S.shape[0], answer, a_ids)
    return chunk(sfx, S, cache=cache, use_cache=True, mode="fast").logits


def questions(n):
    for ds in SETS:
        k = 0
        for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
            if k >= n: break
            if j % STRIDE[ds] != REM: continue
            k += 1
            yield ds, ex


# ======================================================================================= selftest
if args.mode == "selftest":
    items = timing_items()
    per = {ds: [it for it in items if it["ds"] == ds][:args.n] for ds in SETS}
    rows, fout = [], open(os.path.join(args.out, "selftest.jsonl"), "w")
    fout.write(json.dumps({"meta": meta}) + "\n")
    for ds in SETS:
        for it in per[ds]:
            x = Q(it["img"], it["q"])
            for B in args.pages:
                cache, lg, band, ti = step1(x, B)
                _, lg_nc, band_nc, _ = step1(x, B, use_cache=False)       # = the two-pass first look of scripts/52
                c0 = copy.deepcopy(cache)
                pred, ids, ans, a_ids = decode_answer(c0, lg)
                r = {"ds": ds, "qid": it["qid"], "B": B, "band": list(band), "band_twopass_live": list(band_nc),
                     "logits_equal": bool(torch.equal(lg, lg_nc)), "first_tok": int(lg.argmax()), "first_tok_nc": int(lg_nc.argmax()),
                     "answer": pred}
                for v in VARIANTS:
                    cv = c0 if v == "c3" else copy.deepcopy(cache)
                    lz = zoom_logits(x, cv, v, band, ans, a_ids)[0, -1]
                    # the same final token sequence as one plain forward without cache (rounding check)
                    r[f"zoom_tok_{v}"] = int(lz.argmax())
                    if v != "c3":
                        S = x.band(*band)
                        sfx = cont_inputs(x.q, v, S.shape[0])
                        full = {k_: torch.cat([ti[k_], sfx[k_]], 1) for k_ in ("input_ids", "mm_token_type_ids")}
                        lnc = chunk(full, torch.cat([x.page(B)[0], S], 0)).logits[0, -1]
                        r[f"zoom_tok_{v}_nocache"] = int(lnc.argmax())
                        r[f"d_{v}_nocache"] = maxdiff(lz, lnc)
                rows.append(r); fout.write(json.dumps(r) + "\n"); fout.flush()
                print(json.dumps(r), flush=True)
    fout.close()
    n = len({(r["ds"], r["qid"]) for r in rows})
    summ = {"pages": n, "checks": len(rows), "band_eq_twopass_live": sum(r["band"] == r["band_twopass_live"] for r in rows),
            "logits_equal_cache_vs_nocache_step1": sum(r["logits_equal"] for r in rows),
            "first_tok_eq": sum(r["first_tok"] == r["first_tok_nc"] for r in rows),
            **{f"zoom_{v}_cache_eq_nocache": sum(r[f"zoom_tok_{v}"] == r[f"zoom_tok_{v}_nocache"] for r in rows) for v in ("c1", "c2")},
            **{f"d_{v}_nocache_max": max(r[f"d_{v}_nocache"] for r in rows) for v in ("c1", "c2")},
            "c3_answer_text_retokenizes_to_ids": CONT_STATS, "example_c1": conv_str("What is the total?", "c1"),
            "example_c3": conv_str("What is the total?", "c3", "$24.74")}
    json.dump(summ, open(os.path.join(args.out, "selftest_summary.json"), "w"), indent=1)
    print("SELFTEST " + json.dumps(summ), flush=True)
    assert n >= min(50, 2 * args.n) and summ["band_eq_twopass_live"] == len(rows), "step-1 band differs from the live two-pass band"
    print("SELFTEST PASSED", flush=True)
    os._exit(0)


# ======================================================================================= eval
if args.mode == "eval":
    STORED = {(r["ds"], r["qid"]): r for r in map(json.loads, open(args.stored)) if "qid" in r} if args.split == "test" else {}
    STORED1 = {(r["ds"], r["qid"]): r for r in map(json.loads, open(args.stored_v1)) if "qid" in r} if args.split == "test" else {}
    VS = VARIANTS if args.split == "calib" else (args.variant,)
    assert VS[0] is not None, "--variant is required for the test split"
    path = os.path.join(args.out, "preds.jsonl")
    done = {(r["ds"], r["qid"]) for r in map(json.loads, open(path)) if "qid" in r} if os.path.exists(path) else set()
    fout = open(path, "a")
    if not done:
        fout.write(json.dumps({"meta": meta}) + "\n")
    t0, n_q, agg = time.time(), 0, {}
    for ds, ex in questions(args.n):
        qid = str(ex["questionId"])
        if (ds, qid) in done: continue
        golds = list(ex["answers"])
        x = Q(ex["image"].convert("RGB"), ex["question"])
        rec = {"ds": ds, "qid": qid, "answers": golds, "rows": {}}
        if args.split == "test":
            st, s1 = STORED[(ds, qid)], STORED1[(ds, qid)]
            assert st["answers"] == golds
            for N in (280, 560, 1120):
                rec["rows"][f"stock{N}_gen"] = dict(st["rows"][f"stock{N}"], source="gated_zoom")
            for B in args.pages:
                rec["rows"][f"ts_p{B}_f25_a{B}"] = dict(st["rows"][f"ts_p{B}_f25_a{B}"], source="gated_zoom")
                rec["rows"][f"ap_p{B}_skip"] = dict(s1["rows"][f"ap_p{B}_skip"], source="prefill_zoom_v1")
        with torch.no_grad():
            for B in args.pages:
                cache, lg, band, ti = step1(x, B)
                sig = signals(lg)
                c0 = copy.deepcopy(cache) if any(v != "c3" for v in VS) else None
                pred, ids, ans, a_ids = decode_answer(cache, lg)          # cache now holds prompt + answer
                gen_first = rec["rows"].get(f"stock{B}_gen", {}).get("gen_first_tok")
                rec["rows"][f"stock{B}_skip"] = {"pred": pred, "anls": anls(pred, golds), "first_tok": ids[0], **sig,
                                                 "band_start": band[0], "band_rows": band[1],
                                                 **({"first_eq_gen": ids[0] == gen_first,
                                                     "band_eq_twopass_stored": band[0] == rec["rows"][f"ts_p{B}_f25_a{B}"]["band_start"]}
                                                    if args.split == "test" else {})}
                for i, v in enumerate(VS):
                    cv = cache if v == "c3" else (c0 if i == len(VS) - 1 or all(w == "c3" for w in VS[i + 1:]) else copy.deepcopy(c0))
                    lz = zoom_logits(x, cv, v, band, ans, a_ids)
                    pz, idz = greedy_from(cv, lz)
                    nm = f"mt_p{B}" if args.split == "test" else f"mt_{v}_p{B}"
                    rec["rows"][nm] = {"pred": pz, "anls": anls(pz, golds), "variant": v, "first_tok": idz[0],
                                       "tokens": int(x.page(B)[1] * x.page(B)[2] + x.n_band()), "band_start": band[0]}
            if args.split == "test":
                c1120, lg1120, _, _ = step1(x, 1120)
                p1120, i1120 = greedy_from(c1120, lg1120.view(1, 1, -1))
                rec["rows"]["stock1120_skip"] = {"pred": p1120, "anls": anls(p1120, golds), "first_tok": i1120[0],
                                                 "pred_eq_gen": p1120 == rec["rows"]["stock1120_gen"]["pred"]}
                for B in args.pages:
                    rec["rows"][f"stock{B}_skip"]["pred_eq_gen"] = rec["rows"][f"stock{B}_skip"]["pred"] == rec["rows"][f"stock{B}_gen"]["pred"]
        fout.write(json.dumps(rec) + "\n"); fout.flush(); n_q += 1
        for nm, v in rec["rows"].items(): agg.setdefault((ds, nm), []).append(v["anls"])
        if n_q % 25 == 0:
            line = "; ".join(f"{l} {sum(v) / len(v):.3f}" for (d, l), v in agg.items() if d == ds)
            print(f"[{n_q}] {ds} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.2f} s/question, peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB) | {line}", flush=True)
    fout.close()
    print("FINAL " + "; ".join(f"{d}/{l} {sum(v) / len(v):.3f} (n={len(v)})" for (d, l), v in agg.items()), flush=True)
    print("CONT_STATS " + json.dumps(CONT_STATS), flush=True)
    print("DONE", flush=True)
    os._exit(0)


# ======================================================================================= timing
@torch.no_grad()
def t_stock(it, N, plain=False):
    t0 = sync()
    b = proc(text=[prompt_for(proc, it["q"], ("image", "text"))], images=[[it["img"]]], max_soft_tokens=N,
             pooling_kernel_size=3, return_tensors="pt").to(dev)
    t1 = sync()
    w, h = token_grid(b["image_position_ids"][0], 3)
    n = 9 * w * h
    T = encode_pool3(b["pixel_values"][:, :n], b["image_position_ids"][:, :n], 3 * w, 3 * h)
    t2 = sync()
    if plain:
        lg = run_plain_full(b, proj(T)).logits[0, -1]
    else:
        lg = run_fast(b, proj(T), (b["pixel_values"], b["image_position_ids"])).logits[0, -1]
    tok = int(lg.argmax())
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0}, tok, {"tokens": w * h, "prompt_tokens": int(b["input_ids"].shape[1])}


@torch.no_grad()
def t_twopass(it, B, s29=False):
    """scripts/52 t_policy with T = +inf (always zoom), no KV; s29: first pass stopped after layer 29 (no gate signal)."""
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
        out = run_fast(ti1, page, TRIGGER, stop_after=29 if s29 else None)
    finally:
        ro.on = False
    if not s29:
        signals(out.logits[0, -1])
    t3 = sync()
    Wt, Ht = aligned_size(img)
    Wp, cw, ch = Wt // 16, Wt // 96, Ht // 96
    s, k = one_band(cell_row_scores(att_rows(ti1, pw, ph), ph, ch), cw)
    bpv, bpos = band_crop(img, Wt, Ht, s, k)
    ti2 = text_fast(q, [pw * ph, 2 * k * (Wp // 3)])
    t4 = sync()
    S = proj(encode_pool3(bpv, bpos, Wp, 6 * k))[0]
    t5 = sync()
    tok = int(run_fast(ti2, torch.cat([page, S], 0), TRIGGER).logits[0, -1].argmax())
    t6 = sync()
    return ({"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "band_pre": t4 - t3, "band_vision": t5 - t4, "llm2": t6 - t5, "total": t6 - t0},
            tok, {"tokens": pw * ph + S.shape[0], "band_start": s, "band_rows": k, "prompt_tokens": int(ti2["input_ids"].shape[1])})


@torch.no_grad()
def t_ap(it, B, variant):
    """variant: cache (plain, all layers) | skip (prefill skip) | nocache (prefix pass for the band, then one plain forward)."""
    img, q = it["img"], it["q"]
    t0 = sync()
    ppv, ppos, pWp, pHp = page_pixels(img, B)
    pw, ph = pWp // 3, pHp // 3
    full, pre, back = ap_ids(q)
    tp = expand(pre, [pw * ph])
    t1 = sync()
    page = proj(encode_pool3(ppv, ppos, pWp, pHp))[0]
    t2 = sync()
    ro.on = True
    try:
        out = chunk(tp, page, use_cache=variant != "nocache", mode="fast29" if variant == "skip" else "plain")
    finally:
        ro.on = False
    t3 = sync()
    Wt, Ht = aligned_size(img)
    Wp, cw, ch = Wt // 16, Wt // 96, Ht // 96
    s, k = one_band(cell_row_scores(att_rows(tp, pw, ph), ph, ch), cw)
    bpv, bpos = band_crop(img, Wt, Ht, s, k)
    tf = expand(full, [pw * ph, 2 * k * (Wp // 3)])
    P = tp["input_ids"].shape[1]
    assert torch.equal(tf["input_ids"][:, :P], tp["input_ids"])
    t4 = sync()
    S = proj(encode_pool3(bpv, bpos, Wp, 6 * k))[0]
    t5 = sync()
    if variant == "nocache":
        lg = chunk(tf, torch.cat([page, S], 0)).logits
    else:
        sfx = {k_: v[:, P:] for k_, v in tf.items()}
        lg = chunk(sfx, S, cache=out.past_key_values, use_cache=True, mode="fast" if variant == "skip" else "plain").logits
    tok = int(lg[0, -1].argmax())
    t6 = sync()
    return ({"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "band_pre": t4 - t3, "band_vision": t5 - t4, "llm2": t6 - t5, "total": t6 - t0},
            tok, {"tokens": pw * ph + S.shape[0], "band_start": s, "band_rows": k, "prompt_tokens": int(tf["input_ids"].shape[1]),
                  "prefix_tokens": P, "prefix_backoff": back})


@torch.no_grad()
def t_mt(it, B, T, variant):
    """Multi-turn zoom as deployed: step 1 (stock prompt, cache, skip, read-out, gate signal); if the
    signal >= T answer from step 1 (first token = its argmax); else [c3: decode the first-look answer]
    continuation + band + text on the same cache. Stages: pre / vision / llm (step 1), decode1 (c3),
    band_pre (band choice, crop, resize, continuation text) / band_vision / llm2 (step 2)."""
    img, q = it["img"], it["q"]
    z = {"decode1": 0.0, "band_pre": 0.0, "band_vision": 0.0, "llm2": 0.0}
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
        return {**st, **z, "total": t3 - t0}, int(lg.argmax()), {"zoom": 0, "conf": c, "tokens": pw * ph}
    cache = out.past_key_values
    ans, a_ids, n_dec = None, None, 0
    if variant == "c3":
        _, ids, ans, a_ids = decode_answer(cache, lg)
        n_dec = len(ids)
    t3b = sync()
    Wt, Ht = aligned_size(img)
    Wp, cw, ch = Wt // 16, Wt // 96, Ht // 96
    s, k = one_band(cell_row_scores(att_rows(ti1, pw, ph), ph, ch), cw)
    bpv, bpos = band_crop(img, Wt, Ht, s, k)
    sfx = cont_inputs(q, variant, 2 * k * (Wp // 3), ans, a_ids)
    t4 = sync()
    S = proj(encode_pool3(bpv, bpos, Wp, 6 * k))[0]
    t5 = sync()
    tok = int(chunk(sfx, S, cache=cache, use_cache=True, mode="fast").logits[0, -1].argmax())
    t6 = sync()
    return ({**st, "decode1": t3b - t3, "band_pre": t4 - t3b, "band_vision": t5 - t4, "llm2": t6 - t5, "total": t6 - t0}, tok,
            {"zoom": 1, "conf": c, "tokens": pw * ph + S.shape[0], "band_start": s, "band_rows": k, "decode1_tokens": n_dec,
             "prompt_tokens": int(ti1["input_ids"].shape[1] + (len(a_ids) if a_ids is not None else 0) + sfx["input_ids"].shape[1])})


assert args.variant is not None, "--variant is required for timing"
items = timing_items()
print(f"{len(items)} pages; variant {args.variant}; thresholds {TH}", flush=True)
INF = float("inf")
SETTINGS = [(f"stock{N}", lambda it, N=N: t_stock(it, N)) for N in (280, 560, 1120)]
for B in args.pages:
    SETTINGS.append((f"ts_p{B}_f25_a{B}", lambda it, B=B: t_twopass(it, B)))
    SETTINGS.append((f"ap_p{B}_skip", lambda it, B=B: t_ap(it, B, "skip")))
    SETTINGS.append((f"mt_p{B}", lambda it, B=B: t_mt(it, B, INF, args.variant)))
    for tag in ("a", "b"):
        SETTINGS.append((f"mtg_p{B}_T{tag}", lambda it, B=B, tag=tag: t_mt(it, B, TH[B][tag], args.variant)))
for it in items[:args.warmup]:
    for _, fn in SETTINGS:
        fn(it)
print("timing settings: " + ", ".join(n for n, _ in SETTINGS) + f"; order {SETS}", flush=True)
fout = open(os.path.join(args.out, "raw.jsonl"), "w")
fout.write(json.dumps({"meta": meta}) + "\n")
t_start, agg = time.time(), {}
for i, it in enumerate(items):
    for name, fn in SETTINGS:
        runs = [fn(it) for _ in range(args.reps)]
        ms = {k_: statistics.median(r[0][k_] for r in runs) * 1000 for k_ in runs[0][0]}
        fout.write(json.dumps({"ds": it["ds"], "qid": it["qid"], "setting": name, "size": it["size"], "ms": ms,
                               "first_token": runs[0][1], "first_tokens_reps": [r[1] for r in runs], **(runs[0][2] or {})}) + "\n")
        agg.setdefault((it["ds"], name), []).append(ms)
    fout.flush()
    if (i + 1) % 10 == 0:
        print(f"{i + 1}/{len(items)} pages, {time.time() - t_start:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
fout.close()
for (ds, name), v in agg.items():
    print(f"{ds} {name}: total {sum(x['total'] for x in v) / len(v):.1f} ms, llm {sum(x['llm'] for x in v) / len(v):.1f} (n={len(v)})", flush=True)
print("CONT_STATS " + json.dumps(CONT_STATS), flush=True)
print("DONE", flush=True)
os._exit(0)
