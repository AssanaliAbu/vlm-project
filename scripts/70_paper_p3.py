"""Paper P3 "more datasets": the single-prefill gated zoom of P1 (scripts/58_paper_p1.py, commit 4d34745) on
ChartQA test (2,500), TextVQA validation (5,000) and POPE adversarial (3,000), frozen Gemma 4 E4B (2026-11-17;
rule and procedure in notes/decisions.md, "P3 more datasets", 17:50 UTC, fixed before results). Nothing is trained
or fitted: the gate thresholds are P1's file outputs/results/paper_p1/thresholds.json, unchanged.

The method code (crop-first band, forwards, c1 continuation, step 1, zoom) is copied from scripts/58 unchanged;
what differs is the data and the text of the user turn: each task's lmms-eval default prompt, verbatim
(scripts/70_lmms_metrics.py, lmms-eval commit c26b6b27), used for the stock prompt and for the zoom turn alike,
and each task's lmms-eval metric in place of ANLS. Every row stores the image key (TextVQA image_id, POPE
image_source, ChartQA the md5 of the stored image bytes; the md5 is stored for every question) for the
cluster bootstrap.
Modes:
  selftest  the first --n distinct images per set (stream order) x B in {280, 560} (+ 1120 generate check): the
            P1 checks (bitwise layer-24..41, step-1 band == two-pass read-out, skip-stock vs `generate` first
            token >= 90% per budget) and the hand-checked metric cases.
  eval      per set (--sets), stream index j: skip-stock answer + first-token entropy at 280 / 560 / 1120, band,
            always-zoom answer mt_p280 / mt_p560; per-question score with the task metric. Resumes on (ds, j).
  timing    the seeded random sample (timing_sample.json), batch 1, PIL image -> first token of the final answer,
            P2 protocol: stock280/560/1120, mt_p280, mt_p560, g50r_p280, g50r_p560. Resumes on (ds, j).
Usage: python scripts/70_paper_p3.py --mode eval --sets ChartQA --out DIR
"""
import argparse, copy, hashlib, io, json, math, os, random, statistics, sys, time
from importlib import import_module

import torch
from datasets import Image as HFImage, load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from merger.fovea import band_cells  # noqa: E402
from merger.mixed import Injector, image_runs, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill, Readout  # noqa: E402
M = import_module("70_lmms_metrics")

ALL_SETS = ["ChartQA", "TextVQA", "POPE"]
# (hub path, config, split, revision = the dataset repo sha read on 2026-11-17, expected rows); as the lmms-eval yaml files
DSPEC = {"ChartQA": ("lmms-lab-encoder/ChartQA", None, "test", "9e63b7df1592a1c2158e735cc1725454aef0d6d9", 2500),
         "TextVQA": ("lmms-lab-encoder/textvqa", None, "validation", "9c0699cd19768ac5ab97568f6b3cbac4c0062884", 5000),
         "POPE": ("lmms-lab-encoder/POPE", "Full", ["adversarial", "popular", "random"], "4db1276663dfa5eb8ad16a52d24c31a09e470896", 9000)}
# POPE (amendment of 2026-11-17 19:20 UTC): the three splits in ONE stream, in the order adversarial, popular, random, so that
# j = 3000 * split_index + the index within the split; j < 3000 is the adversarial split exactly as before the amendment
# (the committed timing sample of adversarial indices stays valid). A cut keeps the first --n of EACH split.
POPE_SPLIT_N = 3000
ID_FIELD = {"ChartQA": None, "TextVQA": "image_id", "POPE": "image_source"}
QID_FIELD = {"ChartQA": None, "TextVQA": "question_id", "POPE": "question_id"}

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["selftest", "eval", "timing"])
ap.add_argument("--out", required=True)
ap.add_argument("--sets", nargs="+", default=ALL_SETS, choices=ALL_SETS)
ap.add_argument("--n", type=int, default=None, help="selftest: distinct images per set (20); eval: first N questions per set (smoke; POPE drop item 2: 1500)")
ap.add_argument("--pages", type=int, nargs="+", default=[280, 560])
ap.add_argument("--sample", default=os.path.join(ROOT, "outputs/results/paper_p3/timing_sample.json"))
ap.add_argument("--sample-n", type=int, default=300)
ap.add_argument("--pope-cut", action="store_true", help="timing: POPE cut to its first 1,500 (drop item 2): use the sample's j_pope_cut")
ap.add_argument("--thresholds", default=None, help="timing: P1's thresholds.json (g50 executed for real)")
ap.add_argument("--thresholds-sha", default=None)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--threads", type=int, default=None)
ap.add_argument("--device-tag", default="a")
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
        "torch": torch.__version__, "transformers": __import__("transformers").__version__, "mode": args.mode, "args": vars(args),
        "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(), "trainable_params": n_train, "audio_params_removed": n_audio,
        "sliding_window": getattr(lm.config, "sliding_window", None), "first_kv_shared_layer": FIRST_SHARED, "eos": sorted(EOS),
        "gpu_mem_total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "weights_gb": torch.cuda.memory_allocated() / 2**30, "variant": "c1", "datasets": DSPEC,
        "lmms_eval_commit": "c26b6b2713c3ec155962ff990f956bf78e0efe45", "prompts": M.DEFAULT_KWARGS,
        "metrics_module_sha256": hashlib.sha256(open(os.path.join(ROOT, "scripts", "70_lmms_metrics.py"), "rb").read()).hexdigest()}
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


# ------------------------------------------------------------------ data (lmms-eval datasets, pinned revisions, image bytes kept for the key)
def stream(ds, want=None):
    path, name, split, rev, _ = DSPEC[ds]
    if isinstance(split, list):
        for si, sp in enumerate(split):
            for j, ex, img, md5, key in _stream1(ds, path, name, sp, rev, want, si * POPE_SPLIT_N):
                ex["_split"] = sp
                yield j, ex, img, md5, key
    else:
        yield from _stream1(ds, path, name, split, rev, want, 0)


def _stream1(ds, path, name, split, rev, want, off):
    """(j, doc, img, md5, key) over the full split in stream order; doc = the row without the image. The image is
    decoded as datasets' Image feature does (PIL.Image.open on the stored bytes), then .convert('RGB') as the task's
    doc_to_visual (only for j in `want` if given (a set or a predicate), else None). key = ID_FIELD if present, else the md5 of the bytes."""
    d = load_dataset(path, name, split=split, streaming=True, revision=rev).cast_column("image", HFImage(decode=False))
    for j0, ex in enumerate(d):
        j = off + j0
        b = ex.pop("image")["bytes"]
        md5 = hashlib.md5(b).hexdigest()
        ok = want is None or (want(j) if callable(want) else j in want)
        img = Image.open(io.BytesIO(b)).convert("RGB") if ok else None
        idf = ID_FIELD[ds]
        key = str(ex[idf]) if idf and ex.get(idf) not in (None, "") else md5
        yield j, ex, img, md5, key


def qid_of(ds, j, doc):
    f = QID_FIELD[ds]
    if ds == "POPE":
        return f"{doc['_split']}-{doc[f]}"          # question_id repeats across the three splits
    return str(doc[f]) if f else f"chartqa-test-{j}"


def gold_of(ds, doc):
    return {"ChartQA": lambda: {"answer": doc["answer"], "type": doc["type"]}, "TextVQA": lambda: {"answers": list(doc["answers"])},
            "POPE": lambda: {"answer": doc["answer"], "category": doc.get("category"), "split": doc["_split"]}}[ds]()


def write_meta(fout):
    fout.write(json.dumps({"meta": meta}) + "\n"); fout.flush()


# ======================================================================================= selftest
if args.mode == "selftest":
    mc = M.check()
    print("METRIC CASES " + json.dumps(mc, default=str), flush=True)
    n_per = args.n or 20
    items = []
    for ds in args.sets:
        seen = set()
        for j, doc, img, md5, key in stream(ds):
            if len(seen) >= n_per: break
            if md5 in seen: continue
            seen.add(md5)
            items.append({"ds": ds, "j": j, "qid": qid_of(ds, j, doc), "img": img, "q": M.doc_text(ds, doc)})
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
                _, lg_nc, band_nc, _ = step1(x, B, use_cache=False)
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
    summ = {"pages": len(items), "pages_per_set": {d: sum(i["ds"] == d for i in items) for d in args.sets}, "checks": len(rows),
            "metric_cases": mc, "per_budget": {}}
    ok = not mc["failed"]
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
            # P1's criteria: (i) bitwise on every check; (ii) band equal on every check; (iii) first token == generate on >= 90%
            e["pass"] = (e["bitwise_full_c1"] == e["n"] and e["bitwise_stock"] == e["n"] and e["band_eq_twopass_live"] == e["n"]
                         and e["first_tok_skip_eq_gen"] >= math.ceil(0.9 * e["n"]))
            ok &= e["pass"]
        summ["per_budget"][str(B)] = e
    summ["example_c1"] = meta["c1_template_example"]
    summ["passed"] = bool(ok and len(items) >= len(args.sets) * min(n_per, 15))
    json.dump(summ, open(os.path.join(args.out, "selftest_summary.json"), "w"), indent=1, default=str)
    print("SELFTEST " + json.dumps(summ, default=str), flush=True)
    assert summ["passed"], "selftest failed"
    print("SELFTEST PASSED", flush=True)
    os._exit(0)


def scored(ds, doc, pred):
    s = M.score(ds, doc, pred)
    return {"score": s.pop("score"), **{k: v for k, v in s.items() if k not in ("gt", "split")}}


# ======================================================================================= eval
if args.mode == "eval":
    path = os.path.join(args.out, "preds.jsonl")
    done = {(r["ds"], r["j"]) for r in map(json.loads, open(path)) if "j" in r} if os.path.exists(path) else set()
    fout = open(path, "a")
    write_meta(fout)
    t0, n_q, agg = time.time(), 0, {}
    for ds in args.sets:
        n_seen = 0
        cut = (lambda j: args.n is not None and j % POPE_SPLIT_N >= args.n) if ds == "POPE" else (lambda j: False)
        for j, doc, img, md5, key in stream(ds, want=lambda j, ds=ds, cut=cut: (ds, j) not in done and not cut(j)):
            n_seen = j + 1
            if args.n is not None and ds != "POPE" and j >= args.n: break
            if (ds, j) in done or cut(j): continue
            text = M.doc_text(ds, doc)
            x = Q(img, text)
            rec = {"ds": ds, "j": j, "split": doc.get("_split"), "qid": qid_of(ds, j, doc), "image_key": key, "image_md5": md5,
                   "image_id": str(doc[ID_FIELD[ds]]) if ID_FIELD[ds] else None, "question": doc["question"], "text": text,
                   "gold": gold_of(ds, doc), "size": list(img.size), "rows": {}}
            with torch.no_grad():
                for B in args.pages:
                    cache, lg, band, ti = step1(x, B)
                    c0 = copy.deepcopy(cache)
                    pred, ids = greedy_from(cache, lg.view(1, 1, -1))
                    rec["rows"][f"stock{B}_skip"] = {"pred": pred, **scored(ds, doc, pred), "first_tok": ids[0], "n_new": len(ids), **signals(lg),
                                                     "band_start": band[0], "band_rows": band[1], "page_tokens": int(x.page(B)[1] * x.page(B)[2])}
                    lz = zoom_logits(x, c0, band)
                    pz, idz = greedy_from(c0, lz)
                    rec["rows"][f"mt_p{B}"] = {"pred": pz, **scored(ds, doc, pz), "first_tok": idz[0], "n_new": len(idz), "variant": "c1",
                                               "tokens": int(x.page(B)[1] * x.page(B)[2] + x.n_band()), "band_start": band[0], "band_rows": band[1]}
                c1120, lg1120, _, _ = step1(x, 1120)
                p1120, i1120 = greedy_from(c1120, lg1120.view(1, 1, -1))
                rec["rows"]["stock1120_skip"] = {"pred": p1120, **scored(ds, doc, p1120), "first_tok": i1120[0], "n_new": len(i1120), **signals(lg1120),
                                                 "page_tokens": int(x.page(1120)[1] * x.page(1120)[2])}
            fout.write(json.dumps(rec) + "\n"); fout.flush(); n_q += 1
            for nm, v in rec["rows"].items(): agg.setdefault((ds, nm), []).append(v["score"])
            if n_q % 25 == 0:
                line = "; ".join(f"{l} {sum(v) / len(v):.3f}" for (d, l), v in agg.items() if d == ds)
                print(f"[{n_q}] {ds} j={j} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.3f} s/question, peak "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB) | {line}", flush=True)
        if args.n is None:
            assert n_seen == DSPEC[ds][4], f"{ds}: stream has {n_seen} questions, expected {DSPEC[ds][4]}"
    fout.close()
    print("FINAL " + "; ".join(f"{d}/{l} {sum(v) / len(v):.3f} (n={len(v)})" for (d, l), v in agg.items()), flush=True)
    print(f"EVAL s/question {(time.time() - t0) / max(n_q, 1):.3f} over {n_q}", flush=True)
    print("DONE", flush=True)
    os._exit(0)


# ======================================================================================= timing (scripts/58)
@torch.no_grad()
def t_stock(it, N):
    t0 = sync()
    b = proc(text=[prompt_text(it["q"], ("image", "text"))], images=[[it["img"]]], max_soft_tokens=N,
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
SAMP = {ds: set((SAMPLE["j_pope_cut"] if (ds == "POPE" and args.pope_cut) else SAMPLE["j"][ds])[:args.sample_n]) for ds in args.sets}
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
print(f"timing: sample {args.sample} (sha {meta['sample_sha256'][:12]}), {args.sample_n} per set, pope_cut {args.pope_cut}; settings "
      + ", ".join(n for n, _ in SETTINGS), flush=True)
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
        fout.write(json.dumps({"ds": it["ds"], "j": it["j"], "qid": it["qid"], "image_key": it["key"], "setting": name, "size": it["size"], "ms": ms,
                               "first_token": runs[0][1], "first_tokens_reps": [r[1] for r in runs],
                               "zoom_reps": [r[2].get("zoom") for r in runs], **(runs[0][2] or {})}) + "\n")
        agg.setdefault((it["ds"], name), []).append(ms["total"])
    fout.flush()
    n_done += 1
    if n_done % 10 == 0:
        print(f"{n_done} questions timed, {time.time() - t_start:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


for ds in args.sets:
    need = SAMP[ds] - {j for d, j in done if d == ds}
    if not need: continue
    for j, doc, img, md5, key in stream(ds, want=need):
        if j > max(need): break
        if j not in need: continue
        it = {"ds": ds, "j": j, "qid": qid_of(ds, j, doc), "key": key, "img": img, "q": M.doc_text(ds, doc), "size": list(img.size)}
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
for (ds, name), v in agg.items():
    print(f"{ds} {name}: total {sum(v) / len(v):.1f} ms (n={len(v)})", flush=True)
print("DONE", flush=True)
os._exit(0)
