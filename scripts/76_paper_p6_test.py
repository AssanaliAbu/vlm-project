"""Paper P6: hidden-test submission files for DocVQA (RRC Task 1) and InfographicVQA (RRC Task 3) with the frozen
Gemma 4 E4B (2026-11-18; rule in notes/decisions.md, the three P6 entries of 2026-11-18, the amended one binding).
Nothing is trained or re-tuned. The method is P1's exactly: the model setup, crop-first band, text paths, forwards,
step 1, the c1 continuation and the timing functions are copied VERBATIM from scripts/58_paper_p1.py (the code that
ran P1); only the data source (test split), the set of rows and the drivers below are new.

Rows per question (no B = 280 zoom row on test):
  stock280_skip   skip-stock answer at B = 280 (dropped with --no280, drop order item 2)
  stock560_skip   skip-stock first look at B = 560: answer, first-answer-token entropy (gate signal), layer-29 band
  mt_p560         zoom continuation c1 on the SAME step-1 cache (= g100_p560), for every question
  stock1120_skip  skip-stock answer at B = 1120
The gated rows g25 / g50 / g75 _p560 are derived offline (scripts/77): zoom answer iff entropy > T, T from P1's
outputs/results/paper_p1/thresholds.json (asserted here: sha256 and B = 560 values 0.5930 / 0.0897 / 0.0047).
Non-thinking, greedy, 32 new tokens, max_soft_tokens explicit on every processor call (P1's code).
Modes:
  ids     the test splits' questionId sets, before any test row (no model): DocVQA test ids must equal the id set of
          notes/samples/docvqa_task1_example.json exactly (5,188); InfographicVQA test must have 3,288 questions;
          image counts reported (md5 of the stored image bytes). Exit code 3 if a check fails.
  smoke   the first --n (50) validation questions per set in stream order, the same four rows; every row compared
          with P1's stored predictions (outputs/results/paper_p1/eval/preds.jsonl). Gate: on P1's card type
          (RTX PRO 4500 Blackwell Server Edition) every answer and the B = 560 entropy must be equal; on any other
          card >= 48 / 50 equal answers per row and set and >= 48 / 50 equal gate decisions per threshold and set.
          Exit code 3 if the gate fails. Measures seconds per question for the cost projection.
  eval    the full TEST splits (InfoVQA 3,288, DocVQA 5,188), stream index j, qid asserted against the ids file;
          rows appended and flushed; resumes on (ds, j).
  timing  the seeded random TEST sample (outputs/results/paper_p6_test/timing_sample.json), P1's protocol: batch 1,
          PIL image -> first token, --warmup questions, median of --reps; settings stock280 / 560 / 1120 (skip
          path), mt_p560 and, with --real, g50r_p560 (the g50 gate executed for real). Resumes on (ds, j).
Usage: python scripts/76_paper_p6_test.py --mode eval --out DIR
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
ap.add_argument("--mode", required=True, choices=["ids", "smoke", "eval", "timing"])
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=None, help="smoke: first N validation questions per set (50); eval: limit per set")
ap.add_argument("--no280", action="store_true", help="drop order item 2: no stock280_skip row / setting")
ap.add_argument("--ids", default=None, help="eval / timing: ids/test_ids.json written by --mode ids")
ap.add_argument("--p1", default=os.path.join(ROOT, "outputs/results/paper_p1/eval/preds.jsonl"))
ap.add_argument("--thresholds", default=os.path.join(ROOT, "outputs/results/paper_p1/thresholds.json"))
ap.add_argument("--thresholds-sha", default="90b2d899a97f6327c2f88c53c2c14a2e91927b7e6fb73aa776dce36ff6e46521")
ap.add_argument("--example", default=os.path.join(ROOT, "notes/samples/docvqa_task1_example.json"))
ap.add_argument("--sample", default=os.path.join(ROOT, "outputs/results/paper_p6_test/timing_sample.json"))
ap.add_argument("--sample-n", type=int, default=300)
ap.add_argument("--real", action="store_true", help="timing: also g50r_p560 (the g50 gate executed for real)")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--threads", type=int, default=None)
ap.add_argument("--device-tag", default="a")
args = ap.parse_args()
SETS = ["InfographicVQA", "DocVQA"]
NVAL = {"InfographicVQA": 2801, "DocVQA": 5349}
NTEST = {"InfographicVQA": 3288, "DocVQA": 5188}
REPO, REV = "lmms-lab/DocVQA", "539088ef8a8ada01ac8e2e6d4e372586748a265e"   # hub head since 2024-04-18 (read 2026-11-18)
P1_CARD = "NVIDIA RTX PRO 4500 Blackwell Server Edition"
STOCK_PAGES = [560, 1120] if args.no280 else [280, 560, 1120]
os.makedirs(args.out, exist_ok=True)


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---- P1's thresholds (B = 560 only), asserted before anything else
_raw = open(args.thresholds, "rb").read()
THR_SHA = hashlib.sha256(_raw).hexdigest()
assert THR_SHA == args.thresholds_sha, f"thresholds sha256 {THR_SHA} != {args.thresholds_sha}"
THR560 = {g: float(v) for g, v in json.loads(_raw)["T"]["560"].items()}
assert {g: round(v, 4) for g, v in THR560.items()} == {"g25": 0.5930, "g50": 0.0897, "g75": 0.0047}, THR560
print(f"thresholds {args.thresholds} sha256 {THR_SHA}; B = 560: {THR560} (zoom iff entropy > T)", flush=True)


def gate(ent):
    return {g: bool(ent > T) for g, T in THR560.items()}


# ======================================================================================= ids (no model)
if args.mode == "ids":
    from datasets import Image as DImage
    ex_ids = [int(r["questionId"]) for r in json.load(open(args.example))]
    rep = {"repo": REPO, "revision": REV, "example_file": args.example, "example_sha256": sha_file(args.example),
           "example_n": len(ex_ids), "example_distinct": len(set(ex_ids)), "sets": {}}
    out = {"repo": REPO, "revision": REV, "sets": {}}
    ok = True
    for ds in SETS:
        st = load_dataset(REPO, ds, split="test", streaming=True, revision=REV).cast_column("image", DImage(decode=False))
        rows, ans_types = [], {}
        for j, ex in enumerate(st):
            q = ex["questionId"]
            md5 = hashlib.md5(ex["image"]["bytes"]).hexdigest()
            key = ex.get("image_url") if ds == "InfographicVQA" else f"{ex.get('ucsf_document_id')}|{ex.get('ucsf_document_page_no')}"
            a = ex.get("answers")
            ans_types[type(a).__name__ + ("" if not a else "_nonempty")] = ans_types.get(type(a).__name__ + ("" if not a else "_nonempty"), 0) + 1
            rows.append({"j": j, "qid": str(q), "img_md5": md5, "img_key": key})
        qids = [r["qid"] for r in rows]
        int_ok = all(str(int(q)) == q for q in qids)
        e = {"questions": len(rows), "distinct_qids": len(set(qids)), "qid_int_exact": int_ok,
             "images_md5": len({r["img_md5"] for r in rows}), "images_key": len({r["img_key"] for r in rows}),
             "answers_field": ans_types, "qid_min": min(int(q) for q in qids) if int_ok else None,
             "qid_max": max(int(q) for q in qids) if int_ok else None}
        e["count_ok"] = len(rows) == NTEST[ds] and e["distinct_qids"] == NTEST[ds] and int_ok
        if ds == "DocVQA":
            s_test, s_ex = {int(q) for q in qids} if int_ok else set(), set(ex_ids)
            e["equal_to_example_id_set"] = s_test == s_ex
            e["only_in_test"], e["only_in_example"] = len(s_test - s_ex), len(s_ex - s_test)
            e["pass"] = e["count_ok"] and e["equal_to_example_id_set"] and len(ex_ids) == NTEST[ds] == len(set(ex_ids))
        else:
            e["pass"] = e["count_ok"]
        ok &= e["pass"]
        rep["sets"][ds] = e
        out["sets"][ds] = rows
        print(ds, json.dumps(e), flush=True)
    rep["passed"] = bool(ok)
    json.dump(out, open(os.path.join(args.out, "test_ids.json"), "w"))
    json.dump(rep, open(os.path.join(args.out, "ids_report.json"), "w"), indent=1)
    print("IDS " + json.dumps(rep), flush=True)
    if not ok:
        print("IDS CHECK FAILED", flush=True)
        os._exit(3)
    print("IDS PASSED", flush=True)
    os._exit(0)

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
        "torch": torch.__version__, "transformers": __import__("transformers").__version__, "mode": args.mode, "args": vars(args),
        "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(), "trainable_params": n_train, "audio_params_removed": n_audio,
        "sliding_window": getattr(lm.config, "sliding_window", None), "first_kv_shared_layer": FIRST_SHARED, "eos": sorted(EOS),
        "gpu_mem_total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "weights_gb": torch.cuda.memory_allocated() / 2**30, "variant": "c1"}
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




# ------------------------------------------------------------------ P6 drivers (new; the method functions above are scripts/58's)
meta.update({"p6_rows": [f"stock{B}_skip" for B in STOCK_PAGES] + ["mt_p560"], "dataset": {"repo": REPO, "revision": REV},
             "thresholds_sha256": THR_SHA, "thresholds_560": THR560, "p1_card": P1_CARD})


def val_stream(ds):
    """(j, example) over the full validation set in stream order (as scripts/58; hub revision pinned)."""
    return enumerate(load_dataset(REPO, ds, split="validation", streaming=True, revision=REV))


def test_stream(ds):
    """(j, example) over the full TEST split in stream order (j = stream index; no answers)."""
    return enumerate(load_dataset(REPO, ds, split="test", streaming=True, revision=REV))


def write_meta(fout):
    fout.write(json.dumps({"meta": meta}) + "\n"); fout.flush()


@torch.no_grad()
def question_rows(x, golds=None):
    """The P6 rows of one question, computed exactly as scripts/58's eval loop (stock rows: greedy on the step-1
    cache; mt_p560: c1 on a copy of the B = 560 step-1 cache); no B = 280 zoom row."""
    rows = {}
    for B in STOCK_PAGES:
        if B == 1120:
            continue
        cache, lg, band, ti = step1(x, B)
        c0 = copy.deepcopy(cache) if B == 560 else None
        pred, ids = greedy_from(cache, lg.view(1, 1, -1))
        rows[f"stock{B}_skip"] = {"pred": pred, "first_tok": ids[0], "n_new": len(ids), **signals(lg),
                                  "band_start": band[0], "band_rows": band[1], "page_tokens": int(x.page(B)[1] * x.page(B)[2])}
        if B == 560:
            lz = zoom_logits(x, c0, band)
            pz, idz = greedy_from(c0, lz)
            rows["mt_p560"] = {"pred": pz, "first_tok": idz[0], "n_new": len(idz), "variant": "c1",
                               "tokens": int(x.page(B)[1] * x.page(B)[2] + x.n_band()), "band_start": band[0], "band_rows": band[1]}
    c1120, lg1120, _, _ = step1(x, 1120)
    p1120, i1120 = greedy_from(c1120, lg1120.view(1, 1, -1))
    rows["stock1120_skip"] = {"pred": p1120, "first_tok": i1120[0], "n_new": len(i1120), **signals(lg1120),
                              "page_tokens": int(x.page(1120)[1] * x.page(1120)[2])}
    if golds is not None:
        for v in rows.values():
            v["anls"] = anls(v["pred"], golds)
    return rows


# ======================================================================================= smoke (validation, against P1)
if args.mode == "smoke":
    n_per = args.n or 50
    P1 = {(r["ds"], r["j"]): r for r in map(json.loads, open(args.p1)) if "j" in r}
    path = os.path.join(args.out, "smoke.jsonl")
    fout = open(path, "w")
    write_meta(fout)
    recs, t_rows, t_wall0 = [], 0.0, time.time()
    for ds in SETS:
        for j, ex in val_stream(ds):
            if j >= n_per: break
            p1 = P1[(ds, j)]
            assert p1["qid"] == str(ex["questionId"]) and p1["question"] == ex["question"], f"{ds} j={j}: P1 row is another question"
            x = Q(ex["image"].convert("RGB"), ex["question"])
            t0 = sync()
            rows = question_rows(x, list(ex["answers"]))
            t_rows += sync() - t0
            cmp = {}
            for nm, v in rows.items():
                q = p1["rows"][nm]
                c = {"pred_eq": v["pred"] == q["pred"], "first_tok_eq": v["first_tok"] == q["first_tok"]}
                if "entropy" in v:
                    c.update({"entropy_eq": v["entropy"] == q["entropy"], "entropy_absdiff": abs(v["entropy"] - q["entropy"])})
                if "band_start" in v:
                    c["band_eq"] = [v["band_start"], v["band_rows"]] == [q["band_start"], q["band_rows"]]
                cmp[nm] = c
            g_new, g_p1 = gate(rows["stock560_skip"]["entropy"]), gate(p1["rows"]["stock560_skip"]["entropy"])
            cmp["gate560"] = {g: g_new[g] == g_p1[g] for g in THR560}
            rec = {"ds": ds, "j": j, "qid": p1["qid"], "rows": rows, "p1_preds": {nm: p1["rows"][nm]["pred"] for nm in rows}, "cmp": cmp}
            recs.append(rec); fout.write(json.dumps(rec) + "\n"); fout.flush()
    fout.close()
    exact_card = torch.cuda.get_device_name(0) == P1_CARD
    summ = {"gpu": torch.cuda.get_device_name(0), "p1_card": exact_card, "n_per_set": n_per, "per_set": {},
            "s_per_question_rows": t_rows / len(recs), "rows_seconds": t_rows, "questions": len(recs),
            "s_per_question_wall": (time.time() - t_wall0) / len(recs)}
    ok, exact = True, True
    for ds in SETS:
        R_ = [r for r in recs if r["ds"] == ds]
        e = {"n": len(R_)}
        for nm in R_[0]["rows"]:
            c = [r["cmp"][nm] for r in R_]
            e[nm] = {k: sum(z[k] for z in c) for k in ("pred_eq", "first_tok_eq") + (("entropy_eq",) if "entropy_eq" in c[0] else ())
                     + (("band_eq",) if "band_eq" in c[0] else ())}
            if "entropy_absdiff" in c[0]:
                e[nm]["entropy_absdiff_max"] = max(z["entropy_absdiff"] for z in c)
            e[nm]["mismatches"] = [{"j": r["j"], "qid": r["qid"], "p6": r["rows"][nm]["pred"], "p1": r["p1_preds"][nm]}
                                   for r in R_ if not r["cmp"][nm]["pred_eq"]]
            exact &= e[nm]["pred_eq"] == len(R_)
            ok &= e[nm]["pred_eq"] >= (len(R_) if exact_card else len(R_) - 2)
        e["gate560_eq"] = {g: sum(r["cmp"]["gate560"][g] for r in R_) for g in THR560}
        exact &= e["stock560_skip"]["entropy_eq"] == len(R_) and all(v == len(R_) for v in e["gate560_eq"].values())
        if exact_card:
            ok &= e["stock560_skip"]["entropy_eq"] == len(R_)
        ok &= all(v >= (len(R_) if exact_card else len(R_) - 2) for v in e["gate560_eq"].values())
        ok &= len(R_) == n_per
        summ["per_set"][ds] = e
    summ["criterion"] = ("P1's card type: every answer of the four rows and every B = 560 entropy equal to P1" if exact_card else
                         "other card: >= n - 2 (48 / 50) equal answers per row and set and >= n - 2 equal B = 560 gate decisions per threshold and set")
    summ["exact"], summ["passed"] = bool(exact), bool(ok)
    json.dump(summ, open(os.path.join(args.out, "smoke_summary.json"), "w"), indent=1)
    print("SMOKE " + json.dumps(summ), flush=True)
    if not ok:
        print("SMOKE GATE FAILED", flush=True)
        os._exit(3)
    print("SMOKE GATE PASSED", flush=True)
    os._exit(0)


def load_ids():
    assert args.ids, "--ids required"
    d = json.load(open(args.ids))
    assert d["revision"] == REV
    meta["ids_sha256"] = sha_file(args.ids)
    return {ds: {r["j"]: r for r in d["sets"][ds]} for ds in SETS}


# ======================================================================================= eval (test)
if args.mode == "eval":
    IDS = load_ids()
    path = os.path.join(args.out, "raw.jsonl")
    done = {(r["ds"], r["j"]) for r in map(json.loads, open(path)) if "j" in r} if os.path.exists(path) else set()
    fout = open(path, "a")
    write_meta(fout)                        # one meta line per (re)start, so every restart is logged with its commit
    t0, n_q, agg = time.time(), 0, {}
    for ds in SETS:
        n_seen = 0
        for j, ex in test_stream(ds):
            n_seen = j + 1
            if args.n is not None and j >= args.n: break
            if (ds, j) in done: continue
            idr = IDS[ds][j]
            assert idr["qid"] == str(ex["questionId"]), f"{ds} j={j}: qid {ex['questionId']} != ids file {idr['qid']}"
            x = Q(ex["image"].convert("RGB"), ex["question"])
            rows = question_rows(x)
            ent = rows["stock560_skip"]["entropy"]
            rec = {"ds": ds, "j": j, "qid": idr["qid"], "question": ex["question"], "size": list(x.img.size), "img_md5": idr["img_md5"],
                   "rows": rows, "entropy560": ent, "gate560": gate(ent)}
            fout.write(json.dumps(rec) + "\n"); fout.flush(); n_q += 1
            for g, f in rec["gate560"].items(): agg.setdefault((ds, g), []).append(f)
            if n_q % 25 == 0:
                line = "; ".join(f"{g} zoom {sum(v) / len(v):.3f}" for (d, g), v in agg.items() if d == ds)
                print(f"[{n_q}] {ds} j={j} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.3f} s/question, peak "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB) | {line}", flush=True)
        if args.n is None:
            assert n_seen == NTEST[ds], f"{ds}: test stream has {n_seen} questions, expected {NTEST[ds]}"
    fout.close()
    print("FINAL " + "; ".join(f"{d}/{g} zoom {sum(v) / len(v):.3f} (n={len(v)})" for (d, g), v in agg.items()), flush=True)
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


# ---- timing driver (scripts/58's, on the test sample; settings of the P6 entry)
IDS = load_ids()
SAMPLE = json.load(open(args.sample))
meta["sample_sha256"] = sha_file(args.sample)
assert SAMPLE["N"] == NTEST, f"timing sample drawn for {SAMPLE['N']}, test sets have {NTEST}"
assert all(len(IDS[ds]) == NTEST[ds] for ds in SETS)
SAMP = {ds: set(SAMPLE["j"][ds][:args.sample_n]) for ds in SETS}
INF = float("inf")
SETTINGS = [(f"stock{N}", lambda it, N=N: t_stock(it, N)) for N in STOCK_PAGES]
SETTINGS += [("mt_p560", lambda it: t_mt(it, 560, INF))]
if args.real:
    meta["g50_threshold_560"] = THR560["g50"]
    SETTINGS += [("g50r_p560", lambda it: t_mt(it, 560, -THR560["g50"]))]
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


for ds in SETS:
    for j, ex in test_stream(ds):
        if j not in SAMP[ds] or (ds, j) in done: continue
        assert IDS[ds][j]["qid"] == str(ex["questionId"])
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
