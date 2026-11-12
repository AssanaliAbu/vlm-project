"""G1 oracle test for question-conditioned adaptive tokenization (2026-11-12).

Question: can FROZEN Gemma 4 E4B use a few sharp (Stock-560-level) tokens for the region that
holds the answer, on top of the blurry Stock-140 page, when a perfect selector picks the region?
No training. The region comes from OCR answer locations (scripts/17_ocr_answer_locations.py).

Geometry (verified in the hybrid pilot): the high-res token grid is exactly 2x the Stock-140
token grid per side, so every coarse cell maps to 4 fine tokens (6x6 high-res patches).

Settings, all on the same questions, non-thinking, greedy, same prompt and ANLS as before:
  coarse          the Stock-140 tokens (reference; identical to stock-140)
  fine_all        all fine tokens (reference; Stock-560-level, aligned grid)
  For each oracle region O in {box, row}  (box = answer cells + 1 cell around; row = the
  answer's token rows +/- 1 row, full width):
    inplace_O        coarse page with the region's cells replaced by their fine tokens, in raster order
    append_O         full coarse page as image 1 + the region's fine tokens as image 2
    only_O           only the region's fine tokens ("pass only the relevant ones")
    sparse_append_O  like append_O, but the fine tokens come from a ViT pass over ONLY the
                     region's patches (this is the version that saves vision compute)
    crop_O           coarse page as image 1 + a pixel crop of the region as image 2 (stock path)
    append_shift_O   control: same region shape moved to a wrong place
    append_qk_O      same number of cells chosen by raw q.k: cosine between the question's word
                     embeddings and the projected coarse tokens (no training)

Self-tests on the first items (abort on failure): injected coarse == stock-140 output; injected
fine_all == stock path on the high-res input; sparse encoding of ALL patches == the full pass.

Usage: python scripts/18_mixed_token_oracle.py --locs /workspace/data/val_locs.jsonl \
           --out /workspace/results/mixed_oracle [--n 0]
"""
import argparse, json, os, random, sys, time, types
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from merger.patch_gemma import set_pooling_kernel, token_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--locs", required=True)
ap.add_argument("--out", default="/workspace/results/mixed_oracle")
ap.add_argument("--n", type=int, default=0, help="located questions per dataset (0 = all)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID = "google/gemma-4-E4B-it"
SUFFIX = "\nAnswer the question using a single word or phrase."
proc = AutoProcessor.from_pretrained(MID)
tok = proc.tokenizer
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
model.requires_grad_(False)
set_pooling_kernel(model, 3)  # 3x3 pooling everywhere in this script
core, vt = model.model, model.model.vision_tower
img_tok = tok.convert_tokens_to_ids(proc.image_token)
dev = "cuda"

# --- inject our own image tokens instead of the model's vision path -------------------------
inject = {"feats": None}
_orig_gif = core.get_image_features


def _gif(pixel_values, image_position_ids=None, **kw):
    if inject["feats"] is None:
        return _orig_gif(pixel_values, image_position_ids, **kw)
    return types.SimpleNamespace(pooler_output=inject["feats"])  # list of [n_i, 2560]


core.get_image_features = _gif


def lev(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred, golds, tau=0.5):  # identical to the earlier eval scripts
    p = " ".join(pred.strip().lower().split())
    best = 0.0
    for g in golds:
        g = " ".join(g.strip().lower().split())
        if not g and not p: return 1.0
        nl = lev(p, g) / max(len(p), len(g), 1)
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best


def prompt_for(question, n_images):
    content = [{"type": "image"}] * n_images + [{"type": "text", "text": question + SUFFIX}]
    return proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                    tokenize=False, enable_thinking=False)


def batch(question, images):  # rule 6: both kwargs explicit on every call
    return proc(text=[prompt_for(question, len(images))], images=[images], max_soft_tokens=140,
                pooling_kernel_size=3, return_tensors="pt").to(dev)


def with_spans(b, sizes):
    """Copy of the text inputs with the i-th run of image tokens resized to sizes[i]."""
    ids = b["input_ids"][0]
    is_img = (ids == img_tok).tolist()
    runs, i = [], 0
    while i < len(is_img):
        if is_img[i]:
            j = i
            while j < len(is_img) and is_img[j]: j += 1
            runs.append((i, j)); i = j
        else:
            i += 1
    assert len(runs) == len(sizes), f"{len(runs)} image spans in the prompt, {len(sizes)} expected"
    out = {}
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key not in b: continue
        t, parts, last = b[key][0], [], 0
        for (s, e), n in zip(runs, sizes):
            parts += [t[last:s], t[s:s + 1].repeat(n)]; last = e
        out[key] = torch.cat(parts + [t[last:]])[None]
    return out


@torch.no_grad()
def encode(pv, pos):
    """Stock vision path: full ViT pass + 3x3 pooling. Returns [N, 768] tokens, row-major."""
    return vt(pixel_values=pv, pixel_position_ids=pos).last_hidden_state


@torch.no_grad()
def encode_sparse(pv, pos, fine_list, w_patches):
    """ViT pass over ONLY the 3x3 patch windows of the listed fine tokens [(fy, fx)], then the
    same average + sqrt(768) scale as the stock pooler. Returns [len(fine_list), 768]."""
    idx = torch.tensor([(3 * fy + dy) * w_patches + (3 * fx + dx)
                        for fy, fx in fine_list for dy in range(3) for dx in range(3)], device=dev)
    pv_s, pos_s = pv[:, idx], pos[:, idx]
    pad = torch.zeros(1, idx.numel(), dtype=torch.bool, device=dev)
    emb = vt.patch_embedder(pv_s, pos_s, pad)
    hs = vt.encoder(inputs_embeds=emb, attention_mask=~pad, pixel_position_ids=pos_s).last_hidden_state
    out = hs[0].float().reshape(len(fine_list), 9, -1).mean(1) * vt.pooler.root_hidden_size
    return out.to(emb.dtype)


@torch.no_grad()
def answer(text_inputs, real, feats=None, **extra):
    """Generate. With feats (list of [n, 768] token sets) the vision path is bypassed."""
    kw = dict(text_inputs)
    kw["pixel_values"], kw["image_position_ids"] = real["pixel_values"], real["image_position_ids"]
    kw.update(extra)
    inject["feats"] = None if feats is None else [core.embed_vision(inputs_embeds=f) for f in feats]
    try:
        o = model.generate(**kw, max_new_tokens=32, do_sample=False)
    finally:
        inject["feats"] = None
    return o[0, kw["input_ids"].shape[1]:].tolist()


def cells_from_boxes(boxes, w, h):
    m = torch.zeros(h, w, dtype=torch.bool)
    for x0, y0, x1, y1 in boxes:
        cx0, cx1 = min(int(x0 * w), w - 1), min(int(max(x1 * w - 1e-6, 0)), w - 1)
        cy0, cy1 = min(int(y0 * h), h - 1), min(int(max(y1 * h - 1e-6, 0)), h - 1)
        m[cy0:cy1 + 1, cx0:cx1 + 1] = True
    return m


def dilate(m):
    p = F.max_pool2d(m[None, None].float(), 3, stride=1, padding=1)[0, 0]
    return p > 0


def row_band(m):
    rows = dilate(m).any(1)
    return rows[:, None].expand_as(m).clone()


def shifted(m, seed):
    """Same shape at a wrong place: a random in-bounds translation with the least overlap."""
    ys, xs = m.nonzero(as_tuple=True)
    h, w = m.shape
    cands = []
    for dy in range(-int(ys.min()), h - int(ys.max())):
        for dx in range(-int(xs.min()), w - int(xs.max())):
            if dy == 0 and dx == 0: continue
            s = torch.zeros_like(m); s[ys + dy, xs + dx] = True
            cands.append((int((s & m).sum()), dy, dx))
    if not cands: return m.clone()
    best = min(c[0] for c in cands)
    _, dy, dx = random.Random(seed).choice([c for c in cands if c[0] == best])
    s = torch.zeros_like(m); s[ys + dy, xs + dx] = True
    return s


def topk_mask(score, r, shape):
    m = torch.zeros(shape[0] * shape[1], dtype=torch.bool)
    m[score.topk(min(r, score.numel())).indices.cpu()] = True
    return m.reshape(shape)


def auroc(score, mask):
    s, y = score.float().cpu(), mask.reshape(-1)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0: return None
    return float(((pos[:, None] > neg[None]).float().mean() + 0.5 * (pos[:, None] == neg[None]).float().mean()))


def fine_list(m):
    """Fine-token coordinates (fy, fx) of the selected coarse cells, raster order."""
    out = set()
    for cy, cx in m.nonzero().tolist():
        out |= {(2 * cy, 2 * cx), (2 * cy, 2 * cx + 1), (2 * cy + 1, 2 * cx), (2 * cy + 1, 2 * cx + 1)}
    return sorted(out)


def inplace_tokens(m, C, Fine, w):
    """Raster order over the page; a coarse row with selected cells becomes two rows in which
    selected cells contribute their 2 fine tokens and other cells their coarse token (top row only)."""
    out = []
    for cy in range(m.shape[0]):
        if not bool(m[cy].any()):
            out.append(C[cy * w:(cy + 1) * w]); continue
        top, bot = [], []
        for cx in range(w):
            if bool(m[cy, cx]):
                a = (2 * cy) * 2 * w + 2 * cx
                b = (2 * cy + 1) * 2 * w + 2 * cx
                top += [Fine[a], Fine[a + 1]]; bot += [Fine[b], Fine[b + 1]]
            else:
                top.append(C[cy * w + cx])
        out.append(torch.stack(top + bot))
    return torch.cat(out)


ALL_SETTINGS = ["coarse", "fine_all"] + [f"{p}_{o}" for o in ("box", "row") for p in
                                         ("inplace", "append", "only", "sparse_append", "crop", "append_shift", "append_qk")]
locs = {}
for r in map(json.loads, open(args.locs)):
    locs.setdefault(r["ds"], {})[r["idx"]] = r
done = set()
pred_path, meta_path = os.path.join(args.out, "preds.jsonl"), os.path.join(args.out, "meta.jsonl")
if os.path.exists(pred_path):
    done = {(r["ds"], r["qid"], r["setting"]) for r in map(json.loads, open(pred_path))}
fout, fmeta = open(pred_path, "a"), open(meta_path, "a")
t0, n_q, n_skip, n_tested = time.time(), 0, 0, 0

for ds in ["DocVQA", "InfographicVQA"]:
    want = locs.get(ds, {})
    if args.n: want = {i: want[i] for i in sorted(want)[: args.n]}
    if not want: continue
    last = max(want)
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
        if j > last: break
        if j not in want: continue
        loc = want[j]
        qid, question, golds = str(ex["questionId"]), ex["question"], list(ex["answers"])
        assert qid == loc["qid"], f"stream order changed: {qid} != {loc['qid']}"
        if all((ds, qid, st) in done for st in ALL_SETTINGS):  # finished in an earlier pass
            continue
        img = ex["image"].convert("RGB")
        b1 = batch(question, [img])                    # stock-140 input, one image
        hi = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt").to(dev)
        w, h = token_grid(b1["image_position_ids"][0], 3)
        if token_grid(hi["image_position_ids"][0], 3) != (2 * w, 2 * h):
            n_skip += 1; continue
        C = encode(b1["pixel_values"], b1["image_position_ids"])        # [w*h, 768]
        Fine = encode(hi["pixel_values"], hi["image_position_ids"])     # [4*w*h, 768]
        assert C.shape[0] == w * h and Fine.shape[0] == 4 * w * h
        b2 = batch(question, [img, img])               # two-image prompt (spans resized below)
        n_lo = int((b1["image_position_ids"][0] != -1).all(-1).sum())

        if n_tested < 3:  # self-tests
            stock = answer(b1, b1)
            ok1 = stock == answer(with_spans(b1, [w * h]), b1, [C])
            tb = with_spans(b1, [4 * w * h])
            ok2 = answer(tb, hi) == answer(tb, b1, [Fine])
            # sparse encoding of ALL patches must equal the full pass. Checked in fp32 (bf16 rounding
            # differs with sequence layout, so the bf16 numbers are printed for information only).
            allf = [(fy, fx) for fy in range(2 * h) for fx in range(2 * w)]
            relv = lambda a, b: (a.float() - b.float()).norm(dim=-1) / b.float().norm(dim=-1)
            rb = relv(encode_sparse(hi["pixel_values"], hi["image_position_ids"], allf, 6 * w), Fine)
            vt.float()
            r32 = relv(encode_sparse(hi["pixel_values"], hi["image_position_ids"], allf, 6 * w),
                       encode(hi["pixel_values"], hi["image_position_ids"]))
            vt.to(torch.bfloat16)
            rel = float(r32.max())
            print(f"[self-test {n_tested}] injected coarse == stock-140: {ok1} | injected fine_all == stock "
                  f"high-res path: {ok2} | sparse(all patches) vs full pass, rel L2: fp32 max {rel:.2e}; "
                  f"bf16 max {float(rb.max()):.2e}, median {float(rb.median()):.2e}", flush=True)
            if not (ok1 and ok2 and rel < 1e-3):
                print("SELF-TEST FAILED", flush=True); os._exit(1)
            n_tested += 1

        box = dilate(cells_from_boxes(loc["boxes"], w, h))
        row = row_band(cells_from_boxes(loc["boxes"], w, h))
        # raw q.k: cosine between question word embeddings and projected coarse tokens
        V = core.embed_vision(inputs_embeds=C).float()
        q_ids = torch.tensor(tok(question, add_special_tokens=False)["input_ids"], device=dev)
        E = model.get_input_embeddings()(q_ids).float()
        sim_raw = F.normalize(E, dim=-1) @ F.normalize(V, dim=-1).T
        sim_cen = F.normalize(E, dim=-1) @ F.normalize(V - V.mean(0, keepdim=True), dim=-1).T
        qk = sim_cen.max(0).values
        fmeta.write(json.dumps({"ds": ds, "qid": qid, "w": w, "h": h, "cells_box": int(box.sum()),
                                "cells_row": int(row.sum()), "n_answer_places": len(loc["boxes"]),
                                "auroc_qk_centered_max_vs_box": auroc(qk, box),
                                "auroc_qk_raw_max_vs_box": auroc(sim_raw.max(0).values, box),
                                "auroc_qk_centered_mean_vs_box": auroc(sim_cen.mean(0), box)}) + "\n")
        fmeta.flush()

        runs = [("coarse", lambda: (with_spans(b1, [w * h]), b1, [C], 0, 0)),
                ("fine_all", lambda: (with_spans(b1, [4 * w * h]), b1, [Fine], w * h, 36 * w * h))]
        for name, m in (("box", box), ("row", row)):
            fl = fine_list(m)
            fidx = torch.tensor([fy * 2 * w + fx for fy, fx in fl], device=dev)
            r = int(m.sum())

            def crop_inputs(m=m):
                ys, xs = m.nonzero(as_tuple=True)
                W0, H0 = img.size
                crop = img.crop((int(xs.min()) * W0 // w, int(ys.min()) * H0 // h,
                                 (int(xs.max()) + 1) * W0 // w, (int(ys.max()) + 1) * H0 // h))
                bc = batch(question, [img, crop])
                return bc, bc, None, r, int((bc["image_position_ids"][1] != -1).all(-1).sum())

            def shift_inputs(m=m, r=r):
                fs = fine_list(shifted(m, f"{ds}-{qid}-{name}"))
                return (with_spans(b2, [w * h, len(fs)]), b1,
                        [C, Fine[torch.tensor([fy * 2 * w + fx for fy, fx in fs], device=dev)]], r, 36 * r)

            def qk_inputs(m=m, r=r):
                fs = fine_list(topk_mask(qk, r, m.shape))
                return (with_spans(b2, [w * h, len(fs)]), b1,
                        [C, Fine[torch.tensor([fy * 2 * w + fx for fy, fx in fs], device=dev)]], r, 36 * r)

            runs += [
                (f"inplace_{name}", lambda m=m, r=r: (with_spans(b1, [w * h + 3 * r]), b1, [inplace_tokens(m, C, Fine, w)], r, 36 * r)),
                (f"append_{name}", lambda fidx=fidx, r=r: (with_spans(b2, [w * h, fidx.numel()]), b1, [C, Fine[fidx]], r, 36 * r)),
                (f"only_{name}", lambda fidx=fidx, r=r: (with_spans(b1, [fidx.numel()]), b1, [Fine[fidx]], r, 36 * r)),
                (f"sparse_append_{name}", lambda fl=fl, r=r: (with_spans(b2, [w * h, len(fl)]), b1,
                                                              [C, encode_sparse(hi["pixel_values"], hi["image_position_ids"], fl, 6 * w)], r, 36 * r)),
                (f"crop_{name}", crop_inputs),
                (f"append_shift_{name}", shift_inputs),
                (f"append_qk_{name}", qk_inputs),
            ]
        for setting, build in runs:
            if (ds, qid, setting) in done: continue
            text_inputs, real, feats, r, hi_patches = build()
            out_ids = answer(text_inputs, real, feats)
            pred = proc.decode(out_ids, skip_special_tokens=True).strip()
            fout.write(json.dumps({"setting": setting, "ds": ds, "qid": qid, "pred": pred,
                                   "anls": anls(pred, golds), "answers": golds,
                                   "n_image_tokens": int((text_inputs["input_ids"] == img_tok).sum()),
                                   "cells_selected": r, "lo_patches": n_lo, "hi_patches": hi_patches}) + "\n")
        fout.flush(); n_q += 1
        if n_q % 20 == 0:
            print(f"[{n_q}] {ds} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.1f} s/question)", flush=True)
fout.close(); fmeta.close()

# quick table (the full paired analysis runs offline: scripts/19_summarize_mixed.py)
rows = {}
for r in map(json.loads, open(pred_path)):
    rows.setdefault((r["ds"], r["setting"]), []).append(r)
print(f"\nquestions: {n_q}, skipped (grid not aligned): {n_skip}; git {os.environ.get('GIT_COMMIT', 'unknown')}")
for ds in ["DocVQA", "InfographicVQA"]:
    print(f"\n## {ds}")
    for (d, s), x in rows.items():
        if d == ds:
            print(f"{s:22s} n={len(x):4d} ANLS={sum(r['anls'] for r in x) / len(x):.3f} "
                  f"tokens={sum(r['n_image_tokens'] for r in x) / len(x):6.1f} "
                  f"patches={sum(r['lo_patches'] + r['hi_patches'] for r in x) / len(x):7.0f}")
print("DONE", flush=True)
os._exit(0)
