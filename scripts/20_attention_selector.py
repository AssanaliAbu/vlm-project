"""G2: is Gemma's own attention a usable region selector? (2026-11-12, no training)

Idea under test (notes/STATE.md, "Simpler mechanism"): Gemma reads the blurry Stock-140 page and
the question; at the last question token we read how much LLM attention each row of the page
gets; the most-attended rows are encoded sharply (ViT pass over those rows only) and appended
AFTER the question; then Gemma answers. Attention is causal, so in deployment this is one
streaming pass; here it is run as separate passes, which gives the same outputs.

Phase 1 (calibration): on the first half of the DocVQA located questions, measure for every LLM
layer how well row attention matches the oracle rows (AUROC), raw and relative to the attention
of the token right after the image (a free, streaming-valid version of ViCrop's relative
attention, arXiv 2502.17422), and choose the kind and the layer set.
Phase 2: on all located questions, run these settings (non-thinking, greedy, same prompt/ANLS):
  coarse               blurry page only (= stock-140)
  before_row_oracle    blurry page + sharp oracle band, band BEFORE the question (G1's sparse_append_row)
  after_row_oracle     same band AFTER the question (does the streaming placement work?)
  after_row_shift      control: the oracle band's shape at a wrong vertical position
  after_attn_topK      top-K rows by attention, K = number of oracle rows
  after_attn_top3      top-3 rows by attention
  after_attn_band3     best contiguous 3-row band by attention
  before_attn_band3    the same band placed before the question
  after_random_band3   control: a random contiguous 3-row band
  after_attn_mass50    adaptive: rows by descending attention until they hold 50% of the row
                       attention, at most 5 (the attention decides the token count)
Oracle rows come from OCR answer locations (outputs/answer_locs/val_locs.jsonl): answer rows +/- 1.
Results on the calibration half are flagged split="calib"; claims use split="test".

Usage: python scripts/20_attention_selector.py --locs outputs/answer_locs/val_locs.jsonl \
           --out /workspace/results/attn_selector [--n 0]
"""
import argparse, json, os, random, sys, time
import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from merger.mixed import (Injector, anls, auroc, batch, cells_from_boxes, encode, encode_sparse,  # noqa: E402
                          fine_list_rows, image_runs, rows_of, shifted_rows, with_spans)
from merger.patch_gemma import set_pooling_kernel, token_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--locs", required=True)
ap.add_argument("--out", default="/workspace/results/attn_selector")
ap.add_argument("--n", type=int, default=0, help="located questions per dataset (0 = all)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID = "google/gemma-4-E4B-it"
proc = AutoProcessor.from_pretrained(MID)
tok = proc.tokenizer
# eager attention so the LLM returns its attention weights
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda",
                                                       attn_implementation="eager").eval()
model.requires_grad_(False)
set_pooling_kernel(model, 3)
core, vt, dev = model.model, model.model.vision_tower, "cuda"
inj = Injector(model)
img_tok = tok.convert_tokens_to_ids(proc.image_token)
SETTINGS = ["coarse", "before_row_oracle", "after_row_oracle", "after_row_shift", "after_attn_topK",
            "after_attn_top3", "after_attn_band3", "before_attn_band3", "after_random_band3", "after_attn_mass50"]

locs = {}
for r in map(json.loads, open(args.locs)):
    locs.setdefault(r["ds"], {})[r["idx"]] = r
if args.n:
    locs = {ds: {i: v[i] for i in sorted(v)[: args.n]} for ds, v in locs.items()}
doc_idx = sorted(locs.get("DocVQA", {}))
CALIB = set(doc_idx[: len(doc_idx) // 2])  # first half of DocVQA; the rest and all InfoVQA are test


@torch.no_grad()
def answer(text_inputs, real, token_sets=None):
    kw = dict(text_inputs)
    kw["pixel_values"], kw["image_position_ids"] = real["pixel_values"], real["image_position_ids"]
    inj.feats = None if token_sets is None else inj.project(token_sets)
    try:
        o = model.generate(**kw, max_new_tokens=32, do_sample=False)
    finally:
        inj.feats = None
    return o[0, kw["input_ids"].shape[1]:].tolist()


@torch.no_grad()
def row_attention(b1, b_after, C, w, h):
    """LLM attention from two positions to the coarse image tokens, summed per page row.
    Returns (q_end [L, h], gen [L, h]) as distributions over rows, one per LLM layer.
    q_end is the last token that the one-image prompt shares with the prompt that has a second
    image appended after the question, so reading attention there is valid in a streaming pass:
    nothing after it has been seen. gen is the last prompt token (not streaming-valid; for
    information only)."""
    ti = with_spans(b1, [w * h], img_tok)
    ids = ti["input_ids"][0]
    s, e = image_runs(ids, img_tok)[0]
    ids2 = with_spans(b_after, [w * h, 4], img_tok)["input_ids"][0]
    n = min(ids.numel(), ids2.numel())
    diff = (ids[:n] != ids2[:n]).nonzero().flatten()
    q_end, gen = (int(diff[0]) if diff.numel() else n) - 1, ids.numel() - 1
    assert q_end >= e + 3, f"shared prefix ends {q_end - e + 1} tokens after the image: question not covered"
    inj.feats = inj.project([C])
    try:
        out = model(**ti, pixel_values=b1["pixel_values"], image_position_ids=b1["image_position_ids"],
                    output_attentions=True)
    finally:
        inj.feats = None
    att = out.attentions
    assert att is not None and att[0].shape[-1] == ids.numel(), "LLM attentions not returned"
    res = []
    for p in (q_end, gen, e):  # e = first token after the image: it has seen the page, not the question
        a = torch.stack([x[0, :, p, s:e].float().mean(0) for x in att])          # [L, w*h]
        r = a.reshape(len(att), h, w).sum(-1)
        res.append((r / r.sum(-1, keepdim=True).clamp_min(1e-9)).cpu())
    # relative attention (after ViCrop, arXiv 2502.17422, which divides by the attention under a
    # generic instruction to remove question-independent "register" attention). Here the reference
    # is the attention of the token right after the image, in the same pass, so it costs nothing
    # and stays valid in a streaming pass.
    rel = res[0] / res[2].clamp_min(1e-6)
    rel = rel / rel.sum(-1, keepdim=True).clamp_min(1e-9)
    return {"raw": res[0], "rel": rel, "gen": res[1]}, ti, q_end


def select_score(q_rows, layers):
    return q_rows[layers].mean(0)  # mean over the chosen layers of the row distributions


def band(score, k):
    h = score.numel(); k = min(k, h)
    start = int(torch.stack([score[i:i + k].sum() for i in range(h - k + 1)]).argmax())
    return list(range(start, start + k))


def stream(ds, want):
    last = max(want)
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
        if j > last: break
        if j in want:
            assert str(ex["questionId"]) == want[j]["qid"], "stream order changed"
            yield j, ex, want[j]


def prepare(ex, loc):
    img = ex["image"].convert("RGB")
    q = ex["question"]
    b1 = batch(proc, q, [img], ("image", "text"))
    hi = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt").to(dev)
    w, h = token_grid(b1["image_position_ids"][0], 3)
    if token_grid(hi["image_position_ids"][0], 3) != (2 * w, 2 * h):
        return None
    C = encode(vt, b1["pixel_values"], b1["image_position_ids"])
    oracle = rows_of(cells_from_boxes(loc["boxes"], w, h))
    b_after = batch(proc, q, [img, img], ("image", "text", "image"))
    return img, q, b1, hi, w, h, C, oracle, b_after


# ---------------- phase 1: choose the attention layers on the calibration half ----------------
t0 = time.time()
calib_rows = []  # ({"raw", "rel", "gen": [L, h]}, oracle [h])
for j, ex, loc in stream("DocVQA", {i: locs["DocVQA"][i] for i in CALIB}) if CALIB else []:
    pr = prepare(ex, loc)
    if pr is None: continue
    img, q, b1, hi, w, h, C, oracle, b_after = pr
    att, _, _ = row_attention(b1, b_after, C, w, h)
    calib_rows.append((att, oracle))
L = calib_rows[0][0]["raw"].shape[0]
mean = lambda x: sum(x) / max(len(x), 1)
per_layer = {kind: [mean([a for a in (auroc(att[kind][l], o) for att, o in calib_rows) if a is not None])
                    for l in range(L)] for kind in ("raw", "rel", "gen")}
cands, cand_auc = {}, {}
for kind in ("raw", "rel"):  # both are streaming-valid; "gen" is reported only
    order = sorted(range(L), key=lambda l: -per_layer[kind][l])
    for name, layers in (("best1", order[:1]), ("best3", order[:3]), ("best5", order[:5]), ("all", list(range(L)))):
        cands[f"{kind}:{name}"] = (kind, layers)
        cand_auc[f"{kind}:{name}"] = mean([a for a in (auroc(select_score(att[kind], layers), o)
                                                         for att, o in calib_rows) if a is not None])
choice = max(cand_auc, key=cand_auc.get)
KIND, LAYERS = cands[choice]
json.dump({"n_calib": len(calib_rows), "n_layers": L, "per_layer_auroc_q_end": per_layer["raw"],
           "per_layer_auroc_rel": per_layer["rel"], "per_layer_auroc_gen": per_layer["gen"],
           "candidates": {k: {"kind": v[0], "layers": v[1]} for k, v in cands.items()},
           "candidate_auroc": cand_auc, "chosen": choice, "chosen_kind": KIND, "chosen_layers": LAYERS},
          open(os.path.join(args.out, "calib.json"), "w"), indent=1)
print(f"[calibration] {len(calib_rows)} questions, {L} LLM layers, {time.time() - t0:.0f}s. Row AUROC by "
      f"candidate (raw = attention at the last question token, rel = divided by pre-question attention): "
      f"{({k: round(v, 3) for k, v in cand_auc.items()})}; chosen: {choice} {LAYERS}", flush=True)

# ---------------- phase 2: end to end ----------------
pred_path, meta_path = os.path.join(args.out, "preds.jsonl"), os.path.join(args.out, "meta.jsonl")
done = set()
if os.path.exists(pred_path):
    done = {(r["ds"], r["qid"], r["setting"]) for r in map(json.loads, open(pred_path))}
fout, fmeta = open(pred_path, "a"), open(meta_path, "a")
t0, n_q, n_skip, n_tested = time.time(), 0, 0, 0
for ds in ["DocVQA", "InfographicVQA"]:
    if not locs.get(ds): continue
    for j, ex, loc in stream(ds, locs[ds]):
        qid, golds = loc["qid"], list(ex["answers"])
        if all((ds, qid, s) in done for s in SETTINGS): continue
        pr = prepare(ex, loc)
        if pr is None:
            n_skip += 1; continue
        img, q, b1, hi, w, h, C, oracle, b_after = pr
        split = "calib" if (ds == "DocVQA" and j in CALIB) else "test"
        att, ti1, q_end = row_attention(b1, b_after, C, w, h)
        score = select_score(att[KIND], LAYERS)
        b_before = batch(proc, q, [img, img], ("image", "image", "text"))
        n_lo = int((b1["image_position_ids"][0] != -1).all(-1).sum())

        if n_tested < 3:  # self-tests: injection path, and the streaming assumption (same prefix)
            ok1 = answer(b1, b1) == answer(ti1, b1, [C])
            ta = with_spans(b_after, [w * h, 4], img_tok)["input_ids"][0]
            ok2 = bool((ta[: q_end + 1] == ti1["input_ids"][0][: q_end + 1]).all())
            e1 = image_runs(ti1["input_ids"][0], img_tok)[0][1]
            tail = tok.decode(ti1["input_ids"][0][max(e1, q_end - 5): q_end + 1])
            print(f"[self-test {n_tested}] injected coarse == stock-140: {ok1} | shared prefix with the "
                  f"band-after-question prompt: {ok2}, attention read {q_end - e1 + 1} tokens after the image, "
                  f"at the end of {tail!r}", flush=True)
            if not (ok1 and ok2):
                print("SELF-TEST FAILED", flush=True); os._exit(1)
            n_tested += 1

        K = int(oracle.sum())
        order_r = score.argsort(descending=True).tolist()
        cum, mass = 0.0, []
        for r in order_r[:5]:
            mass.append(r); cum += float(score[r])
            if cum >= 0.5: break
        rnd = random.Random(f"{ds}-{qid}-band")
        k3 = min(3, h); st = rnd.randrange(h - k3 + 1)
        sel = {"oracle": oracle.nonzero().flatten().tolist(),
               "shift": shifted_rows(oracle, f"{ds}-{qid}-rows").nonzero().flatten().tolist(),
               "topK": sorted(order_r[:K]), "top3": sorted(order_r[:3]), "band3": band(score, 3),
               "random_band3": list(range(st, st + k3)), "mass50": sorted(mass)}
        cache = {}

        def sharp(rows):
            key = tuple(rows)
            if key not in cache:
                cache[key] = encode_sparse(vt, hi["pixel_values"], hi["image_position_ids"], fine_list_rows(rows, w), 6 * w)
            return cache[key]

        plan = [("coarse", None, None), ("before_row_oracle", "before", "oracle"), ("after_row_oracle", "after", "oracle"),
                ("after_row_shift", "after", "shift"), ("after_attn_topK", "after", "topK"),
                ("after_attn_top3", "after", "top3"), ("after_attn_band3", "after", "band3"),
                ("before_attn_band3", "before", "band3"), ("after_random_band3", "after", "random_band3"),
                ("after_attn_mass50", "after", "mass50")]
        for setting, place, which in plan:
            if (ds, qid, setting) in done: continue
            if place is None:
                ti, sets, rows = ti1, [C], []
            else:
                rows = sel[which]; S = sharp(rows)
                ti = with_spans(b_before if place == "before" else b_after, [w * h, S.shape[0]], img_tok)
                sets = [C, S]
            pred = proc.decode(answer(ti, b1, sets), skip_special_tokens=True).strip()
            fout.write(json.dumps({"setting": setting, "ds": ds, "qid": qid, "split": split, "pred": pred,
                                   "anls": anls(pred, golds), "answers": golds, "rows": rows,
                                   "n_image_tokens": int((ti["input_ids"] == img_tok).sum()),
                                   "lo_patches": n_lo, "hi_patches": 36 * w * len(rows)}) + "\n")
        fout.flush()
        fmeta.write(json.dumps({"ds": ds, "qid": qid, "split": split, "w": w, "h": h, "oracle_rows": sel["oracle"],
                                "sel": {k: v for k, v in sel.items() if k != "oracle"},
                                "auroc_chosen": auroc(score, oracle),
                                "auroc_q_end_per_layer": [auroc(att["raw"][l], oracle) for l in range(L)],
                                "auroc_rel_per_layer": [auroc(att["rel"][l], oracle) for l in range(L)],
                                "auroc_gen_per_layer": [auroc(att["gen"][l], oracle) for l in range(L)],
                                "auroc_raw_all": auroc(att["raw"].mean(0), oracle),
                                "auroc_rel_all": auroc(att["rel"].mean(0), oracle),
                                "recall_topK": len(set(sel["topK"]) & set(sel["oracle"])) / max(K, 1),
                                "band3_overlap": len(set(sel["band3"]) & set(sel["oracle"])) / max(min(3, K), 1),
                                "random_band3_overlap": len(set(sel["random_band3"]) & set(sel["oracle"])) / max(min(3, K), 1)}) + "\n")
        fmeta.flush(); n_q += 1
        if n_q % 20 == 0:
            print(f"[{n_q}] {ds} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.1f} s/question)", flush=True)
fout.close(); fmeta.close()

rows = {}
for r in map(json.loads, open(pred_path)):
    rows.setdefault((r["ds"], r["split"], r["setting"]), []).append(r)
print(f"\nquestions: {n_q}, skipped (grid not aligned): {n_skip}; git {os.environ.get('GIT_COMMIT', 'unknown')}")
for (ds, split, s), x in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[0][1], SETTINGS.index(kv[0][2]))):
    print(f"{ds:15s} {split:5s} {s:20s} n={len(x):4d} ANLS={sum(r['anls'] for r in x) / len(x):.3f} "
          f"tokens={sum(r['n_image_tokens'] for r in x) / len(x):6.1f} rows={sum(len(r['rows']) for r in x) / len(x):.1f}")
print("DONE", flush=True)
os._exit(0)
