"""G2b: attention-selected sharp rows placed BEFORE the question, with the missing controls.

G2 (scripts/20, results 2026-11-12) showed that Gemma's attention locates the answer rows
(row AUROC 0.83 DocVQA / 0.66 InfoVQA held out) but that sharp rows appended AFTER the question
are read clearly worse than rows placed BEFORE it (oracle: -0.074 pooled). This run tests the
before-placement design properly, on the same located questions and the same calibration split:
  coarse                blurry page only
  before_row_oracle     oracle band before the question (ceiling)
  before_random_band3   control: random contiguous 3-row band before the question
  before_qend_band3     band chosen from attention at the last question token (G2's selector)
  before_gen_band3      band chosen from attention at the last prompt token (PRIMARY; with rows
                        before the question a second pass is needed anyway, so the better
                        read-out position can be used; this is ViCrop's read-out position)
  before_gen_top3       top-3 rows, same read-out
  before_gen_mass50     adaptive number of rows (50% of the row attention, at most 5)
  before_gen_band5      wider band (5 rows)
  repeatq_row_oracle    one-pass layout: page, question, oracle band, question repeated
  repeatq_qend_band3    same layout, band from attention at the last question token
Layers and kind (raw or relative to the pre-question token) are chosen on the calibration half
(first half of the DocVQA located questions), separately for the two read-out positions.
Non-thinking, greedy, same prompt and ANLS; eager attention.

Usage: python scripts/24_attention_placement.py --locs outputs/answer_locs/val_locs.jsonl \
           --out /workspace/results/attn_placement [--n 0]
"""
import argparse, json, os, random, sys, time
import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from merger.mixed import (Injector, anls, auroc, batch, cells_from_boxes, encode, encode_sparse,  # noqa: E402
                          fine_list_rows, row_attention, rows_of, select_rows, with_spans)
from merger.patch_gemma import set_pooling_kernel, token_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--locs", required=True)
ap.add_argument("--out", default="/workspace/results/attn_placement")
ap.add_argument("--n", type=int, default=0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID = "google/gemma-4-E4B-it"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda",
                                                       attn_implementation="eager").eval()
model.requires_grad_(False)
set_pooling_kernel(model, 3)
vt, dev = model.model.vision_tower, "cuda"
inj = Injector(model)
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
PLAN = [("coarse", None, None), ("before_row_oracle", "before", "oracle"), ("before_random_band3", "before", "random_band3"),
        ("before_qend_band3", "before", "qend_band3"), ("before_gen_band3", "before", "gen_band3"),
        ("before_gen_top3", "before", "gen_top3"), ("before_gen_mass50", "before", "gen_mass50"),
        ("before_gen_band5", "before", "gen_band5"), ("repeatq_row_oracle", "repeat", "oracle"),
        ("repeatq_qend_band3", "repeat", "qend_band3")]
LAYOUT = {"before": ("image", "image", "text"), "repeat": ("image", "text", "image", "text")}

locs = {}
for r in map(json.loads, open(args.locs)):
    locs.setdefault(r["ds"], {})[r["idx"]] = r
if args.n:
    locs = {ds: {i: v[i] for i in sorted(v)[: args.n]} for ds, v in locs.items()}
doc_idx = sorted(locs.get("DocVQA", {}))
CALIB = set(doc_idx[: len(doc_idx) // 2])


@torch.no_grad()
def answer(text_inputs, real, token_sets):
    kw = dict(text_inputs)
    kw["pixel_values"], kw["image_position_ids"] = real["pixel_values"], real["image_position_ids"]
    inj.feats = inj.project(token_sets)
    try:
        o = model.generate(**kw, max_new_tokens=32, do_sample=False)
    finally:
        inj.feats = None
    return proc.decode(o[0, kw["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def stream(ds, want):
    last = max(want)
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
        if j > last: break
        if j in want:
            assert str(ex["questionId"]) == want[j]["qid"], "stream order changed"
            yield j, ex, want[j]


def prepare(ex, loc):
    img, q = ex["image"].convert("RGB"), ex["question"]
    b1 = batch(proc, q, [img], ("image", "text"))
    hi = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt").to(dev)
    w, h = token_grid(b1["image_position_ids"][0], 3)
    if token_grid(hi["image_position_ids"][0], 3) != (2 * w, 2 * h):
        return None
    C = encode(vt, b1["pixel_values"], b1["image_position_ids"])
    oracle = rows_of(cells_from_boxes(loc["boxes"], w, h))
    b_after = batch(proc, q, [img, img], ("image", "text", "image"))
    att, ti1, _ = row_attention(model, inj, b1, b_after, C, w, h, img_tok)
    return img, q, b1, hi, w, h, C, oracle, att, ti1


mean = lambda x: sum(x) / max(len(x), 1)
t0, calib = time.time(), []
for j, ex, loc in stream("DocVQA", {i: locs["DocVQA"][i] for i in CALIB}):
    pr = prepare(ex, loc)
    if pr is not None:
        calib.append((pr[8], pr[7]))
L = calib[0][0]["raw"].shape[0]
chosen, report = {}, {}
for pos, kinds in (("qend", ("raw", "rel")), ("gen", ("gen", "relgen"))):
    cand = {}
    for kind in kinds:
        per = [mean([a for a in (auroc(att[kind][l], o) for att, o in calib) if a is not None]) for l in range(L)]
        order = sorted(range(L), key=lambda l: -per[l])
        for name, layers in (("best1", order[:1]), ("best3", order[:3]), ("best5", order[:5])):
            cand[f"{kind}:{name}"] = (kind, layers, mean([a for a in (auroc(att[kind][layers].mean(0), o)
                                                                      for att, o in calib) if a is not None]))
    best = max(cand, key=lambda k: cand[k][2])
    chosen[pos] = (cand[best][0], cand[best][1])
    report[pos] = {"chosen": best, "layers": cand[best][1], "auroc": {k: round(v[2], 4) for k, v in cand.items()}}
json.dump({"n_calib": len(calib), "n_layers": L, **report}, open(os.path.join(args.out, "calib.json"), "w"), indent=1)
print(f"[calibration] {len(calib)} questions, {time.time() - t0:.0f}s: {json.dumps(report)}", flush=True)

pred_path, meta_path = os.path.join(args.out, "preds.jsonl"), os.path.join(args.out, "meta.jsonl")
done = set()
if os.path.exists(pred_path):
    done = {(r["ds"], r["qid"], r["setting"]) for r in map(json.loads, open(pred_path))}
fout, fmeta = open(pred_path, "a"), open(meta_path, "a")
t0, n_q, n_skip = time.time(), 0, 0
for ds in ["DocVQA", "InfographicVQA"]:
    if not locs.get(ds): continue
    for j, ex, loc in stream(ds, locs[ds]):
        qid, golds = loc["qid"], list(ex["answers"])
        if all((ds, qid, s) in done for s, _, _ in PLAN): continue
        pr = prepare(ex, loc)
        if pr is None:
            n_skip += 1; continue
        img, q, b1, hi, w, h, C, oracle, att, ti1 = pr
        split = "calib" if (ds == "DocVQA" and j in CALIB) else "test"
        s_q = att[chosen["qend"][0]][chosen["qend"][1]].mean(0)
        s_g = att[chosen["gen"][0]][chosen["gen"][1]].mean(0)
        rnd = random.Random(f"{ds}-{qid}-band")
        k3 = min(3, h); st = rnd.randrange(h - k3 + 1)
        sel = {"oracle": oracle.nonzero().flatten().tolist(), "random_band3": list(range(st, st + k3)),
               "qend_band3": select_rows(s_q, "band3"), "gen_band3": select_rows(s_g, "band3"),
               "gen_top3": select_rows(s_g, "top3"), "gen_mass50": select_rows(s_g, "mass50"),
               "gen_band5": select_rows(s_g, "band5")}
        tb = {k: batch(proc, q, [img, img], v) for k, v in LAYOUT.items()}
        cache = {}
        for setting, place, which in PLAN:
            if (ds, qid, setting) in done: continue
            if place is None:
                ti, sets, rows = ti1, [C], []
            else:
                rows = sel[which]; key = tuple(rows)
                if key not in cache:
                    cache[key] = encode_sparse(vt, hi["pixel_values"], hi["image_position_ids"], fine_list_rows(rows, w), 6 * w)
                ti, sets = with_spans(tb[place], [w * h, cache[key].shape[0]], img_tok), [C, cache[key]]
            pred = answer(ti, b1, sets)
            fout.write(json.dumps({"setting": setting, "ds": ds, "qid": qid, "split": split, "pred": pred,
                                   "anls": anls(pred, golds), "answers": golds, "rows": rows,
                                   "n_image_tokens": int((ti["input_ids"] == img_tok).sum()),
                                   "n_prompt_tokens": int(ti["input_ids"].shape[1]),
                                   "lo_patches": int((b1["image_position_ids"][0] != -1).all(-1).sum()),
                                   "hi_patches": 36 * w * len(rows)}) + "\n")
        fout.flush()
        ov = lambda r: len(set(r) & set(sel["oracle"])) / max(min(len(r), len(sel["oracle"])), 1)
        fmeta.write(json.dumps({"ds": ds, "qid": qid, "split": split, "w": w, "h": h, "sel": sel,
                                "auroc_qend": auroc(s_q, oracle), "auroc_gen": auroc(s_g, oracle),
                                "overlap": {k: ov(v) for k, v in sel.items() if k != "oracle"}}) + "\n")
        fmeta.flush(); n_q += 1
        if n_q % 20 == 0:
            print(f"[{n_q}] {ds} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.1f} s/question)", flush=True)
fout.close(); fmeta.close()
print(f"questions: {n_q}, skipped: {n_skip}; git {os.environ.get('GIT_COMMIT', 'unknown')}\nDONE", flush=True)
os._exit(0)
