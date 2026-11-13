"""Qwen2.5-VL-7B gate, part 1: does Qwen's attention locate the answer, and does a crop help?

On the DocVQA validation questions whose answer position we know from OCR
(outputs/answer_locs/val_locs.jsonl), with the same image handling and prompt as lmms-eval's
qwen2_5_vl wrapper:
  1. low-resolution pass (half resolution per side) with attention outputs; per LLM layer, how
     well the attention map matches the answer's rows / cells (AUROC);
  2. the first half of the questions chooses the attention kind and layer;
  3. end to end on all of them (ANLS): low, full, and low + a full-resolution crop chosen by the
     oracle, by the attention, or at random, for a full-width band and for a box, each covering
     `frac` of the image.
Writes calib.json (read by the lmms-eval runs), preds.jsonl, meta.jsonl and prints a summary.
Greedy decoding, max 32 new tokens. Default attention for every answer; eager attention only for
the read-out pass (loading the whole model eager lowers Qwen's scores, see src/qwen_attn/core.py). No training.

Usage: python scripts/26_qwen_calibrate.py --locs outputs/answer_locs/val_locs.jsonl \
           --out /workspace/results/qwen_calib [--n 0] [--frac 0.25]
"""
import argparse, json, os, random, sys, time
import torch
from datasets import load_dataset
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qwen_attn import core  # noqa: E402
from merger.mixed import anls, auroc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--locs", required=True)
ap.add_argument("--out", default="/workspace/results/qwen_calib")
ap.add_argument("--n", type=int, default=0, help="located DocVQA questions to use (0 = all)")
ap.add_argument("--frac", type=float, default=0.25)
ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
ap.add_argument("--min_pixels", type=int, default=256 * 28 * 28)   # lmms-eval defaults
ap.add_argument("--max_pixels", type=int, default=1605632)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

SYSTEM = "You are a helpful assistant."
POST = "\nAnswer the question using a single word or phrase."
proc = AutoProcessor.from_pretrained(args.model, min_pixels=4 * 28 * 28, max_pixels=16384 * 28 * 28)
# default attention, as in lmms-eval's baseline; eager only inside the attention read-out (core.eager_llm)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
model.requires_grad_(False)
EAGER = core.eager_llm(model)
print(f"attention read-out switches {len(EAGER.cfgs)} LLM config(s) to eager; default: {EAGER.cfgs[0]._attn_implementation}", flush=True)
tok, IMG = proc.tokenizer, proc.image_token_id

locs = {r["qid"]: r for r in map(json.loads, open(args.locs)) if r["ds"] == "DocVQA"}
order = sorted(locs, key=lambda q: locs[q]["idx"])
if args.n: order = order[: args.n]
locs = {q: locs[q] for q in order}
CALIB = set(order[: len(order) // 2])


@torch.no_grad()
def answer(images, text):
    inputs = core.build_inputs(proc, SYSTEM, images, text, "cuda")
    core.check_sizes(inputs, images)
    o = model.generate(**inputs, max_new_tokens=32, do_sample=False, temperature=None, top_p=None, top_k=None,
                       eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return proc.batch_decode([o[0][inputs.input_ids.shape[1]:]], skip_special_tokens=True)[0].strip()


@torch.no_grad()
def maps_for(low_img, text, gh, gw):
    inputs = core.build_inputs(proc, SYSTEM, [low_img], text, "cuda")
    core.check_sizes(inputs, [low_img])
    with EAGER:
        out = model(**inputs, output_attentions=True, use_cache=False)
    assert out.attentions is not None and out.attentions[0] is not None, "no attention weights returned"
    return core.attention_maps(out.attentions, inputs["input_ids"][0], IMG, gh, gw)


def cell_mask(boxes, gh, gw):
    m = torch.zeros(gh, gw, dtype=torch.bool)
    for x0, y0, x1, y1 in boxes:
        c0, c1 = min(int(x0 * gw), gw - 1), min(int(max(x1 * gw - 1e-6, 0)), gw - 1)
        r0, r1 = min(int(y0 * gh), gh - 1), min(int(max(y1 * gh - 1e-6, 0)), gh - 1)
        m[r0:r1 + 1, c0:c1 + 1] = True
    return m


def stream():
    need = set(locs)
    for ex in load_dataset("lmms-lab-encoder/DocVQA", "DocVQA", split="validation", streaming=True):
        q = str(ex["questionId"])
        if q in need:
            need.discard(q)
            yield q, ex
        if not need: break


mean = lambda x: sum(x) / max(len(x), 1)
# ---------- pass A: attention maps for every located question (kept in memory) ----------
t0, data = time.time(), {}
for q, ex in stream():
    full_img, low_img = core.views(ex["image"], args.min_pixels, args.max_pixels)
    gh, gw = low_img.height // core.FACTOR, low_img.width // core.FACTOR
    text = ex["question"] + POST
    m = cell_mask(locs[q]["boxes"], gh, gw)
    data[q] = {"maps": maps_for(low_img, text, gh, gw), "mask": m, "rows": m.any(1), "gh": gh, "gw": gw}
    if len(data) % 50 == 0:
        print(f"[maps {len(data)}] {time.time() - t0:.0f}s", flush=True)
L = next(iter(data.values()))["maps"]["gen"].shape[0]
cal = [data[q] for q in order if q in CALIB and q in data]
per = {k: {"rows": [mean([a for a in (auroc(d["maps"][k][l].sum(1), d["rows"]) for d in cal) if a is not None]) for l in range(L)],
           "cells": [mean([a for a in (auroc(d["maps"][k][l], d["mask"]) for d in cal) if a is not None]) for l in range(L)]}
       for k in ("gen", "relgen")}
best = max(((k, l) for k in per for l in range(L)), key=lambda kl: per[kl[0]]["rows"][kl[1]])
KIND, LAYER = best
json.dump({"n_calib": len(cal), "n_layers": L, "chosen_kind": KIND, "chosen_layer": LAYER,
           "row_auroc": {k: per[k]["rows"] for k in per}, "cell_auroc": {k: per[k]["cells"] for k in per}},
          open(os.path.join(args.out, "calib.json"), "w"), indent=1)
top = sorted(range(L), key=lambda l: -per[KIND]["rows"][l])[:5]
print(f"[calibration] {len(cal)} questions, {L} layers, {time.time() - t0:.0f}s; chosen {KIND} layer {LAYER}: "
      f"row AUROC {per[KIND]['rows'][LAYER]:.3f}, cell AUROC {per[KIND]['cells'][LAYER]:.3f}; "
      f"top layers ({KIND}, rows): {[(l, round(per[KIND]['rows'][l], 3)) for l in top]}; "
      f"best gen {max(per['gen']['rows']):.3f}, best relgen {max(per['relgen']['rows']):.3f}", flush=True)

# ---------- pass B: end to end ----------
SETTINGS = ["low", "full", "band_oracle", "band_attn", "band_random", "box_oracle", "box_attn", "box_random"]
fout, fmeta = open(os.path.join(args.out, "preds.jsonl"), "w"), open(os.path.join(args.out, "meta.jsonl"), "w")
t0, n = time.time(), 0
for q, ex in stream():
    d, golds, text = data[q], list(ex["answers"]), ex["question"] + POST
    full_img, low_img = core.views(ex["image"], args.min_pixels, args.max_pixels)
    gh, gw = d["gh"], d["gw"]
    score = d["maps"][KIND][LAYER]
    split = "calib" if q in CALIB else "test"
    box = locs[q]["boxes"][0]
    for s in SETTINGS:
        crop, win = None, None
        if s == "low": images = [low_img]
        elif s == "full": images = [full_img]
        else:
            shape, how = s.split("_")
            bh, bw = core.window_shape(gh, gw, shape, args.frac)
            if how == "oracle": win = core.window_from_box(box, gh, gw, bh, bw)
            elif how == "attn": win = core.best_window(score, bh, bw)
            else: win = core.random_window(gh, gw, bh, bw, f"docvqa-{q}-{shape}")
            crop = core.crop_window(full_img, win[0], win[1], bh, bw, gh, gw)
            images = [low_img, crop]
        pred = answer(images, text)
        cov = None
        if win is not None:  # share of the answer cells inside the window
            wm = torch.zeros(gh, gw, dtype=torch.bool); wm[win[0]:win[0] + bh, win[1]:win[1] + bw] = True
            cov = float((wm & d["mask"]).sum()) / max(int(d["mask"].sum()), 1)
        fout.write(json.dumps({"setting": s, "qid": q, "split": split, "pred": pred, "anls": anls(pred, golds),
                               "answers": golds, "tokens": sum(core.n_tokens(i) for i in images),
                               "full_tokens": core.n_tokens(full_img), "coverage": cov}) + "\n")
    fout.flush()
    fmeta.write(json.dumps({"qid": q, "split": split, "grid": [gh, gw],
                            "row_auroc": auroc(score.sum(1), d["rows"]), "cell_auroc": auroc(score, d["mask"])}) + "\n")
    n += 1
    if n % 25 == 0:
        print(f"[{n}] {time.time() - t0:.0f}s ({(time.time() - t0) / n:.1f} s/question)", flush=True)
fout.close(); fmeta.close()


def boot(x, reps=2000):
    rng = random.Random(0); k = len(x)
    m = sorted(sum(x[rng.randrange(k)] for _ in range(k)) / k for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps)]


P = {}
for r in map(json.loads, open(os.path.join(args.out, "preds.jsonl"))):
    P[(r["setting"], r["qid"])] = r
M = {r["qid"]: r for r in map(json.loads, open(os.path.join(args.out, "meta.jsonl")))}
lines = [f"Qwen2.5-VL-7B, DocVQA located questions; attention: {KIND}, layer {LAYER} of {L}; crop covers {args.frac:.0%} of the image; "
         f"git {os.environ.get('GIT_COMMIT', 'unknown')}", ""]
for split in ("test", "calib"):
    qs = [q for q in order if q in M and M[q]["split"] == split]
    if not qs: continue
    a = lambda s: [P[(s, q)]["anls"] for q in qs]
    lo, fu = mean(a("low")), mean(a("full"))
    ra = [M[q]["row_auroc"] for q in qs if M[q]["row_auroc"] is not None]
    ca = [M[q]["cell_auroc"] for q in qs if M[q]["cell_auroc"] is not None]
    lines += [f"## split {split} (n={len(qs)}); row AUROC {mean(ra):.3f}, cell AUROC {mean(ca):.3f} (0.5 = chance)", "",
              "| Setting | ANLS | vs low (paired, 95% CI) | Share of the low -> full gap | Token ratio | Answer cells inside the crop |",
              "|---|---|---|---|---|---|"]
    for s in SETTINGS:
        x = a(s); dd = [u - v for u, v in zip(x, a("low"))]; l95, h95 = boot(dd)
        rtr = mean([P[(s, q)]["tokens"] / P[(s, q)]["full_tokens"] for q in qs])
        cov = [P[(s, q)]["coverage"] for q in qs if P[(s, q)]["coverage"] is not None]
        share = "" if s in ("low", "full") or fu - lo < 1e-9 else f"{(mean(x) - lo) / (fu - lo):.0%}"
        lines.append(f"| {s} | {mean(x):.3f} | {mean(dd):+.3f} [{l95:+.3f}, {h95:+.3f}] | {share} | {rtr:.2f} | "
                     f"{'' if not cov else format(mean(cov), '.2f')} |")
    lines += ["", "Paired (95% CI):"]
    for x, y in [("band_attn", "band_random"), ("box_attn", "box_random"), ("band_attn", "band_oracle"),
                 ("band_attn", "full"), ("box_attn", "full")]:
        dd = [u - v for u, v in zip(a(x), a(y))]; l95, h95 = boot(dd)
        lines.append(f"- {x} − {y}: {mean(dd):+.3f} [{l95:+.3f}, {h95:+.3f}]")
    lines.append("")
out = "\n".join(lines)
open(os.path.join(args.out, "summary.md"), "w").write(out + "\n")
print(out, flush=True)
print("DONE", flush=True)
os._exit(0)
