"""Action tables for the trained row selector: for every question, what frozen Gemma answers
from the blurry page alone and with EACH possible band of sharp rows, plus the first-look
features a selector may read. One table per source (a validation set or the training mix).

Why a table: with the outcome of every band stored, any selector (any architecture, seed or
threshold) is trained and scored exactly by lookup, with no further GPU runs. It also gives the
ceilings: best band per question, and "sharpen only when it helps".

Per question (Stock-140 page w x h tokens, band = --rows consecutive page rows re-encoded at
Stock-560 detail through the sparse ViT pass, layout [page, sharp rows, question] as in F10):
  first look   one fast pass over [page, question]: attention of the last prompt token at layers
               23/29/35/41 per head ([4, 8, h, w]), its hidden state after layers 29 and 41, and
               the first-token distribution (top-1 probability, margin, entropy); and the
               attention of each question token at layers 17 and 23 ([2, tokens, h, w], as HiDe);
  coarse       greedy answer from the page alone, its ANLS, mean log-probability of the gold answer;
  bands        for the candidate start rows: greedy answer, ANLS, mean log-probability of the
               gold answer (teacher-forced). Candidates are every start row r = 0 .. h - rows on
               pages with at most --max-bands of them; on taller pages every 2nd or 3rd start
               (bands still cover every row), always with the last start and the attention band;
  attn_start   the band the training-free selector picks (layer-29 attention, as F10).
Table rows go to OUT/table.jsonl (tracked in git); features to OUT/feat_XXXX.npz shards
(large; kept out of git, sha256 in the log). Resumable. Gemma stays frozen; nothing trains here.

Sources: val:DocVQA, val:InfographicVQA (lmms-lab/DocVQA validation), or mix:<dir> (a training
mix built by scripts/06_build_train_mix.py: train splits only, de-duplicated against the
evaluation images by hash; rule 4).

Usage: python scripts/30_action_tables.py --source val:DocVQA --out /workspace/results/tables/val_docvqa [--n 50]
"""
import argparse, hashlib, json, os, sys, time

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.mixed import Injector, anls, batch, fine_list_rows, image_runs, prompt_for, select_rows, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill  # noqa: E402
from merger.selector import LookFeatures  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True, help="val:DocVQA | val:InfographicVQA | mix:<dir>")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=0, help="first n questions (0 = all)")
ap.add_argument("--rows", type=int, default=3)
ap.add_argument("--bs", type=int, default=16, help="bands per batch")
ap.add_argument("--max-bands", type=int, default=12, help="pages with more start rows than this get a stride of 2 or 3")
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--shard", type=int, default=500)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID, dev = "google/gemma-4-E4B-it", "cuda"
ATT, HID, QL, PICK, MAX_Q = (23, 29, 35, 41), (29, 41), (17, 23), 29, 64
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
inj, fast, look = Injector(model), FastPrefill(lm), LookFeatures(lm, ATT, HID, QL)
img_tok, tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token), proc.tokenizer
print(json.dumps({"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "args": vars(args)}), flush=True)


def source_items():
    kind, name = args.source.split(":", 1)
    if kind == "val":
        for ex in load_dataset("lmms-lab/DocVQA", name, split="validation", streaming=True):
            yield name, str(ex["questionId"]), ex["image"].convert("RGB"), ex["question"], list(ex["answers"])
    else:
        report = json.load(open(os.path.join(name, "dedup_report.json")))
        sha = hashlib.sha256(open(os.path.join(name, "manifest.jsonl"), "rb").read()).hexdigest()
        assert sha == report["manifest_sha256"], "manifest changed since it was built"
        print(f"[rule 4] mix {name}: sha256 {sha[:16]}..., deduplicated against {report['eval_hashes']} eval image hashes", flush=True)
        for r in map(json.loads, open(os.path.join(name, "manifest.jsonl"))):
            yield r["source"], str(r["idx"]), Image.open(os.path.join(name, r["image"])).convert("RGB"), r["question"], [r["answer"]]


EMPTY = tok(prompt_for(proc, "", ("image", "text")), add_special_tokens=False).input_ids


def question_positions(q, T):
    """Positions of the question's own tokens in a prompt of length T (counted from the end, so
    the image expansion does not matter): the tokens that differ from the same prompt with an
    empty question."""
    a = tok(prompt_for(proc, q, ("image", "text")), add_special_tokens=False).input_ids
    tail = 0
    while tail < min(len(a), len(EMPTY)) and a[-1 - tail] == EMPTY[-1 - tail]: tail += 1
    head = 0
    while head < min(len(a), len(EMPTY)) - tail and a[head] == EMPTY[head]: head += 1
    n = min(len(a) - tail - head, MAX_Q)
    return torch.arange(T - tail - n, T - tail, device=dev)


def rep(t, B):
    return t if B == 1 else t.repeat(B, *([1] * (t.dim() - 1)))


def proj(x):
    return core.embed_vision(inputs_embeds=x)


def kwargs_for(ti, feats, B, st):
    kw = {k: rep(v, B) for k, v in ti.items()}
    kw["pixel_values"], kw["image_position_ids"] = st["pixel_values"], st["image_position_ids"]
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    return kw


@torch.no_grad()
def generate(ti, feats, B, st):
    try:
        kw = kwargs_for(ti, feats, B, st)
        o = model.generate(**kw, max_new_tokens=args.max_new, do_sample=False)
    finally:
        inj.feats = None
    T = ti["input_ids"].shape[1]
    return [proc.decode(o[i, T:], skip_special_tokens=True).strip() for i in range(B)]


@torch.no_grad()
def gold_logprob(ti, feats, B, st, gold):
    """Mean log-probability of the gold answer's tokens, teacher-forced, per batch row."""
    a = tok(gold, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    if a.numel() == 0:
        return [None] * B
    ext = {k: torch.cat([v, a if k == "input_ids" else (torch.ones_like(a) if k == "attention_mask" else torch.zeros_like(a))], 1)
           for k, v in ti.items()}
    try:
        out = model(**kwargs_for(ext, feats, B, st), logits_to_keep=a.shape[1] + 1)
    finally:
        inj.feats = None
    lp = torch.log_softmax(out.logits[:, :-1].float(), -1).gather(-1, a.expand(B, -1)[..., None])[..., 0]
    return lp.mean(1).tolist()


@torch.no_grad()
def sharp_bands(hi, w, starts):
    """Sparse ViT pass for several bands at once -> [len(starts), rows * 4w, 768]."""
    wp = 6 * w
    idx = torch.tensor([[(3 * fy + dy) * wp + (3 * fx + dx) for fy, fx in fine_list_rows(range(r, r + args.rows), w)
                         for dy in range(3) for dx in range(3)] for r in starts], device=dev)
    pv, pos = hi["pixel_values"][0][idx], hi["image_position_ids"][0][idx]
    pad = torch.zeros(idx.shape, dtype=torch.bool, device=dev)
    emb = vt.patch_embedder(pv, pos, pad)
    hs = vt.encoder(inputs_embeds=emb, attention_mask=~pad, pixel_position_ids=pos).last_hidden_state
    return (hs.float().reshape(len(starts), -1, 9, hs.shape[-1]).mean(2) * vt.pooler.root_hidden_size).to(emb.dtype)


table_path = os.path.join(args.out, "table.jsonl")
done = {(r["src"], r["qid"]) for r in map(json.loads, open(table_path))} if os.path.exists(table_path) else set()
shard_id = len([f for f in os.listdir(args.out) if f.startswith("feat_")])
rows_buf, feat_buf, n_new, t0 = [], {}, 0, time.time()
run = {"coarse": 0.0, "attn": 0.0, "best": 0.0, "n": 0, "bands": 0, "qcheck": 0.0}


def flush():
    global shard_id, rows_buf, feat_buf
    if not rows_buf: return
    fn = os.path.join(args.out, f"feat_{shard_id:04d}.npz")
    np.savez_compressed(fn, **feat_buf)
    sha = hashlib.sha256(open(fn, "rb").read()).hexdigest()
    with open(table_path, "a") as f:
        for r in rows_buf: f.write(json.dumps(r) + "\n")
    dt = time.time() - t0
    print(f"[{n_new} new] shard {shard_id} sha256 {sha[:16]} | {dt:.0f}s, {dt / max(n_new, 1):.2f} s/question, "
          f"{run['bands'] / max(run['n'], 1):.1f} bands/question | running ANLS: page {run['coarse'] / max(run['n'], 1):.3f}, "
          f"attention band {run['attn'] / max(run['n'], 1):.3f}, best band {run['best'] / max(run['n'], 1):.3f} | "
          f"read-out cross-check max diff {run['qcheck']:.4f} | peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    shard_id += 1; rows_buf, feat_buf = [], {}


for j, (src, qid, img, q, golds) in enumerate(source_items()):
    if args.n and j >= args.n: break
    if (src, qid) in done: continue
    b1 = batch(proc, q, [img], ("image", "text"))
    w, h = token_grid(b1["image_position_ids"][0], 3)
    hi = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt").to(dev)
    aligned = token_grid(hi["image_position_ids"][0], 3) == (2 * w, 2 * h)
    ti1 = with_spans(b1, [w * h], img_tok)
    s_img, e_img = image_runs(ti1["input_ids"][0], img_tok)[0]
    T1 = ti1["input_ids"].shape[1]
    qp = question_positions(q, T1)
    assert qp.numel() == 0 or int(qp[0]) >= e_img, "question tokens must come after the page"
    look.qpos = torch.cat([qp, torch.tensor([T1 - 1], device=dev)])   # + the last position, as a cross-check
    with torch.no_grad():
        C = proj(vt(pixel_values=b1["pixel_values"], pixel_position_ids=b1["image_position_ids"]).last_hidden_state.reshape(1, w * h, -1))
        look.on = True
        try:
            with fast():
                out = model(**kwargs_for(ti1, C, 1, b1))
        finally:
            look.on, inj.feats = False, None
    p = torch.softmax(out.logits[0, -1].float(), -1)
    top = p.topk(2)
    att = torch.stack([look.att[l][0][:, s_img:e_img] for l in ATT]).reshape(len(ATT), -1, h, w)   # [layers, heads, h, w]
    hid = torch.stack([look.hid[l][0] for l in HID])
    nq = int(qp.numel())
    qatt = torch.stack([look.qatt[l][0][:nq, s_img:e_img] for l in QL]).reshape(len(QL), nq, h, w)
    # the two read-out code paths must agree: layer 23, last position, own keys vs the shared keys
    run["qcheck"] = max(run["qcheck"], float((look.qatt[23][0][-1] - look.att[23][0].mean(0)).abs().max()))
    assert run["qcheck"] < 0.02, f"question-token read-out disagrees with the last-position read-out: {run['qcheck']}"
    row = {"src": src, "qid": qid, "question": q, "answers": golds, "grid": [w, h], "rows": args.rows,
           "conf": {"p1": float(top.values[0]), "margin": float(top.values[0] - top.values[1]),
                    "entropy": float(-(p * p.clamp_min(1e-12).log()).sum()), "first_token": tok.decode([int(top.indices[0])])},
           "q_tokens": [tok.decode([int(t)]) for t in ti1["input_ids"][0][qp]],
           "T1": int(ti1["input_ids"].shape[1]), "shard": shard_id, "bands": [], "attn_start": None}
    pred0 = generate(ti1, C, 1, b1)[0]
    row["coarse"] = {"pred": pred0, "anls": anls(pred0, golds), "lp": gold_logprob(ti1, C, 1, b1, golds[0])[0]}
    if aligned and h >= args.rows:
        r29 = att[ATT.index(PICK)].mean(0).sum(-1)
        row["attn_start"] = select_rows((r29 / r29.sum().clamp_min(1e-9)).cpu(), f"band{args.rows}")[0]
        s = 4 * w * args.rows
        ti2 = with_spans(batch(proc, q, [img, img], ("image", "image", "text")), [w * h, s], img_tok)
        row["T2"] = int(ti2["input_ids"].shape[1])
        R = h - args.rows + 1
        stride = min(args.rows, -(-R // args.max_bands))
        starts = sorted(set(range(0, R, stride)) | {R - 1, row["attn_start"]})
        row["stride"] = stride
        for c in range(0, len(starts), args.bs):
            ch = starts[c:c + args.bs]
            feats = torch.cat([C.expand(len(ch), -1, -1), proj(sharp_bands(hi, w, ch))], 1)
            preds = generate(ti2, feats, len(ch), b1)
            lps = gold_logprob(ti2, feats, len(ch), b1, golds[0])
            row["bands"] += [{"start": r, "pred": pr, "anls": anls(pr, golds), "lp": lp} for r, pr, lp in zip(ch, preds, lps)]
    else:
        row["skip"] = "grids not aligned" if not aligned else "page shorter than the band"
    rows_buf.append(row)
    feat_buf[f"{src}__{qid}__att"] = att.cpu().numpy().astype(np.float16)
    feat_buf[f"{src}__{qid}__hid"] = hid.cpu().numpy().astype(np.float16)
    feat_buf[f"{src}__{qid}__qatt"] = qatt.cpu().numpy().astype(np.float16)
    n_new += 1
    a = {b["start"]: b["anls"] for b in row["bands"]}
    run["n"] += 1; run["bands"] += len(a); run["coarse"] += row["coarse"]["anls"]
    run["attn"] += a[row["attn_start"]] if a else row["coarse"]["anls"]
    run["best"] += max(list(a.values()) + [row["coarse"]["anls"]])
    if len(rows_buf) >= args.shard: flush()
flush()
print(f"questions written: {n_new}, {time.time() - t0:.0f}s", flush=True)
print("DONE", flush=True)
os._exit(0)
