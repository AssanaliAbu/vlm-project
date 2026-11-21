"""Refiner run 3 (2026-11-21): CPU-only checks on the pod before any GPU training. No model weights loaded.

  rows     every training and held-out row of the scripts/88 split: open the image, run the processor at the
           student and teacher budgets of both rungs (140, 560, 280, 1120; non-thinking prompt, max_soft_tokens and
           pooling_kernel_size explicit), check the token grid (valid patches = 9 x tokens, 0 < tokens <= budget, and
           the number of image placeholders in input_ids = tokens when the processor exposes its image token id) and
           count the answers longer than 24 tokens (skipped by the trainer; not a failure). Any exception or failed
           check is fatal (exit 1) and listed with the row idx. Runs in --workers processes (one torch thread each).
  evalmap  question id -> dHash of the image for the main evaluation questions exactly as scripts/40 streams them
           (lmms-lab-encoder/DocVQA, InfographicVQA val first 2,000, DocVQA val every 2nd, first 2,000), with the
           Hamming distance of each image to the nearest run-3 training image (train.jsonl) and to the nearest image
           of the first 4,000 training rows (the 4k references' data). Used by the summary's sensitivity line.

Usage: python scripts/93_refiner3_preflight.py rows --mix DIR --split DIR --out OUT.json --workers 16
       python scripts/93_refiner3_preflight.py evalmap --split DIR --out OUT.json
"""
import argparse, json, os, sys, time, traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MID = "google/gemma-4-E4B-it"
SUFFIX = "\nAnswer the question using a single word or phrase."
BUDGETS = (140, 560, 280, 1120)
MAX_ANS = 24
ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["rows", "evalmap"])
ap.add_argument("--mix")
ap.add_argument("--split", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--limit", type=int, default=0, help="first N rows of each file only (tests)")
args = ap.parse_args()
_P = {}


def _init():
    import torch
    torch.set_num_threads(1)
    from transformers import AutoProcessor
    _P["proc"] = AutoProcessor.from_pretrained(MID)
    p = _P["proc"]
    tid = getattr(p, "image_token_id", None)
    if tid is None and getattr(p, "image_token", None) is not None:
        tid = p.tokenizer.convert_tokens_to_ids(p.image_token)
    _P["img_tok"] = tid


def _check(item):
    from PIL import Image
    from merger.patch_gemma import token_grid
    split, row = item
    proc, tid = _P["proc"], _P["img_tok"]
    res = {"idx": row["idx"], "split": split, "fail": None, "long": False, "tokens": {}}
    try:
        img = Image.open(os.path.join(args.mix, row["image"])).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["question"] + SUFFIX}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        for b in BUDGETS:
            o = proc(text=[prompt], images=[[img]], max_soft_tokens=b, pooling_kernel_size=3, return_tensors="pt")
            pos = o["image_position_ids"][0]
            w, h = token_grid(pos, 3)
            n_valid = int((pos != -1).all(-1).sum())
            ok = 0 < w * h <= b and n_valid == 9 * w * h
            if tid is not None:
                ok = ok and int((o["input_ids"][0] == tid).sum()) == w * h
            if not ok:
                res["fail"] = f"budget {b}: grid {w}x{h}, valid patches {n_valid}" + (
                    f", placeholders {int((o['input_ids'][0] == tid).sum())}" if tid is not None else "")
                break
            res["tokens"][b] = w * h
        res["long"] = len(proc.tokenizer(row["answer"] + "<turn|>", add_special_tokens=False)["input_ids"]) > MAX_ANS
    except Exception:
        res["fail"] = traceback.format_exc(limit=3)
    return res


def _worker():
    import torch
    torch.set_num_threads(1)


if args.cmd == "rows":
    import multiprocessing as mp
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    t0 = time.time()
    items = []
    for split in ("train", "val"):
        rows = [json.loads(l) for l in open(os.path.join(args.split, f"{split}.jsonl"))]
        items += [(split, r) for r in (rows[:args.limit] if args.limit else rows)]
    _init()   # in the parent; the forked workers inherit the processor
    # the placeholder count is checked only if the processor's image token id reproduces the token grid on the first
    # row (an attribute that names another token would otherwise fail every row); the decision is recorded
    tid, _P["img_tok"] = _P["img_tok"], None
    first = _check(items[0])
    assert first["fail"] is None, f"first row fails the grid check: {first['fail']}"
    _P["img_tok"] = tid
    probe = _check(items[0])
    tok_check = f"image token id {tid}" if tid is not None and probe["fail"] is None else \
        f"disabled (image token id {tid}: {probe['fail']})"
    if probe["fail"] is not None: _P["img_tok"] = None
    with mp.get_context("fork").Pool(args.workers, initializer=_worker) as pool:
        res = list(pool.imap(_check, items, chunksize=16))
    fails = [r for r in res if r["fail"]]
    out = {"rows": len(res), "workers": args.workers, "wall_s": round(time.time() - t0, 1),
           "image_token_check": tok_check, "failures": len(fails), "failed": fails[:200],
           "long_answers": {s: [r["idx"] for r in res if r["split"] == s and r["long"]] for s in ("train", "val")},
           "tokens_mean": {b: sum(r["tokens"].get(b, 0) for r in res) / max(len(res), 1) for b in BUDGETS},
           "tokens_max": {b: max((r["tokens"].get(b, 0) for r in res), default=0) for b in BUDGETS}}
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("failed", "long_answers")}), flush=True)
    print(f"long answers (> {MAX_ANS} tokens, skipped by the trainer): train {len(out['long_answers']['train'])}, "
          f"val {len(out['long_answers']['val'])}", flush=True)
    for r in fails[:50]: print("FAIL", r["split"], r["idx"], r["fail"].strip().splitlines()[-1], flush=True)
    print("PREFLIGHT PASSED" if not fails else f"PREFLIGHT FAILED: {len(fails)} rows", flush=True)
    sys.exit(0 if not fails else 1)

else:
    from datasets import load_dataset
    from merger.hamming import min_dist, to_bytes
    from importlib import import_module
    dhash = import_module("06_eval_hashes").dhash
    t0 = time.time()
    tr = [json.loads(l) for l in open(os.path.join(args.split, "train.jsonl"))]
    TB, BB = to_bytes(sorted({r["dhash"] for r in tr})), to_bytes(sorted({r["dhash"] for r in tr[:4000]}))
    out = {"procedure": __doc__.strip(), "sets": {}}
    for ds, every in (("InfographicVQA", 1), ("DocVQA", 2)):   # scripts/40's DOC strides
        it = load_dataset("lmms-lab-encoder/DocVQA", ds, split="validation", streaming=True)
        q, hs, k = [], [], 0
        for j, ex in enumerate(it):
            if k >= args.n: break
            if j % every: continue
            k += 1
            q.append(str(ex["questionId"])); hs.append(dhash(ex["image"].convert("RGB")))
        A = to_bytes(hs)
        dt, db = min_dist(A, TB), min_dist(A, BB)
        out["sets"][ds] = {x: {"dhash": h, "d_train": int(a), "d_base": int(b)} for x, h, a, b in zip(q, hs, dt, db)}
        print(f"{ds}: {len(q)} questions; images within 4 bits of a training image: {int((dt <= 4).sum())} questions; "
              f"of a base-prefix image: {int((db <= 4).sum())}", flush=True)
    out["wall_s"] = round(time.time() - t0, 1)
    json.dump(out, open(args.out, "w"))
    print("DONE", flush=True)
