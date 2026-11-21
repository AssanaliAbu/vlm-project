"""Evaluate refiners (scripts/36, scripts/42) on the transfer sets and on InfographicVQA / DocVQA val.
Same mechanics as scripts/37_eval_refiners.py (unchanged, logged results depend on it): per
question ONE batched greedy generation (non-thinking); row 0 = the stock tokens at budget R as the
paired reference in the same batch; row a = arm a's refined tokens. Per-item predictions are saved
(one file per set), and the run resumes from them. Module time per arm is measured as in script 37
(GPU-synchronised around the module call; patch arms include taking the captured patches).

Sets (src/merger/lmms_scoring: lmms-eval prompts and answer parsing):
  never trained on: OCRBench (v1), AI2D test, MMStar, POPE;  in-family (other split): ChartQA test,
  TextVQA val;  trained on (other split): InfographicVQA val, DocVQA val (prompt and ANLS as script 37,
  same questions: InfographicVQA first 2,000, DocVQA every 2nd, first 2,000; lmms-lab/DocVQA is now
  lmms-lab-encoder/DocVQA on the Hub, same rows).
Every set: at most 2,000 questions with a fixed stride over the split.

Rows: --ckpt LABEL=GLOB (repeatable). Row name = arm spec ("conv:0"), or "LABEL/spec" if LABEL is not
empty. With no --ckpt only the stock row is run (unbatched): this is the next-budget stock row used
by the "gap closed" rule (budget 280 / 560 / 1120 for rungs 140 / 280 / 560).
--fast 1 runs Gemma's KV-shared layers on the last position only during the prompt pass
(src/merger/prefill.py::FastPrefill, F18); the first --fast_check questions of each set are also
run without it and the agreement is saved (fast_check.json).

Usage: python scripts/40_eval_transfer.py --rung 140 --out DIR --sets OCRBench AI2D ... \
           --ckpt "=/workspace/ckpt_refiner/rung140/*_final.pt"
"""
import argparse, glob, json, os, statistics, sys, time

import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from merger.lmms_scoring import FAMILY, TRANSFER, pope_label  # noqa: E402
from merger.mixed import Injector, anls, prompt_for  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill  # noqa: E402
from merger.refiner import apply_refiner, build_refiner, needs_patches  # noqa: E402
from merger.run2 import PatchCapture  # noqa: E402

DOC = {"InfographicVQA": 1, "DocVQA": 2}   # stride, as script 37
ap = argparse.ArgumentParser()
ap.add_argument("--rung", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sets", nargs="+", required=True)
ap.add_argument("--ckpt", action="append", default=[], help="LABEL=GLOB")
ap.add_argument("--n", type=int, default=2000, help="max questions per set")
ap.add_argument("--fast", type=int, default=0)
ap.add_argument("--fast_check", type=int, default=0)
ap.add_argument("--time_log", default=None, help="optional (2026-11-21, refiner run 3 dry run): append a JSON line with the wall "
                "time at each set's start and after each new question; default off, behaviour otherwise unchanged")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID, dev, R = "google/gemma-4-E4B-it", "cuda", args.rung
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()
core, vt = model.model, model.model.vision_tower
inj, cap, fast = Injector(model), PatchCapture(vt), FastPrefill(model.model.language_model)
names, mods, info = ["stock"], [None], {}
for spec in args.ckpt:
    label, pat = spec.split("=", 1)
    paths = sorted(glob.glob(pat))
    assert paths, f"no checkpoints match {pat}"
    for path in paths:
        ck = torch.load(path, map_location="cpu")
        assert ck["rung"] == R, path
        m = build_refiner(ck["arch"]).to(dev).eval(); m.load_state_dict(ck["state_dict"])
        name = f"{label}/{ck['spec']}" if label else ck["spec"]
        assert name not in names, name
        names.append(name); mods.append(m)
        info[name] = {"path": path, "arch": ck["arch"], "seed": ck["seed"], "excl": ck["excl"], "teacher": ck.get("teacher", 4 * R),
                      "samples": ck.get("samples"), "n_params": sum(p.numel() for p in m.parameters()), "git": ck.get("git")}
B = len(names)
use_P = any(needs_patches(m) for m in mods[1:])
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "rows": names, "rows_info": info,
        "args": vars(args), "families": FAMILY}
json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=1)
print(json.dumps(meta), flush=True)


def stream(ds_name):
    if ds_name in DOC:
        it = load_dataset("lmms-lab-encoder/DocVQA", ds_name, split="validation", streaming=True)
        every = DOC[ds_name]
    else:
        path, cfg, split, every = TRANSFER[ds_name][:4]
        it = load_dataset(path, cfg, split=split, streaming=True) if cfg else load_dataset(path, split=split, streaming=True)
    k = 0
    for j, ex in enumerate(it):
        if k >= args.n: break
        if j % every: continue
        k += 1
        yield j, ex


def item(ds_name, j, ex):
    """-> qid, prompt text, max_new, scorer(pred) -> score, extra fields to save"""
    if ds_name in DOC:
        golds = list(ex["answers"])
        return str(ex["questionId"]), prompt_for(proc, ex["question"], ("image", "text")), 32, (lambda p: anls(p, golds)), {"answers": golds}
    _, _, _, _, _, max_new, to_text, score, idf = TRANSFER[ds_name]
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": to_text(ex)}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    extra = {"j": j}
    for key in ("answer", "answers", "question_type", "dataset", "category", "l2_category", "type"):
        if key in ex and not hasattr(ex[key], "convert"): extra[key] = ex[key]
    if idf: extra["src_id"] = ex[idf]
    return str(j), prompt, max_new, (lambda p: score(p, ex)), extra   # qid = index in the split (POPE ids repeat across its subsets)


@torch.no_grad()
def generate(b, rows_tok, max_new, use_fast):
    feats = core.embed_vision(inputs_embeds=rows_tok)
    nb = rows_tok.shape[0]
    kw = {key: b[key].repeat(nb, 1) for key in ("input_ids", "attention_mask", "mm_token_type_ids") if key in b}
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        if use_fast:
            with fast():
                o = model.generate(**kw, pixel_values=b["pixel_values"], image_position_ids=b["image_position_ids"],
                                   max_new_tokens=max_new, do_sample=False)
        else:
            o = model.generate(**kw, pixel_values=b["pixel_values"], image_position_ids=b["image_position_ids"],
                               max_new_tokens=max_new, do_sample=False)
    finally:
        inj.feats = None
    n_in = b["input_ids"].shape[1]
    return [proc.decode(o[i, n_in:], skip_special_tokens=True).strip() for i in range(nb)]


fc_path = os.path.join(args.out, "fast_check.json")
fcheck = json.load(open(fc_path)) if os.path.exists(fc_path) else {}
mod_ms, t0, n_q, pcheck = {n: [] for n in names[1:]}, time.time(), 0, None
for ds_name in args.sets:
    path = os.path.join(args.out, f"preds_{ds_name}.jsonl")
    done = {r["qid"] for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    fout, agg, n_ds = open(path, "a"), {}, 0
    tlog = open(args.time_log, "a") if args.time_log else None
    if tlog: tlog.write(json.dumps({"ds": ds_name, "event": "start", "t": time.time()}) + "\n"); tlog.flush()
    for j, ex in stream(ds_name):
        qid, prompt, max_new, scorer, extra = item(ds_name, j, ex)
        n_ds += 1
        if qid in done: continue
        b = proc(text=[prompt], images=[[ex["image"].convert("RGB")]], max_soft_tokens=R, pooling_kernel_size=3,
                 return_tensors="pt").to(dev)
        w, h = token_grid(b["image_position_ids"][0], 3)
        with torch.no_grad():
            T = vt(pixel_values=b["pixel_values"], pixel_position_ids=b["image_position_ids"]).last_hidden_state
            grid = T.reshape(h, w, -1)
            if use_P and pcheck is None:
                rel, cos = cap.check(cap.grid(w, h), grid)
                pcheck = {"max_rel_l2": rel, "min_cos": cos, "ds": ds_name, "qid": qid}
                print(f"[patch check] {json.dumps(pcheck)}", flush=True)
                assert rel < 2e-2 and cos > 0.999, "captured patches do not reproduce the pooled tokens"
                json.dump(pcheck, open(os.path.join(args.out, "patch_check.json"), "w"))
            rows = [grid.float()]
            for name, m in zip(names[1:], mods[1:]):
                torch.cuda.synchronize(); a = time.perf_counter()
                rows.append(apply_refiner(m, grid, cap.grid(w, h) if needs_patches(m) else None))
                torch.cuda.synchronize(); mod_ms[name].append((time.perf_counter() - a) * 1000)
            rows_tok = torch.stack(rows).reshape(B, h * w, -1).to(T.dtype)
        torch.cuda.synchronize(); ta = time.perf_counter()
        preds = generate(b, rows_tok, max_new, bool(args.fast))
        torch.cuda.synchronize(); tb = time.perf_counter()
        if args.fast and args.fast_check and fcheck.get(ds_name, {}).get("n", 0) < args.fast_check:
            ref = generate(b, rows_tok, max_new, False)
            torch.cuda.synchronize(); tc = time.perf_counter()
            c = fcheck.setdefault(ds_name, {"n": 0, "rows": 0, "same": 0, "same_score": 0, "s_fast": 0.0, "s_plain": 0.0})
            c["n"] += 1; c["rows"] += B; c["same"] += sum(p == q for p, q in zip(preds, ref))
            c["same_score"] += sum(abs(scorer(p) - scorer(q)) < 1e-9 for p, q in zip(preds, ref))
            c["s_fast"] += tb - ta; c["s_plain"] += tc - tb
            json.dump(fcheck, open(fc_path, "w"), indent=1)
        sc = [scorer(p) for p in preds]
        rec = {"ds": ds_name, "qid": qid, "tokens": w * h, **extra, "rows": {n: {"pred": p, "score": s} for n, p, s in zip(names, preds, sc)}}
        if ds_name == "POPE":
            for n, p in zip(names, preds): rec["rows"][n]["label"] = pope_label(p)
        fout.write(json.dumps(rec, default=str) + "\n"); fout.flush(); n_q += 1
        if tlog: tlog.write(json.dumps({"ds": ds_name, "event": "q", "t": time.time()}) + "\n"); tlog.flush()
        for n, s in zip(names, sc): agg.setdefault(n, []).append(s)
        if n_q % 100 == 0:
            line = "; ".join(f"{n} {sum(v) / len(v):.3f}" for n, v in list(agg.items())[:6])
            print(f"[{n_q}] {ds_name} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.2f} s/question) | {line}", flush=True)
    fout.close()
    print(f"SET {ds_name}: {n_ds} questions in the strided subset; " + "; ".join(f"{n} {sum(v) / len(v):.3f}" for n, v in list(agg.items())[:8]), flush=True)
mm_path = os.path.join(args.out, "module_ms.json")
old = json.load(open(mm_path)) if os.path.exists(mm_path) else {}
old.update({n: {"median_ms": statistics.median(v), "mean_ms": sum(v) / len(v), "n": len(v)} for n, v in mod_ms.items() if v})
json.dump(old, open(mm_path, "w"), indent=1)
print(f"DONE {n_q} new questions in {time.time() - t0:.0f}s", flush=True)
os._exit(0)
