"""Evaluate the refiners of scripts/36 on InfographicVQA val and DocVQA val (frozen Gemma 4 E4B).

Per question one batched greedy generation (non-thinking, max 32 new tokens): row 0 = the stock
tokens at budget R, row a = arm a's refined tokens. The stock row is the paired reference on the
same code path and in the same batch. ANLS as in the earlier evaluations. Also times each
refiner module (GPU-synchronised, median) so its cost can be added to the budget's time.

Usage: python scripts/37_eval_refiners.py --ckpt_dir /workspace/ckpt_refiner/rung140 --rung 140 \
           --out /workspace/results/refiner/rung140 [--n 2000]
"""
import argparse, glob, json, os, statistics, sys, time

import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from merger.mixed import Injector, anls, prompt_for  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.refiner import build_refiner  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt_dir", required=True)
ap.add_argument("--tag", default="final")
ap.add_argument("--rung", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=2000, help="questions per dataset")
ap.add_argument("--every", type=int, nargs=2, default=[1, 2], help="stride over the validation questions: InfographicVQA, DocVQA")
ap.add_argument("--max-new", type=int, default=32)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID, dev, R = "google/gemma-4-E4B-it", "cuda", args.rung
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()
core, vt = model.model, model.model.vision_tower
inj = Injector(model)
names, mods = ["stock"], [None]
for path in sorted(glob.glob(os.path.join(args.ckpt_dir, f"*_{args.tag}.pt"))):
    ck = torch.load(path, map_location="cpu")
    assert ck["rung"] == R, path
    m = build_refiner(ck["arch"]).to(dev).eval(); m.load_state_dict(ck["state_dict"])
    names.append(ck["spec"]); mods.append(m)
B = len(names)
print(json.dumps({"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "rows": names, "args": vars(args)}), flush=True)
pad_id = proc.tokenizer.pad_token_id

path = os.path.join(args.out, "preds.jsonl")
done = {(r["ds"], r["qid"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
fout = open(path, "a")
agg, mod_ms, t0, n_q = {}, {n: [] for n in names[1:]}, time.time(), 0
for ds, every in zip(["InfographicVQA", "DocVQA"], args.every):
    k = 0
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
        if k >= args.n: break
        if j % every: continue
        k += 1
        qid = str(ex["questionId"])
        if (ds, qid) in done: continue
        golds = list(ex["answers"])
        b = proc(text=[prompt_for(proc, ex["question"], ("image", "text"))], images=[[ex["image"].convert("RGB")]],
                 max_soft_tokens=R, pooling_kernel_size=3, return_tensors="pt").to(dev)
        w, h = token_grid(b["image_position_ids"][0], 3)
        with torch.no_grad():
            T = vt(pixel_values=b["pixel_values"], pixel_position_ids=b["image_position_ids"]).last_hidden_state
            grid = T.reshape(h, w, -1)
            rows = [grid.float()]
            for name, m in zip(names[1:], mods[1:]):
                torch.cuda.synchronize(); a = time.perf_counter()
                rows.append(m(grid))
                torch.cuda.synchronize(); mod_ms[name].append((time.perf_counter() - a) * 1000)
            feats = core.embed_vision(inputs_embeds=torch.stack(rows).reshape(B, h * w, -1).to(T.dtype))
            kw = {key: b[key].repeat(B, 1) for key in ("input_ids", "attention_mask", "mm_token_type_ids") if key in b}
            inj.feats = [feats.reshape(-1, feats.shape[-1])]
            try:
                o = model.generate(**kw, pixel_values=b["pixel_values"], image_position_ids=b["image_position_ids"],
                                   max_new_tokens=args.max_new, do_sample=False)
            finally:
                inj.feats = None
        n_in = b["input_ids"].shape[1]
        preds = [proc.decode(o[i, n_in:], skip_special_tokens=True).strip() for i in range(B)]
        sc = [anls(p, golds) for p in preds]
        fout.write(json.dumps({"ds": ds, "qid": qid, "answers": golds, "tokens": w * h,
                               "rows": {n: {"pred": p, "anls": s} for n, p, s in zip(names, preds, sc)}}) + "\n")
        fout.flush(); n_q += 1
        for n, s in zip(names, sc): agg.setdefault((ds, n), []).append(s)
        if n_q % 100 == 0:
            line = "; ".join(f"{n} {sum(v) / len(v):.3f}" for (d, n), v in agg.items() if d == ds)
            print(f"[{n_q}] {ds} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.2f} s/question) | {line}", flush=True)
fout.close()
json.dump({n: {"median_ms": statistics.median(v), "mean_ms": sum(v) / len(v), "n": len(v)} for n, v in mod_ms.items() if v},
          open(os.path.join(args.out, "module_ms.json"), "w"), indent=1)
print("FINAL " + "; ".join(f"{d}/{n} {sum(v) / len(v):.3f} (n={len(v)})" for (d, n), v in agg.items()), flush=True)
print("DONE", flush=True)
os._exit(0)
