"""Evaluate one merger checkpoint (6x6 at the 560-budget resolution, 140 tokens) on full
InfographicVQA val + DocVQA val, with the same prompt, decoding (non-thinking, greedy) and ANLS
as the Arm A run, then compare paired against that run's stored predictions.

Usage: python scripts/09_eval_quick.py --ckpt /workspace/ckpt/armB_quick_s0/merger_final.pt --name armB-6x6
"""
import argparse, json, os, random, sys, time
import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from merger.modules import build_merger  # noqa: E402
from merger.patch_gemma import MergerPatch, TrainableProjector, set_pooling_kernel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--res_dir", default="/workspace/results/smoke_armA")
ap.add_argument("--n", type=int, default=0, help="items per dataset (0 = full val)")
args = ap.parse_args()

MID = "google/gemma-4-E4B-it"
SUFFIX = "\nAnswer the question using a single word or phrase."
sys.path.insert(0, os.path.dirname(__file__))


def lev(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred, golds, tau=0.5):  # identical to smoke_armA.py
    p = " ".join(pred.strip().lower().split())
    best = 0.0
    for g in golds:
        g = " ".join(g.strip().lower().split())
        if not g and not p: return 1.0
        nl = lev(p, g) / max(len(p), len(g), 1)
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best


ck = torch.load(args.ckpt, map_location="cpu")
merger = None
if ck.get("state_dict") is not None:
    merger = build_merger(ck["arm"]).cuda().eval()
    merger.load_state_dict(ck["state_dict"])
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
MergerPatch(model, merger)
if ck.get("projector_weight") is not None:  # rule 1 amendment 2026-11-06
    proj = TrainableProjector(model.model.embed_vision).cuda().eval()
    with torch.no_grad():
        proj.weight.copy_(ck["projector_weight"].cuda())
    proj.swap(model, "trainable")
print(f"loaded {args.ckpt}: merger={'yes' if merger is not None else 'no'}, "
      f"projector={'trained' if ck.get('projector_weight') is not None else 'stock'}", flush=True)
set_pooling_kernel(model, 6)
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)

out_path = os.path.join(args.res_dir, f"preds_{args.name}.jsonl")
done = set()
if os.path.exists(out_path):
    done = {(r["ds"], r["qid"]) for r in map(json.loads, open(out_path))}
fout = open(out_path, "a")
t0 = time.time(); i = 0
for cfg in ["InfographicVQA", "DocVQA"]:
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", cfg, split="validation", streaming=True)):
        if args.n and j >= args.n: break
        if (cfg, str(ex["questionId"])) in done: continue
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ex["question"] + SUFFIX}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        b = proc(text=[prompt], images=[[ex["image"].convert("RGB")]], max_soft_tokens=140,
                 pooling_kernel_size=6, return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = model.generate(**b, max_new_tokens=32, do_sample=False)
        pred = proc.decode(o[0, b["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        fout.write(json.dumps({"setting": args.name, "ds": cfg, "qid": str(ex["questionId"]),
                               "question": ex["question"], "answers": list(ex["answers"]), "pred": pred,
                               "anls": anls(pred, list(ex["answers"])),
                               "n_image_tokens": int((b["input_ids"] == img_tok).sum())}) + "\n")
        fout.flush(); i += 1
        if i % 200 == 0:
            print(f"[{i}] {cfg} {time.time()-t0:.0f}s", flush=True)
fout.close()

# paired comparison against the Arm A run (same items, same scoring)
rows = {}
for path in [os.path.join(args.res_dir, "preds.jsonl"), out_path]:
    for r in map(json.loads, open(path)):
        rows[(r["setting"], r["ds"], r["qid"])] = r["anls"]
extra = [s for s in ["armB-6x6"] if s != args.name and os.path.exists(os.path.join(args.res_dir, f"preds_{s}.jsonl"))]
for s in extra:
    for r in map(json.loads, open(os.path.join(args.res_dir, f"preds_{s}.jsonl"))):
        rows[(r["setting"], r["ds"], r["qid"])] = r["anls"]
settings = ["stock-140", "stock-280", "stock-560", "armA-6x6"] + extra + [args.name]


def boot(x, reps=2000):
    rng = random.Random(0); n = len(x)
    m = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps)]


lines = [f"{args.name} ({args.ckpt}) vs stored runs; full val, non-thinking, greedy, ANLS; "
         f"git {os.environ.get('GIT_COMMIT', 'unknown')}", ""]
for ds in ["InfographicVQA", "DocVQA"]:
    qs = sorted({q for (s, d, q) in rows if d == ds and all((s2, d, q) in rows for s2 in settings)})
    lines.append(f"## {ds} (n={len(qs)})")
    for s in settings:
        x = [rows[(s, ds, q)] for q in qs]; lo, hi = boot(x)
        lines.append(f"{s:12s} ANLS={sum(x)/len(x):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    for ref in ["armA-6x6"] + extra + ["stock-140", "stock-560"]:
        d = [rows[(args.name, ds, q)] - rows[(ref, ds, q)] for q in qs]; lo, hi = boot(d)
        lines.append(f"{args.name} - {ref}: {sum(d)/len(d):+.3f}  paired 95% CI [{lo:+.3f}, {hi:+.3f}]")
    lines.append("")
open(os.path.join(args.res_dir, f"summary_{args.name}.txt"), "w").write("\n".join(lines))
print("\n".join(lines), flush=True)
os._exit(0)
