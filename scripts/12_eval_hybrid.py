"""Evaluate one hybrid checkpoint (stock-140 input + merger residual) on full InfographicVQA val
+ DocVQA val, with the same prompt, decoding (non-thinking, greedy) and ANLS as the Arm A run,
then compare paired against the stored predictions (stock-140/280/560 and other arms).

Also reports the resolution-sensitive subset (stock-140 wrong, stock-560 right; right = ANLS >= 0.5).

Usage: python scripts/12_eval_hybrid.py --ckpt /workspace/ckpt_hybrid/hybH_quick_s0/merger_final.pt \
           --name hybH [--compare armB-6x6-rerun hybBwide]
"""
import argparse, json, os, random, sys, time
import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from merger.modules import build_merger  # noqa: E402
from merger.patch_gemma import HybridPatch, set_pooling_kernel, token_grid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--compare", nargs="*", default=["armB-6x6-rerun"], help="other preds_<name>.jsonl to compare with")
ap.add_argument("--res_dir", default="/workspace/results/smoke_armA")
ap.add_argument("--n", type=int, default=0, help="items per dataset (0 = full val)")
args = ap.parse_args()

MID = "google/gemma-4-E4B-it"
SUFFIX = "\nAnswer the question using a single word or phrase."


def lev(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred, golds, tau=0.5):  # identical to smoke_armA.py / 09_eval_quick.py
    p = " ".join(pred.strip().lower().split())
    best = 0.0
    for g in golds:
        g = " ".join(g.strip().lower().split())
        if not g and not p: return 1.0
        nl = lev(p, g) / max(len(p), len(g), 1)
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best


ck = torch.load(args.ckpt, map_location="cpu")
assert ck.get("hybrid"), "not a hybrid checkpoint"
merger = build_merger(ck["arm"]).cuda().eval()
merger.load_state_dict(ck["state_dict"])
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
patch = HybridPatch(model, merger)
print(f"loaded {args.ckpt}: hybrid arm {ck['arm']}", flush=True)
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
        img = ex["image"].convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ex["question"] + SUFFIX}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        b = proc(text=[prompt], images=[[img]], max_soft_tokens=140, pooling_kernel_size=3,
                 return_tensors="pt").to("cuda")  # the stock-140 input
        hi = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt")
        aligned = token_grid(hi["image_position_ids"][0], 6) == token_grid(b["image_position_ids"][0], 3)
        with torch.no_grad():
            if aligned:
                set_pooling_kernel(model, 6); patch.mode = "capture"
                model.model.vision_tower(pixel_values=hi["pixel_values"].cuda(),
                                         pixel_position_ids=hi["image_position_ids"].cuda())
            set_pooling_kernel(model, 3); patch.mode = "hybrid" if aligned else "stock"
            o = model.generate(**b, max_new_tokens=32, do_sample=False)
        patch.mode, patch.hi = "stock", None
        pred = proc.decode(o[0, b["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        fout.write(json.dumps({"setting": args.name, "ds": cfg, "qid": str(ex["questionId"]),
                               "question": ex["question"], "answers": list(ex["answers"]), "pred": pred,
                               "anls": anls(pred, list(ex["answers"])), "hybrid_applied": bool(aligned),
                               "n_image_tokens": int((b["input_ids"] == img_tok).sum())}) + "\n")
        fout.flush(); i += 1
        if i % 200 == 0:
            print(f"[{i}] {cfg} {time.time()-t0:.0f}s", flush=True)
fout.close()

# paired comparison against the stored runs (same items, same scoring)
rows, applied = {}, {}
extra = [s for s in args.compare if s != args.name and os.path.exists(os.path.join(args.res_dir, f"preds_{s}.jsonl"))]
for path in [os.path.join(args.res_dir, "preds.jsonl"), out_path] + \
        [os.path.join(args.res_dir, f"preds_{s}.jsonl") for s in extra]:
    for r in map(json.loads, open(path)):
        rows[(r["setting"], r["ds"], r["qid"])] = r["anls"]
        if r["setting"] == args.name: applied[(r["ds"], r["qid"])] = r.get("hybrid_applied", True)
settings = ["stock-140", "stock-280", "stock-560", "armA-6x6"] + extra + [args.name]


def boot(x, reps=2000):
    rng = random.Random(0); n = len(x)
    m = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps)]


lines = [f"{args.name} ({args.ckpt}) vs stored runs; full val, non-thinking, greedy, ANLS; "
         f"git {os.environ.get('GIT_COMMIT', 'unknown')}", ""]
for ds in ["InfographicVQA", "DocVQA"]:
    qs = sorted({q for (s, d, q) in rows if d == ds and all((s2, d, q) in rows for s2 in settings)})
    if not qs: continue
    n_app = sum(applied.get((ds, q), True) for q in qs)
    lines.append(f"## {ds} (n={len(qs)}; hybrid residual applied on {n_app})")
    for s in settings:
        x = [rows[(s, ds, q)] for q in qs]; lo, hi_ = boot(x)
        lines.append(f"{s:16s} ANLS={sum(x)/len(x):.3f}  95% CI [{lo:.3f}, {hi_:.3f}]")
    for ref in ["stock-140", "stock-280", "stock-560"] + extra:
        d = [rows[(args.name, ds, q)] - rows[(ref, ds, q)] for q in qs]; lo, hi_ = boot(d)
        lines.append(f"{args.name} - {ref}: {sum(d)/len(d):+.3f}  paired 95% CI [{lo:+.3f}, {hi_:+.3f}]")
    ok = lambda s, q: rows[(s, ds, q)] >= 0.5
    hard = [q for q in qs if not ok("stock-140", q) and ok("stock-560", q)]
    lines.append(f"resolution-sensitive subset (stock-140 wrong, stock-560 right): {len(hard)}")
    for s in ["stock-280"] + extra + [args.name]:
        if hard: lines.append(f"   {s:16s} right on {sum(ok(s, q) for q in hard)/len(hard):.3f}")
    w = sum(ok(args.name, q) and not ok("stock-140", q) for q in qs)
    l = sum(ok("stock-140", q) and not ok(args.name, q) for q in qs)
    lines.append(f"vs stock-140: {args.name} wins {w}, loses {l}")
    lines.append("")
open(os.path.join(args.res_dir, f"summary_{args.name}.txt"), "w").write("\n".join(lines))
print("\n".join(lines), flush=True)
os._exit(0)
