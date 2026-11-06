"""Smoke test: Arm A (6x6 pool at the 560-budget resolution, 140 tokens) vs stock budgets.

InfographicVQA val + DocVQA val, first N items of each (streamed), non-thinking, greedy, ANLS.
Per-item predictions -> /workspace/results/smoke_armA/preds.jsonl ; summary -> summary.txt
"""
import json, os, random, sys, time
import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
MID = "google/gemma-4-E4B-it"
OUT = "/workspace/results/smoke_armA"; os.makedirs(OUT, exist_ok=True)
SETTINGS = {  # name: (max_soft_tokens, pooling_kernel_size)
    "stock-140": (140, 3),
    "stock-280": (280, 3),
    "stock-560": (560, 3),
    "armA-6x6": (140, 6),  # max_patches = 140*36 = 5040, same patch budget as stock-560
}
PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."

def lev(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def anls(pred, golds, tau=0.5):
    p = " ".join(pred.strip().lower().split())
    best = 0.0
    for g in golds:
        g = " ".join(g.strip().lower().split())
        if not g and not p: return 1.0
        nl = lev(p, g) / max(len(p), len(g), 1)
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best

def iter_items(cfg, n):  # stream lazily: full InfoVQA images don't fit in RAM together
    ds = load_dataset("lmms-lab/DocVQA", cfg, split="validation", streaming=True)
    for j, ex in enumerate(ds):
        if n and j >= n: break
        yield {"ds": cfg, "qid": str(ex["questionId"]), "question": ex["question"],
               "answers": list(ex["answers"]), "image": ex["image"].convert("RGB")}

t0 = time.time()
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cuda").eval()
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)

# resume: skip (ds, qid) already done for every setting
done = {}
if os.path.exists(f"{OUT}/preds.jsonl"):
    for line in open(f"{OUT}/preds.jsonl"):
        r = json.loads(line); done.setdefault((r["ds"], r["qid"]), set()).add(r["setting"])
done = {key for key, s in done.items() if s == set(SETTINGS)}
print(f"model loaded {time.time()-t0:.0f}s; resuming past {len(done)} finished items", flush=True)

fout = open(f"{OUT}/preds.jsonl", "a")
scores = {s: {"InfographicVQA": [], "DocVQA": []} for s in SETTINGS}
i = 0
for it in (x for cfg in ["InfographicVQA", "DocVQA"] for x in iter_items(cfg, N)):
    i += 1
    if (it["ds"], it["qid"]) in done: continue
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": it["question"] + PROMPT_SUFFIX}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    for name, (mst, k) in SETTINGS.items():
        model.config.vision_config.pooling_kernel_size = k  # same object as vision_tower.config
        # rule 6: pass both explicitly on every call
        b = proc(text=[prompt], images=[[it["image"]]], max_soft_tokens=mst, pooling_kernel_size=k,
                 return_tensors="pt").to("cuda")
        n_img = int((b["input_ids"] == img_tok).sum())
        torch.cuda.synchronize(); t = time.time()
        with torch.no_grad():
            out = model.generate(**b, max_new_tokens=32, do_sample=False)
        torch.cuda.synchronize(); dt = time.time() - t
        pred = proc.decode(out[0, b["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        s = anls(pred, it["answers"])
        scores[name][it["ds"]].append(s)
        fout.write(json.dumps({"setting": name, "ds": it["ds"], "qid": it["qid"], "question": it["question"],
                               "answers": it["answers"], "pred": pred, "anls": s, "n_image_tokens": n_img,
                               "img_wh": list(it["image"].size), "gen_s": round(dt, 3)}) + "\n")
    fout.flush()
    if i % 50 == 0:
        msg = " | ".join(f"{n}: " + "/".join(f"{sum(v)/max(len(v),1):.3f}" for v in d.values()) for n, d in scores.items())
        print(f"[{i} items, {it['ds']}] {time.time()-t0:.0f}s  (InfoVQA/DocVQA ANLS this session) {msg}", flush=True)
fout.close()

# final scores from the whole file (covers resumed runs); dedupe and align by (ds, qid)
rows = {}
for line in open(f"{OUT}/preds.jsonl"):
    r = json.loads(line); rows[(r["setting"], r["ds"], r["qid"])] = r["anls"]
keys = {dsn: sorted({q for (s, d, q) in rows if d == dsn and all((s2, d, q) in rows for s2 in SETTINGS)})
        for dsn in ["InfographicVQA", "DocVQA"]}
scores = {s: {dsn: [rows[(s, dsn, q)] for q in keys[dsn]] for dsn in keys} for s in SETTINGS}

def boot_ci(x, reps=2000, seed=0):
    rng = random.Random(seed); n = len(x)
    means = sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps)]

lines = [f"Arm A test, {'full' if not N else f'first {N} of'} val split (lmms-lab/DocVQA), non-thinking, greedy, ANLS", ""]
for dsn in ["InfographicVQA", "DocVQA"]:
    lines.append(f"## {dsn} (n={len(keys[dsn])})")
    for name in SETTINGS:
        x = scores[name][dsn]; lo, hi = boot_ci(x)
        lines.append(f"{name:10s} ANLS={sum(x)/len(x):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    for ref in ["stock-140", "stock-560"]:
        d = [a - b for a, b in zip(scores["armA-6x6"][dsn], scores[ref][dsn])]; lo, hi = boot_ci(d)
        lines.append(f"armA - {ref}: {sum(d)/len(d):+.3f}  paired 95% CI [{lo:+.3f}, {hi:+.3f}]")
    lines.append("")
open(f"{OUT}/summary.txt", "w").write("\n".join(lines))
print("\n".join(lines), flush=True)
print(f"total {time.time()-t0:.0f}s", flush=True)
os._exit(0)  # avoid the datasets-streaming shutdown crash
