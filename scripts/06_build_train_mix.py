"""Build a fixed, deduplicated training mix on local disk (rules 3 and 4).

Every arm trains on exactly these examples, in the same order. Sources: The Cauldron
subsets built from the *train* splits of InfographicVQA, DocVQA, ChartQA and TextVQA. One QA pair
per image, chosen with a fixed seed. Images whose dHash matches any eval-image hash are
dropped, as are repeated train images. Images are saved losslessly (PNG).

Usage: python scripts/06_build_train_mix.py --n 4000 --hashes /workspace/data/eval_hashes.json \
           --out /workspace/data/mix_quick
Writes: OUT/manifest.jsonl, OUT/images/*.png, OUT/dedup_report.json (incl. manifest sha256)
"""
import argparse, hashlib, json, os, random, sys
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module  # noqa: E402
dhash = import_module("06_eval_hashes").dhash

MIX = {"infographic_vqa": 0.35, "docvqa": 0.35, "chartqa": 0.15, "textvqa": 0.15}

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=4000)
ap.add_argument("--hashes", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

rng = random.Random(args.seed)
os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
eval_hashes = set(json.load(open(args.hashes))["hashes"])
seen = set()
report = {"eval_hashes": len(eval_hashes), "per_source": {}}
rows = []
for sub, frac in MIX.items():
    quota = round(args.n * frac)
    ds = load_dataset("HuggingFaceM4/the_cauldron", sub, split="train", streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=1000)
    st = {"quota": quota, "scanned": 0, "dup_eval": 0, "dup_train": 0, "bad": 0, "kept": 0}
    for ex in ds:
        if st["kept"] >= quota: break
        st["scanned"] += 1
        img = ex["images"][0].convert("RGB")
        h = dhash(img)
        if h in eval_hashes: st["dup_eval"] += 1; continue
        if h in seen: st["dup_train"] += 1; continue
        qa = rng.choice(ex["texts"])
        q = qa["user"].strip()
        q = q.rsplit("\n", 1)[0] if "\n" in q else q  # drop the Cauldron instruction line
        a = qa["assistant"].strip().rstrip(".").strip()
        if not q or not a or len(a) > 80: st["bad"] += 1; continue
        seen.add(h)
        fn = f"images/{sub}_{st['kept']:05d}.png"
        img.save(os.path.join(args.out, fn))
        rows.append({"source": sub, "question": q, "answer": a, "image": fn, "dhash": h})
        st["kept"] += 1
    report["per_source"][sub] = st
    print(sub, st, flush=True)

rng.shuffle(rows)  # fixed training order shared by every arm
with open(os.path.join(args.out, "manifest.jsonl"), "w") as f:
    for i, r in enumerate(rows):
        f.write(json.dumps({"idx": i, **r}) + "\n")
report["n"] = len(rows)
report["manifest_sha256"] = hashlib.sha256(open(os.path.join(args.out, "manifest.jsonl"), "rb").read()).hexdigest()
json.dump(report, open(os.path.join(args.out, "dedup_report.json"), "w"), indent=1)
print("DONE", json.dumps(report), flush=True)
os._exit(0)
