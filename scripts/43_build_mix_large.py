"""Extend the fixed 4,000-row training mix to about 32,000 rows (refiner run 2, 2026-11-16). CPU only.

The base mix is built first by scripts/06_build_train_mix.py, unchanged (sha 878b43aa...99b3 must
reproduce). 06 cannot extend a mix, so this script does it:
  1. the base rows come first, in their order, byte-identical (minus any row whose image hash is in
     the extended eval-hash set, rule 4; such drops are reported);
  2. each Cauldron source (train split) is streamed again in the same shuffled order as in 06
     (seed 0, buffer 1000); images whose dHash is in ANY eval set (old and new) are dropped, and
     an image hash already used by another image is dropped (train duplicates);
  3. a source is streamed in passes; each pass takes at most ONE new QA pair per image (random,
     seed 1), so every image is used before any image gets another question. One QA per image as
     in 06 is impossible at this size: Cauldron's infographic_vqa train subset has only 2,118 images
     and about 8,700 usable QA pairs, below 35% of 32,000. The first source (infographic_vqa) is
     built first; if it falls short, every source's target is scaled down by the same factor, so
     the proportions 35/35/15/15 hold and the total is below --n (reported as "scale");
  4. the new rows are shuffled (seed 1) and appended.
Same QA cleaning as 06. New images are stored as the source's own encoded bytes (no re-encoding,
so lossless with respect to the source and about 3x smaller than PNG; the training script decodes
them with PIL and converts to RGB, as it does for 06's PNGs). The dHash is computed on the decoded
RGB image, as in 06.

Usage: python scripts/43_build_mix_large.py --base /workspace/data/mix_quick --hashes H1.json H2.json ... \
           --n 32000 --out /workspace/data/mix_32k
Writes OUT/manifest.jsonl, OUT/images/, OUT/dedup_report.json (incl. manifest sha256, base-prefix sha256).
"""
import argparse, hashlib, io, json, os, random, shutil, sys

import datasets
from datasets import load_dataset
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module  # noqa: E402
dhash = import_module("06_eval_hashes").dhash

MIX = {"infographic_vqa": 0.35, "docvqa": 0.35, "chartqa": 0.15, "textvqa": 0.15}
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--hashes", nargs="+", required=True, help="eval-hash files of scripts/06_eval_hashes.py (one per set or merged)")
ap.add_argument("--n", type=int, default=32000)
ap.add_argument("--cap", type=int, default=12, help="max passes over a source = max new QA pairs per image")
ap.add_argument("--seed", type=int, default=0, help="stream shuffle seed (as in 06)")
ap.add_argument("--out", required=True)
args = ap.parse_args()

os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
base_rows = [json.loads(l) for l in open(os.path.join(args.base, "manifest.jsonl"))]
base_raw = open(os.path.join(args.base, "manifest.jsonl"), "rb").read()
base_rep = json.load(open(os.path.join(args.base, "dedup_report.json")))
assert hashlib.sha256(base_raw).hexdigest() == base_rep["manifest_sha256"]

eval_hashes, per_set = set(), {}
for p in args.hashes:
    d = json.load(open(p))
    hs = set(d["hashes"])
    eval_hashes |= hs
    for spec, r in d["report"].items():
        per_set[spec] = {**r, "hashes": hs if len(d["report"]) == 1 else None}
report = {"base": args.base, "base_manifest_sha256": base_rep["manifest_sha256"], "eval_hashes": len(eval_hashes),
          "eval_sets": {k: {kk: vv for kk, vv in v.items() if kk != "hashes"} for k, v in per_set.items()}}

# 1. base rows, minus eval-hash matches (report per eval set)
hits = {spec: [r["idx"] for r in base_rows if v["hashes"] is not None and r["dhash"] in v["hashes"]] for spec, v in per_set.items()}
report["base_rows_matching_eval_sets"] = {k: len(v) for k, v in hits.items()}
report["base_rows_matching_any"] = sum(r["dhash"] in eval_hashes for r in base_rows)
keep = [r for r in base_rows if r["dhash"] not in eval_hashes]
print("base rows matching eval sets:", json.dumps(report["base_rows_matching_eval_sets"]), flush=True)
for r in keep:   # hard links (no extra disk); a copy if the two folders are on different filesystems
    dst = os.path.join(args.out, r["image"])
    if not os.path.exists(dst):
        try:
            os.link(os.path.join(args.base, r["image"]), dst)
        except OSError:
            shutil.copyfile(os.path.join(args.base, r["image"]), dst)

used_hash = {r["dhash"]: (r["source"], r["image"]) for r in base_rows}          # hash -> the image that owns it
used_qa = {(r["dhash"], r["question"], r["answer"]) for r in base_rows}
rng = random.Random(1)
EXT = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif", "BMP": "bmp", "TIFF": "tif"}
new_rows, report["per_source"] = [], {}
scale = 1.0   # < 1 if a source cannot reach its share: then every source's target shrinks, so the proportions hold
for sub, frac in MIX.items():
    have = sum(r["source"] == sub for r in keep)
    target = round(args.n * frac * scale)
    quota = target - have
    st = {"target_total": target, "base_rows": have, "quota_new": quota, "passes": 0, "scanned": 0, "dup_eval": 0,
          "dup_train": 0, "no_new_qa": 0, "bad_qa": 0, "images_used": 0, "base_images_reused": 0, "kept": 0}
    for p in range(args.cap):   # pass p takes at most ONE new QA pair per image: all images are used before any gets a second
        if st["kept"] >= quota: break
        st["passes"] += 1; kept_before = st["kept"]
        ds = load_dataset("HuggingFaceM4/the_cauldron", sub, split="train", streaming=True)
        ds = ds.cast_column("images", datasets.Sequence(datasets.Image(decode=False)))   # raw bytes; same rows and order
        ds = ds.shuffle(seed=args.seed, buffer_size=1000)
        for i, ex in enumerate(ds):
            if st["kept"] >= quota: break
            st["scanned"] += 1
            raw = ex["images"][0]["bytes"]
            pil = Image.open(io.BytesIO(raw))
            fmt = pil.format
            img = pil.convert("RGB")
            h = dhash(img)
            if h in eval_hashes: st["dup_eval"] += 1; continue
            owner = used_hash.get(h)
            fn = f"images/{sub}_x{i:06d}.{EXT.get(fmt, 'png')}"
            if owner is not None:
                if owner[0] != sub or not owner[1].startswith(f"images/{sub}_"):
                    st["dup_train"] += 1; continue
                fn = owner[1]       # an image of the base mix or of an earlier pass: add another of its questions
            cands = []
            for qa in ex["texts"]:
                q = qa["user"].strip()
                q = q.rsplit("\n", 1)[0] if "\n" in q else q
                a = qa["assistant"].strip().rstrip(".").strip()
                if not q or not a or len(a) > 80: st["bad_qa"] += 1; continue
                if (h, q, a) in used_qa: continue
                cands.append((q, a))
            cands = list(dict.fromkeys(cands))
            if not cands: st["no_new_qa"] += 1; continue
            q, a = rng.choice(cands)
            if owner is None:
                used_hash[h] = (sub, fn)
                if fmt in EXT:
                    open(os.path.join(args.out, fn), "wb").write(raw)
                else:
                    img.save(os.path.join(args.out, fn))
                st["images_used"] += 1
            else:
                st["base_images_reused"] += 1
            used_qa.add((h, q, a))
            new_rows.append({"source": sub, "question": q, "answer": a, "image": fn, "dhash": h, "phase": 2})
            st["kept"] += 1
            if st["scanned"] % 2000 == 0: print(sub, st, flush=True)
        if st["kept"] == kept_before: break   # nothing new in a whole pass: the source is exhausted
    report["per_source"][sub] = st
    print(sub, st, flush=True)
    if st["kept"] < quota:
        scale = min(scale, (have + st["kept"]) / (args.n * frac))
        print(f"{sub} reaches only {have + st['kept']} of {target} rows: all targets scaled by {scale:.4f}", flush=True)
        assert sub == next(iter(MIX)), "only the first source may set the scale (the others are built after it)"
report["scale"] = scale

rng.shuffle(new_rows)
with open(os.path.join(args.out, "manifest.jsonl"), "w") as f:
    for i, r in enumerate(keep):
        f.write(json.dumps({"idx": i, **{k: v for k, v in r.items() if k != "idx"}}) + "\n")
    prefix_len = f.tell()
    for i, r in enumerate(new_rows, len(keep)):
        f.write(json.dumps({"idx": i, **r}) + "\n")
raw = open(os.path.join(args.out, "manifest.jsonl"), "rb").read()
report["n"] = len(keep) + len(new_rows)
report["n_base_rows_kept"] = len(keep)
report["source_totals"] = {s: sum(r["source"] == s for r in keep + new_rows) for s in MIX}
report["base_prefix_sha256"] = hashlib.sha256(raw[:prefix_len]).hexdigest()
report["base_prefix_identical_to_base_manifest"] = raw[:prefix_len] == base_raw
report["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
json.dump(report, open(os.path.join(args.out, "dedup_report.json"), "w"), indent=1)
print("DONE", json.dumps(report), flush=True)
os._exit(0)
