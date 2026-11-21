"""Refiner run 3 (2026-11-21): held-out validation split of the 28,322-row mix and near-duplicate guard.
CPU only (numpy), no model, no images opened (uses the manifest's dHashes).

Rule (notes/decisions.md, "Refiner run 3 rule (coordinator)" and the review amendments of 2026-11-21):
  * held-out rows only from rows after the first 4,000 (--n_base), and only from images that are NOT among
    the first 4,000 rows' images and are more than --near (4) bits away from every one of them (256-bit
    dHash, Hamming distance);
  * sampled BY IMAGE: per source, the eligible images are shuffled with random.Random(seed) and taken whole
    (all their rows) until the source's row quota round(n_val * share) is reached (35/35/15/15); the last
    image may overshoot the quota (reported);
  * training rows = all other rows, minus (a) rows with index >= n_base whose image is within --near bits of
    any evaluation image (eight sets, the hash files given), (b) rows with index >= n_base within --near bits
    of a held-out image (distance 0 = the same image). The first n_base rows are never dropped (asserted:
    the base prefix stays complete and in order). The mix manifest and its sha256 are unchanged; only
    train.jsonl / val.jsonl are written;
  * image file <-> dHash must be 1:1 in the manifest (asserted).
Report: counts at 4 / 8 / 12 bits for training-vs-each-eval-file, base-vs-each-eval-file and
training-vs-held-out; the dropped row ids; the evaluation hashes within --near bits of any base-prefix image
and of any final training image (the list the summary's sensitivity line excludes); dHash popcount
statistics (low-popcount hashes, e.g. near-blank pages, make "near" matches less meaningful).
The InfographicVQA and DocVQA validation hashes are stored together in one file, so they are counted together.

Writes OUT/train.jsonl, OUT/val.jsonl (lines byte-identical to the manifest's), OUT/split_report.json.
Usage: python scripts/88_refiner3_split.py --mix /workspace/data/mix_32k --out /workspace/data/r3_split \
           --hashes outputs/results/refiner_run2/dedup/hash_*.json [--n_val 1000] [--seed 0] [--near 4]
"""
import argparse, hashlib, json, os, random, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from merger.hamming import min_dist, popcount, to_bytes  # noqa: E402

SHARE = {"infographic_vqa": 0.35, "docvqa": 0.35, "chartqa": 0.15, "textvqa": 0.15}
RUN_B_SHA = "6fcbeda25418c17fb8221bb325c79ff067e838d88eaf707f1b34c64be4eed4bf"
TH = (4, 8, 12)

ap = argparse.ArgumentParser()
ap.add_argument("--mix", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--hashes", nargs="+", required=True, help="evaluation-hash files of scripts/06_eval_hashes.py")
ap.add_argument("--expect_sha", default=RUN_B_SHA, help="sha256 of manifest.jsonl ('' = do not check; tests only)")
ap.add_argument("--n_base", type=int, default=4000)
ap.add_argument("--n_val", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--near", type=int, default=4)
args = ap.parse_args()

raw = open(os.path.join(args.mix, "manifest.jsonl"), "rb").read()
sha = hashlib.sha256(raw).hexdigest()
if args.expect_sha:
    assert sha == args.expect_sha, f"manifest sha256 {sha} != expected {args.expect_sha}"
lines = raw.split(b"\n")
assert lines[-1] == b"", "manifest must end with a newline"
lines = lines[:-1]
rows = [json.loads(l) for l in lines]
N = len(rows)
assert [r["idx"] for r in rows] == list(range(N)), "idx must equal the line number"
assert N > args.n_base

# C4: image file <-> dHash 1:1
img2h, h2img = {}, {}
for r in rows:
    img2h.setdefault(r["image"], set()).add(r["dhash"]); h2img.setdefault(r["dhash"], set()).add(r["image"])
bad = {k: sorted(v) for k, v in img2h.items() if len(v) > 1} | {k: sorted(v) for k, v in h2img.items() if len(v) > 1}
assert not bad, f"image file <-> dHash is not 1:1: {list(bad.items())[:5]}"

# distances, per image (= per hash, 1:1)
H = sorted(h2img)
hpos = {h: i for i, h in enumerate(H)}
HB = to_bytes(H)
row_h = np.array([hpos[r["dhash"]] for r in rows])
base_imgs = sorted({hpos[r["dhash"]] for r in rows[:args.n_base]})
d_base = min_dist(HB, HB[base_imgs])                                   # [n_images] distance to the nearest base image (0 for base images)
evals = {}
for p in args.hashes:
    d = json.load(open(p))
    label = " + ".join(d["report"])
    evals[label] = sorted(set(d["hashes"]))
E_all = sorted(set().union(*evals.values()))
EB = to_bytes(E_all)
d_eval, d_eval_rev = min_dist(HB, EB, return_b=True)                   # per image: nearest eval image; per eval hash: nearest mix image
per_file = {lab: min_dist(HB, to_bytes(hs)) for lab, hs in evals.items()}

# (a) rows after the base prefix that are near an evaluation image
drop_eval = [r["idx"] for r in rows[args.n_base:] if d_eval[row_h[r["idx"]]] <= args.near]

# held-out: eligible images (not base, > near bits from every base image, not near an eval image), sampled by image
rng = random.Random(args.seed)
img_rows = {}
for r in rows:
    img_rows.setdefault(hpos[r["dhash"]], []).append(r["idx"])
held, per_source = [], {}
for src, share in SHARE.items():
    quota = round(args.n_val * share)
    elig = sorted({row_h[r["idx"]] for r in rows[args.n_base:] if r["source"] == src})
    elig = [i for i in elig if d_base[i] > args.near and d_eval[i] > args.near]
    assert all(min(img_rows[i]) >= args.n_base for i in elig)
    order = list(elig)
    rng.shuffle(order)
    took, n_rows = [], 0
    for i in order:
        if n_rows >= quota: break
        took.append(i); n_rows += len(img_rows[i])
    assert n_rows >= quota, f"{src}: only {n_rows} held-out rows available for a quota of {quota}"
    held += [j for i in took for j in img_rows[i]]
    per_source[src] = {"rows_total": sum(r["source"] == src for r in rows), "rows_after_base": sum(r["source"] == src for r in rows[args.n_base:]),
                       "eligible_images": len(elig), "held_out_images": len(took), "quota": quota, "held_out": n_rows,
                       "overshoot": n_rows - quota}
held = sorted(held)
held_set = set(held)
held_imgs = sorted({row_h[i] for i in held})
d_held = min_dist(HB, HB[held_imgs])                                   # per image: nearest held-out image (0 for held-out images)

# (b) rows after the base prefix near (or equal to) a held-out image
drop_held = [r["idx"] for r in rows[args.n_base:] if r["idx"] not in held_set and d_held[row_h[r["idx"]]] <= args.near]
assert all(d_held[row_h[i]] > args.near for i in range(args.n_base)), "a base-prefix image is near a held-out image"
dropped = set(drop_eval) | set(drop_held)
train = [r["idx"] for r in rows if r["idx"] not in held_set and r["idx"] not in dropped]
val = held
assert not set(train) & set(val) and len(train) + len(val) + len(dropped - held_set) == N
assert train[:args.n_base] == list(range(args.n_base)), "the base prefix must stay complete and first"
tr_h = np.array([row_h[i] for i in train])
assert (d_held[tr_h] > args.near).all(), "a training image is near a held-out image"
for src in SHARE:
    per_source[src]["dropped_near_eval"] = sum(rows[i]["source"] == src for i in drop_eval)
    per_source[src]["dropped_near_held_out"] = sum(rows[i]["source"] == src for i in drop_held)
    per_source[src]["train"] = sum(rows[i]["source"] == src for i in train)

# near-duplicate counts at 4 / 8 / 12 bits
base_h = np.array([row_h[i] for i in range(args.n_base)])
near = {"train_rows_vs_eval_file": {lab: {t: int((d[tr_h] <= t).sum()) for t in TH} for lab, d in per_file.items()},
        "base_rows_vs_eval_file": {lab: {t: int((d[base_h] <= t).sum()) for t in TH} for lab, d in per_file.items()},
        "train_rows_vs_held_out": {t: int((d_held[tr_h] <= t).sum()) for t in TH}}
d_eval_base = min_dist(EB, HB[base_imgs])
d_eval_train = min_dist(EB, HB[sorted(set(tr_h.tolist()))])
eval_near_base = [E_all[i] for i in np.nonzero(d_eval_base <= args.near)[0]]
eval_near_train = [E_all[i] for i in np.nonzero(d_eval_train <= args.near)[0]]
pc_mix, pc_eval = popcount(HB), popcount(EB)

os.makedirs(args.out, exist_ok=True)
out = {}
for name, ids in (("train", train), ("val", val)):
    blob = b"".join(lines[i] + b"\n" for i in ids)
    open(os.path.join(args.out, f"{name}.jsonl"), "wb").write(blob)
    out[name] = {"rows": len(ids), "sha256": hashlib.sha256(blob).hexdigest()}
report = {"mix": args.mix, "manifest_sha256": sha, "manifest_rows": N, "manifest_images": len(H), "n_base": args.n_base,
          "n_val_asked": args.n_val, "seed": args.seed, "near_bits": args.near, "shares": SHARE, "eval_hash_files": args.hashes,
          "eval_hashes": len(E_all),
          "eligibility": "image of a row with idx >= n_base, not among the first n_base rows' images, > near bits from every base "
                         "image and from every evaluation image",
          "selection": "per source in SHARE order: random.Random(seed).shuffle(eligible images sorted by hash), whole images taken "
                       "until the row quota round(n_val * share) is reached",
          "train_rows": len(train), "val_rows": len(val), "val_images": len(held_imgs),
          "dropped_near_eval_rows": len(drop_eval), "dropped_near_held_out_rows": len(drop_held), "removed_rows": len(dropped - held_set),
          "per_source": per_source, "near_duplicates": near,
          "eval_hashes_near_base_prefix": eval_near_base, "eval_hashes_near_train": eval_near_train,
          "popcount": {"mix_images_le8": int((pc_mix <= 8).sum()), "mix_images_median": float(np.median(pc_mix)),
                       "eval_hashes_le8": int((pc_eval <= 8).sum()), "eval_hashes_median": float(np.median(pc_eval))},
          "train_sha256": out["train"]["sha256"], "val_sha256": out["val"]["sha256"], "base_prefix_in_train": True,
          "image_file_dhash_one_to_one": True, "val_idx": val, "dropped_near_eval_idx": drop_eval, "dropped_near_held_out_idx": drop_held}
json.dump(report, open(os.path.join(args.out, "split_report.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in report.items() if not k.endswith("_idx") and not k.startswith("eval_hashes_near")}, indent=1))
print(f"eval hashes near the base prefix: {len(eval_near_base)}; near the final training set: {len(eval_near_train)}")
print("DONE")
