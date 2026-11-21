"""Refiner run 3 (2026-11-21): held-out validation split of the 28,322-row mix. CPU only, no model.

Rule (notes/decisions.md, "Refiner run 3 rule (coordinator)"):
  * about --n_val (1,000) held-out rows, drawn ONLY from rows after the first 4,000 (the base mix that
    the run-1 / run-2 checkpoints were trained on), in the 35/35/15/15 source proportions, with a
    fixed seed;
  * split by image: every training row whose image hash (`dhash`) equals a held-out row's is removed
    from training.
Implementation choice (reported): a row after the first 4,000 is eligible only if its image hash
does NOT occur in the first 4,000 rows. The mix re-uses base images for new questions (scripts/43:
7,795 of the 8,513 new infographic rows), so without this the 4k checkpoints would have seen the
held-out images, and the split-by-image removal would take rows out of the base prefix. With it,
the run-3 training rows contain all 4,000 base rows (asserted), in their order.

Selection: per source, eligible rows in manifest order, random.Random(seed).sample(eligible, quota);
quota = round(n_val * share). Training rows keep the manifest order and the manifest's exact bytes.

Writes OUT/train.jsonl, OUT/val.jsonl (lines byte-identical to the manifest's), OUT/split_report.json
(seed, quotas, per-source counts, held-out idx list, removed idx list and count, sha256 of both files
and of the source manifest).

Usage: python scripts/88_refiner3_split.py --mix /workspace/data/mix_32k --out /workspace/data/r3_split \
           [--expect_sha 6fcbeda2...] [--n_val 1000] [--seed 0]
"""
import argparse, hashlib, json, os, random

SHARE = {"infographic_vqa": 0.35, "docvqa": 0.35, "chartqa": 0.15, "textvqa": 0.15}
RUN_B_SHA = "6fcbeda25418c17fb8221bb325c79ff067e838d88eaf707f1b34c64be4eed4bf"

ap = argparse.ArgumentParser()
ap.add_argument("--mix", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--expect_sha", default=RUN_B_SHA, help="sha256 of manifest.jsonl ('' = do not check; tests only)")
ap.add_argument("--n_base", type=int, default=4000)
ap.add_argument("--n_val", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

raw = open(os.path.join(args.mix, "manifest.jsonl"), "rb").read()
sha = hashlib.sha256(raw).hexdigest()
if args.expect_sha:
    assert sha == args.expect_sha, f"manifest sha256 {sha} != expected {args.expect_sha}"
lines = raw.split(b"\n")
assert lines[-1] == b"", "manifest must end with a newline"
lines = lines[:-1]
rows = [json.loads(l) for l in lines]
assert [r["idx"] for r in rows] == list(range(len(rows))), "idx must equal the line number"
assert len(rows) > args.n_base

base_hash = {r["dhash"] for r in rows[:args.n_base]}
rng = random.Random(args.seed)
held, per_source = set(), {}
for src, share in SHARE.items():
    elig = [r["idx"] for r in rows[args.n_base:] if r["source"] == src and r["dhash"] not in base_hash]
    quota = round(args.n_val * share)
    assert len(elig) >= quota, f"{src}: only {len(elig)} eligible rows for a quota of {quota}"
    pick = rng.sample(elig, quota)
    held |= set(pick)
    per_source[src] = {"rows_total": sum(r["source"] == src for r in rows), "rows_after_base": sum(r["source"] == src for r in rows[args.n_base:]),
                       "eligible": len(elig), "held_out": quota}

held_hash = {rows[i]["dhash"] for i in held}
removed = [r["idx"] for r in rows if r["idx"] not in held and r["dhash"] in held_hash]
train = [r["idx"] for r in rows if r["idx"] not in held and r["dhash"] not in held_hash]
val = sorted(held)
assert not set(train) & set(val) and len(train) + len(val) + len(removed) == len(rows)
assert {rows[i]["dhash"] for i in train}.isdisjoint(held_hash), "a training image is in the held-out set"
assert train[:args.n_base] == list(range(args.n_base)), "the base prefix must stay complete and first"
for src in SHARE:
    per_source[src]["removed_from_train"] = sum(rows[i]["source"] == src for i in removed)
    per_source[src]["train"] = sum(rows[i]["source"] == src for i in train)
    per_source[src]["held_out_images"] = len({rows[i]["dhash"] for i in val if rows[i]["source"] == src})

os.makedirs(args.out, exist_ok=True)
out = {}
for name, ids in (("train", train), ("val", val)):
    blob = b"".join(lines[i] + b"\n" for i in ids)
    open(os.path.join(args.out, f"{name}.jsonl"), "wb").write(blob)
    out[name] = {"rows": len(ids), "sha256": hashlib.sha256(blob).hexdigest()}
report = {"mix": args.mix, "manifest_sha256": sha, "manifest_rows": len(rows), "n_base": args.n_base, "n_val_asked": args.n_val,
          "seed": args.seed, "shares": SHARE,
          "eligibility": "idx >= n_base and image hash not among the first n_base rows' hashes",
          "selection": "per source in SHARE order: random.Random(seed).sample(eligible rows in manifest order, round(n_val * share))",
          "train_rows": len(train), "val_rows": len(val), "removed_rows": len(removed), "per_source": per_source,
          "train_sha256": out["train"]["sha256"], "val_sha256": out["val"]["sha256"],
          "base_prefix_in_train": True, "val_idx": val, "removed_idx": removed}
json.dump(report, open(os.path.join(args.out, "split_report.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in report.items() if k not in ("val_idx", "removed_idx")}, indent=1))
print("DONE")
