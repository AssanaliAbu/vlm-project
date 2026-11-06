"""Image hashes of eval sets, for deduplicating training data (hard rule 4).

Hash = 256-bit difference hash (dHash) on a 17x16 grayscale thumbnail. Re-encoded or resized
copies of the same image still match; an exact match counts as a duplicate.
Usage: python scripts/06_eval_hashes.py OUT.json [dataset:config:split ...]
Default sets: InfographicVQA val, DocVQA val (the sets the quick Arm A/B runs evaluate on).
Full dedup against every rule-4 eval set comes with the milestone-2 training mix.
"""
import json, os, sys
from datasets import load_dataset
from PIL import Image


def dhash(img: Image.Image) -> str:
    g = img.convert("L").resize((17, 16), Image.BILINEAR)
    px = list(g.getdata())
    bits = [px[r * 17 + c] > px[r * 17 + c + 1] for r in range(16) for c in range(16)]
    return f"{int(''.join('1' if b else '0' for b in bits), 2):064x}"


if __name__ == "__main__":
    out = sys.argv[1]
    specs = sys.argv[2:] or ["lmms-lab/DocVQA:InfographicVQA:validation", "lmms-lab/DocVQA:DocVQA:validation"]
    report = {}
    hashes = set()
    for spec in specs:
        name, cfg, split = spec.split(":")
        ds = load_dataset(name, cfg, split=split, streaming=True)
        n_q, hs = 0, set()
        for ex in ds:
            n_q += 1
            hs.add(dhash(ex["image"]))
        report[spec] = {"questions": n_q, "unique_image_hashes": len(hs)}
        hashes |= hs
        print(spec, report[spec], flush=True)
    json.dump({"report": report, "hashes": sorted(hashes)}, open(out, "w"))
    print("total unique hashes:", len(hashes), flush=True)
    os._exit(0)
