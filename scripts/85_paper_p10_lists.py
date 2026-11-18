"""Paper P10 phase 1: the evaluation question lists, fixed and committed before any row (rule: notes/decisions.md, entry
"2026-11-18: P10 'think longer or look closer'"; implementation details in the 2026-11-18 P10 implementation entry).
CPU only, no image decoding: reads stored keys (P1 image_keys.json for InfographicVQA / DocVQA validation, P3 preds for
ChartQA test image md5s).

  InfographicVQA validation: all 2,801 questions (stream index j).
  DocVQA validation / ChartQA test: seeded image-cluster samples: the distinct image keys in a seeded random order, whole
      images added until the sample holds >= 1,500 questions (the last image is kept whole, so n may exceed 1,500 by a few).
  pool6 (`t1120pool6` rows) and the thinking-skip control (InfographicVQA): a seeded random 700 questions of each set's list.
  timing: a seeded random 100 of each set's pool6 list (so every timed question also has a pool6 row).
One generator, np.random.default_rng(SEED), used in the fixed order below.
Usage: python scripts/85_paper_p10_lists.py outputs/results/paper_p10/samples.json
"""
import hashlib, json, sys

import numpy as np

SEED = 20261118
OUT = sys.argv[1]
K = json.load(open("outputs/results/paper_p1/image_keys.json"))["sets"]
P3 = [json.loads(l) for l in open("outputs/results/paper_p3/eval/preds.jsonl")]
C = sorted((r for r in P3 if r.get("ds") == "ChartQA" and "j" in r), key=lambda r: r["j"])
assert [r["j"] for r in C] == list(range(2500))
keys = {"InfographicVQA": [(r["j"], r["key"]) for r in sorted(K["InfographicVQA"]["rows"], key=lambda r: r["j"])],
        "DocVQA": [(r["j"], r["key"]) for r in sorted(K["DocVQA"]["rows"], key=lambda r: r["j"])],
        "ChartQA": [(r["j"], r["image_key"]) for r in C]}
assert len(keys["InfographicVQA"]) == 2801 and len(keys["DocVQA"]) == 5349
g = np.random.default_rng(SEED)
res = {"procedure": __doc__, "seed": SEED, "sets": {}}


def cluster_sample(pairs, n_min):
    by = {}
    for j, k in pairs:
        by.setdefault(k, []).append(j)
    order = sorted(by)
    perm = g.permutation(len(order))
    js, imgs = [], 0
    for i in perm:
        if len(js) >= n_min: break
        js += by[order[i]]; imgs += 1
    return sorted(js), imgs


for s in ("InfographicVQA", "DocVQA", "ChartQA"):
    if s == "InfographicVQA":
        js, imgs = [j for j, _ in keys[s]], len({k for _, k in keys[s]})
    else:
        js, imgs = cluster_sample(keys[s], 1500)
    res["sets"][s] = {"j": js, "n": len(js), "images": imgs, "key_of_j": {str(j): k for j, k in keys[s] if j in set(js)}}
for s in ("InfographicVQA", "DocVQA", "ChartQA"):
    js = res["sets"][s]["j"]
    res["sets"][s]["pool6"] = sorted(int(x) for x in g.choice(js, 700, replace=False))
for s in ("InfographicVQA", "DocVQA", "ChartQA"):
    p6 = res["sets"][s]["pool6"]
    res["sets"][s]["timing"] = [int(x) for x in g.permutation(p6)[:100]]      # timing order = this order (first 5 = warm-up)
res["sets"]["InfographicVQA"]["control"] = res["sets"]["InfographicVQA"]["pool6"]
json.dump(res, open(OUT, "w"), indent=0)
print({s: {k: (v if isinstance(v, int) else len(v)) for k, v in d.items() if k != "key_of_j"} for s, d in res["sets"].items()})
print("sha256", hashlib.sha256(open(OUT, "rb").read()).hexdigest())
