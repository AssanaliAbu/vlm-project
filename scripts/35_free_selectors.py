"""Training-free row selectors read off the STORED first-look features, scored by lookup in the
validation action tables (scripts/30). CPU only; run on the pod. Nothing is trained, except that
"top-k heads" ranks the 32 stored heads on the TRAINING table (a supervised choice of heads).

Selectors (each gives a score per page row; the chosen band is the candidate band with the
highest summed score):
  last29        last-prompt-token attention, layer 29, mean over heads (F10's selector)
  last-upper    the same, averaged over layers 23/29/35/41 (late-layer pooling, as AGAR)
  qtok-mean     attention of the question's tokens at layers 17 and 23, mean over tokens and heads
                (the read-out published for Gemma 4 E4B in arXiv 2610.15855, and HiDe's signal)
  qtok-max      the same with the maximum over question tokens
  last29+qtok   product of the two normalised row profiles
  topK-heads    sum of the K heads (of 4 layers x 8) whose own band scores best on the training table
  last29/prior  last29 divided by the mean row profile at that relative page position (training
                table), to remove a position bias
  last29-smooth last29 with a [1, 2, 1] smoothing over rows

Usage: python scripts/35_free_selectors.py --tables DIR --out DIR
"""
import argparse, json, os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--tables", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
ROWS, LAYERS = 3, (23, 29, 35, 41)


def load(name):
    d = os.path.join(args.tables, name)
    out, shards = [], {}
    for r in map(json.loads, open(os.path.join(d, "table.jsonl"))):
        if not r["bands"]: continue
        if r["shard"] not in shards: shards[r["shard"]] = np.load(os.path.join(d, f"feat_{r['shard']:04d}.npz"))
        z, key = shards[r["shard"]], f"{r['src']}__{r['qid']}__"
        att = z[key + "att"].astype(np.float32).sum(-1)            # [4 layers, 8 heads, h]: row mass per head
        qa = z[key + "qatt"].astype(np.float32).sum(-1)            # [2 layers, question tokens, h]
        b = sorted(r["bands"], key=lambda x: x["start"])
        out.append({"att": att, "qatt": qa, "h": r["grid"][1], "starts": [x["start"] for x in b],
                    "anls": np.array([x["anls"] for x in b], np.float32), "coarse": r["coarse"]["anls"], "attn_start": r["attn_start"]})
    return out


def norm(v):
    return v / max(float(v.sum()), 1e-9)


def pick(q, rows):
    return float(q["anls"][int(np.argmax([rows[s:s + ROWS].sum() for s in q["starts"]]))])


TRAIN, VAL = load("train_mix"), {"DocVQA": load("val_docvqa"), "InfographicVQA": load("val_infovqa")}
# position prior of the layer-29 profile: mean mass by relative row position (10 bins), from the training table
bins = np.zeros(10); cnt = np.zeros(10)
for q in TRAIN:
    p = norm(q["att"][1].mean(0)) * q["h"]
    for i, v in enumerate(p):
        b = min(9, int(10 * i / q["h"])); bins[b] += v; cnt[b] += 1
prior = bins / np.maximum(cnt, 1)
# rank the 32 stored heads by how well their own band does on the training table
head_score = np.array([[np.mean([pick(q, q["att"][l, hd]) for q in TRAIN]) for hd in range(8)] for l in range(4)])
order = np.dstack(np.unravel_index(np.argsort(-head_score.ravel()), head_score.shape))[0]


def selectors(q):
    last29 = norm(q["att"][1].mean(0))
    upper = np.mean([norm(q["att"][l].mean(0)) for l in range(4)], 0)
    S = {"last29": last29, "last-upper": upper, "last29-smooth": np.convolve(last29, [0.25, 0.5, 0.25], "same"),
         "last29/prior": last29 / np.array([prior[min(9, int(10 * i / q["h"]))] for i in range(q["h"])])}
    if q["qatt"].shape[1]:
        qm = np.mean([norm(q["qatt"][l].mean(0)) for l in range(2)], 0)
        S.update({"qtok-mean": qm, "qtok-max": np.mean([norm(q["qatt"][l].max(0)) for l in range(2)], 0),
                  "qtok-mean-L23": norm(q["qatt"][1].mean(0)), "last29+qtok": last29 * qm})
    else:
        S.update({k: last29 for k in ("qtok-mean", "qtok-max", "qtok-mean-L23", "last29+qtok")})
    for k in (1, 3, 5, 10):
        S[f"top{k}-heads"] = np.sum([norm(q["att"][l, hd]) for l, hd in order[:k]], 0)
    for l, name in enumerate(LAYERS):
        S[f"last{name}"] = norm(q["att"][l].mean(0))
    return S


res = {}
for ds, V in VAL.items():
    acc = {}
    for q in V:
        for k, rows in selectors(q).items(): acc.setdefault(k, []).append(pick(q, rows))
    base = [float(q["anls"][q["starts"].index(q["attn_start"])]) for q in V]
    res[ds] = {"n": len(V), "table attention band": float(np.mean(base)), "page": float(np.mean([q["coarse"] for q in V])),
               "best band": float(np.mean([q["anls"].max() for q in V])), **{k: float(np.mean(v)) for k, v in acc.items()}}
res["heads"] = {"train_score_by_layer_head": head_score.round(4).tolist(), "best_heads": [[int(LAYERS[l]), int(h)] for l, h in order[:10]],
                "position_prior": prior.round(3).tolist()}
json.dump(res, open(os.path.join(args.out, "free_selectors.json"), "w"), indent=1)
keys = [k for k in res["DocVQA"] if k != "n"]
lines = ["Training-free selectors from stored first-look features, scored by lookup (ANLS).", "",
         "| Selector | DocVQA | InfographicVQA |", "|---|---|---|"] + [f"| {k} | {res['DocVQA'][k]:.3f} | {res['InfographicVQA'][k]:.3f} |" for k in keys]
lines += ["", "Best heads on the training table (layer, head): " + ", ".join(f"L{l}H{h}" for l, h in res["heads"]["best_heads"]),
          "Head scores on the training table by layer (rows: layers 23/29/35/41; columns: heads 0-7): " + json.dumps(res["heads"]["train_score_by_layer_head"]),
          "Mean layer-29 row profile by relative page position (10 bins, 1.0 = uniform): " + json.dumps(res["heads"]["position_prior"])]
open(os.path.join(args.out, "free_selectors.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
