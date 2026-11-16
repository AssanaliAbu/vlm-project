"""Pick the 5M arm for refiner run 2's Run B from Run A's results (rule fixed in notes/decisions.md,
2026-11-16, before any result): the better of pconvL / convL = the higher mean, over the four cells
(rungs 140 and 280 x InfographicVQA and DocVQA val), of the seed-averaged ANLS gain over the stock
row of the same batch. Ties go to convL (fewer moving parts). CPU only.

Usage: python scripts/44_choose_runB_arm.py --runA /workspace/results_run2/runA --out /workspace/results_run2/runB_choice.json
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--runA", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
cells, res = {}, {}
for arch in ("pconvL", "convL"):
    gains = []
    for R in (140, 280):
        for ds in ("InfographicVQA", "DocVQA"):
            recs = [json.loads(l) for l in open(os.path.join(args.runA, f"rung{R}", f"preds_{ds}.jsonl"))]
            seeds = [n for n in recs[0]["rows"] if n.split(":")[0] == arch and len(n.split(":")) == 2]
            assert len(seeds) == 3, (arch, seeds)
            g = sum(sum(r["rows"][n]["score"] for n in seeds) / len(seeds) - r["rows"]["stock"]["score"] for r in recs) / len(recs)
            cells[f"{arch}/{R}/{ds}"] = g; gains.append(g)
    res[arch] = sum(gains) / len(gains)
choice = "pconvL" if res["pconvL"] > res["convL"] else "convL"
json.dump({"choice": choice, "mean_gain": res, "cells": cells}, open(args.out, "w"), indent=1)
print(choice)
