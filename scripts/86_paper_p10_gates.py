"""Paper P10: thresholds and trained gates from the gate-fitting set ONLY (train splits; scripts/84 --mode fit rows). Runs on the
pod after the fitting rows (CPU is enough; about 0.2M-parameter nets on ~2,400 examples). No evaluation row is read.

  split    80 / 20 by image (each fitting question has its own image), per source, seeded (SPLIT_SEED); fit/split.json.
  T1       P1's B = 560 g75 threshold (0.0047; thresholds.json, sha256 asserted), for every dataset.
  rates    target overall thinking rates r = 25 / 50 / 75% of ALL fitting questions. p2 = share with e1 > T1 (reach stage 2).
           If r >= p2 the threshold is -inf (think whenever stage 2 ran; realised rate p2, reported). Otherwise, among the
           stage-2 questions, think iff score > quantile(score, 1 - r / p2) (np.quantile, linear).
  G-ent    score = e2; quantiles on the whole fitting set (3,000).
  B2       think iff the stock-1120 non-thinking first-token entropy > quantile(e1120, 1 - r) on the whole fitting set.
  G-trn    y = 1 iff score(a3 = zt_p1120 answer) > score(a2); arms lr / mlp / cnn / tf (src/merger/p10gate.py), seeds 0 / 1 / 2,
           trained on the 80% split (all its questions), BCE-with-logits, AdamW, batch 64, settings in p10gate.TRAIN; the
           epoch with the lowest loss on the 20% split is kept; per-epoch train and validation loss logged (gate/train_log.jsonl).
           Thresholds per arm and seed: the rate rule above on the 20% split's scores. Selected arm (headline G-trn row): the
           trained arm (mlp / cnn / tf) with the highest seed-mean AUROC of "thinking beats a2" on the stage-2 questions of the
           20% split; ties -> fewer parameters.
Writes DIR/gate/gate.json, DIR/gate/weights/<arm>_s<seed>.safetensors, DIR/gate/train_log.jsonl, DIR/fit/split.json.
Usage: python scripts/86_paper_p10_gates.py --dir RES
"""
import argparse, copy, hashlib, json, os, sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger import p10gate as G10  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--thresholds", default=os.path.join(ROOT, "outputs/results/paper_p1/thresholds.json"))
ap.add_argument("--thresholds-sha", default="90b2d899")
args = ap.parse_args()
SPLIT_SEED = 20261119
RATES = {"lbt25": 0.25, "lbt50": 0.50, "lbt75": 0.75}
NEG_INF = -1e30
torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))


def jl(p):
    return [json.loads(l) for l in open(p)]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


fd, gd = os.path.join(args.dir, "fit"), os.path.join(args.dir, "gate")
os.makedirs(os.path.join(gd, "weights"), exist_ok=True)
items = jl(os.path.join(fd, "items.jsonl"))
A = {(r["src"], r["k"]): r for r in jl(os.path.join(fd, "rows.jsonl")) if "src" in r}
Bt = {(r["src"], r["k"]): r for r in jl(os.path.join(fd, "think.jsonl")) if "src" in r}
keys = [(i["src"], i["k"]) for i in items]
assert len(keys) == 3000 and all(k in A and k in Bt for k in keys), "fitting rows incomplete"
dd = json.load(open(os.path.join(fd, "dedup_report.json")))
assert dd["final_overlap_with_evaluation_images"] == {"dhash_in_eval": 0, "md5_in_eval": 0}
th_raw = open(args.thresholds, "rb").read()
assert hashlib.sha256(th_raw).hexdigest().startswith(args.thresholds_sha)
T1 = json.loads(th_raw)["T"]["560"]["g75"]
assert abs(T1 - 0.0047) < 1e-4

# ---- split (per source, seeded)
g = np.random.default_rng(SPLIT_SEED)
sel = set()
for src in ("infographic_vqa", "docvqa", "chartqa"):
    ks = sorted(k for k in keys if k[0] == src)
    perm = g.permutation(len(ks))
    sel |= {ks[i] for i in perm[:len(ks) // 5]}
split = {"seed": SPLIT_SEED, "selection": sorted([list(k) for k in sel]), "n_fit": len(keys) - len(sel), "n_selection": len(sel),
         "procedure": "per source: np.random.default_rng(SPLIT_SEED).permutation over the sorted (src, k); the first 20% = model selection"}
json.dump(split, open(os.path.join(fd, "split.json"), "w"), indent=0)
is_sel = np.array([k in sel for k in keys])
e1 = np.array([A[k]["e1"] for k in keys]); e2 = np.array([A[k]["e2"] for k in keys]); e1120 = np.array([A[k]["e1120"] for k in keys])
s2 = np.array([A[k]["s2"] for k in keys]); s3 = np.array([Bt[k]["score"] for k in keys])
y = (s3 > s2).astype(np.float32)
stage2 = e1 > T1
S_raw = np.array([G10.scalar_vec(A[k]) for k in keys], np.float32)
MAPS = np.stack([np.stack([G10.dec16(A[k]["map1"]), G10.dec16(A[k]["map2"])]) for k in keys]).astype(np.float32)
mean, std = S_raw[~is_sel].mean(0), S_raw[~is_sel].std(0) + 1e-6
S = (S_raw - mean) / std
MI = G10.map_input(MAPS)


def rate_thresholds(score, st2, n_all):
    """score over all questions; think iff st2 and score > tau. -> {point: tau}, realised rates."""
    p2 = st2.sum() / n_all
    out, real = {}, {}
    for nm, r in RATES.items():
        if r >= p2:
            out[nm] = NEG_INF
        else:
            out[nm] = float(np.quantile(score[st2], 1 - r / p2))
        real[nm] = float((st2 & (score > out[nm])).sum() / n_all)
    return out, real, float(p2)


gent, gent_real, p2_all = rate_thresholds(e2, stage2, len(keys))
b2 = {nm: float(np.quantile(e1120, 1 - r)) for nm, r in RATES.items()}
b2_real = {nm: float((e1120 > b2[nm]).mean()) for nm in RATES}
res = {"T1": T1, "T1_source": "outputs/results/paper_p1/thresholds.json T['560']['g75']", "thresholds_sha256": hashlib.sha256(th_raw).hexdigest(),
       "rates": RATES, "neg_inf": NEG_INF, "stage2_share_fit": p2_all,
       "stage2_share_by_source": {s: float(stage2[[k[0] == s for k in keys]].mean()) for s in ("infographic_vqa", "docvqa", "chartqa")},
       "gent": gent, "gent_realised_fit": gent_real, "b2": b2, "b2_realised_fit": b2_real,
       "label": "y = 1 iff score(zt_p1120 answer) > score(a2)", "label_rate_fit": float(y.mean()), "label_rate_stage2": float(y[stage2].mean()),
       "scaler": {"features": G10.SCALARS, "mean": mean.tolist(), "std": std.tolist()}, "map": "16x16 adaptive avg pool, sum 1, log1p(256 m)",
       "train": G10.TRAIN, "batch": G10.BATCH, "seeds": G10.SEEDS, "split_seed": SPLIT_SEED, "n_train": int((~is_sel).sum()), "n_selection": int(is_sel.sum()),
       "inputs_sha256": {f: sha(os.path.join(fd, f)) for f in ("items.jsonl", "rows.jsonl", "think.jsonl", "dedup_report.json", "split.json")},
       "auroc_fit_selection_stage2": {"gent_e2": G10.auroc(e2[is_sel & stage2], y[is_sel & stage2])}, "arms": {}}

tS, tM, tY = torch.tensor(S), torch.tensor(MI), torch.tensor(y)
tr_idx, va_idx = np.where(~is_sel)[0], np.where(is_sel)[0]
logf = open(os.path.join(gd, "train_log.jsonl"), "w")


def eval_loss(m, idx):
    with torch.no_grad():
        return float(F.binary_cross_entropy_with_logits(m(tS[idx], tM[idx]), tY[idx]))


from safetensors.torch import save_file  # noqa: E402

for arm in ("lr", "mlp", "cnn", "tf"):
    cfg = G10.TRAIN[arm]
    a = {"params": None, "seeds": {}}
    for seed in G10.SEEDS:
        torch.manual_seed(seed)
        m = G10.ARMS[arm]()
        a["params"] = G10.n_params(m)
        opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        gen = torch.Generator().manual_seed(seed)
        best = (float("inf"), None, -1)
        for ep in range(cfg["epochs"]):
            m.train()
            perm = tr_idx[torch.randperm(len(tr_idx), generator=gen).numpy()]
            for i in range(0, len(perm), G10.BATCH):
                b = perm[i:i + G10.BATCH]
                loss = F.binary_cross_entropy_with_logits(m(tS[b], tM[b]), tY[b])
                opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            tl, vl = eval_loss(m, tr_idx), eval_loss(m, va_idx)
            logf.write(json.dumps({"arm": arm, "seed": seed, "epoch": ep, "train_loss": tl, "val_loss": vl}) + "\n")
            if vl < best[0]:
                best = (vl, copy.deepcopy(m.state_dict()), ep)
        m.load_state_dict(best[1]); m.eval()
        with torch.no_grad():
            sc = torch.sigmoid(m(tS, tM)).numpy().astype(np.float64)
        thr, real, p2s = rate_thresholds(sc[is_sel], stage2[is_sel], int(is_sel.sum()))
        fn = f"{arm}_s{seed}.safetensors"
        save_file({k: v.contiguous() for k, v in m.state_dict().items()}, os.path.join(gd, "weights", fn))
        a["seeds"][str(seed)] = {"file": "weights/" + fn, "best_epoch": best[2], "val_loss": best[0], "train_loss_at_best": eval_loss(m, tr_idx),
                                 "thr": thr, "realised_rate_selection": real, "stage2_share_selection": p2s,
                                 "auroc_selection_stage2": G10.auroc(sc[is_sel & stage2], y[is_sel & stage2]),
                                 "auroc_selection_all": G10.auroc(sc[is_sel], y[is_sel]), "auroc_train_stage2": G10.auroc(sc[~is_sel & stage2], y[~is_sel & stage2])}
        print(f"{arm} seed {seed}: params {a['params']}, best epoch {best[2]}, val loss {best[0]:.4f}, "
              f"AUROC sel/stage2 {a['seeds'][str(seed)]['auroc_selection_stage2']:.3f}", flush=True)
    a["auroc_selection_stage2_mean"] = float(np.mean([s["auroc_selection_stage2"] for s in a["seeds"].values()]))
    a["auroc_selection_stage2_sd"] = float(np.std([s["auroc_selection_stage2"] for s in a["seeds"].values()]))
    res["arms"][arm] = a
logf.close()
cand = sorted(("mlp", "cnn", "tf"), key=lambda w: (-res["arms"][w]["auroc_selection_stage2_mean"], res["arms"][w]["params"]))
res["selected"] = cand[0]
res["selection_rule"] = "highest seed-mean AUROC (thinking beats a2) on the stage-2 questions of the 20% split among mlp / cnn / tf; ties -> fewer parameters"
res["param_counts"] = {w: res["arms"][w]["params"] for w in res["arms"]}
json.dump(res, open(os.path.join(gd, "gate.json"), "w"), indent=1)
print("PARAMS " + json.dumps(res["param_counts"]), flush=True)
print(f"T1 {T1:.6f} | G-ent T2 {gent} realised {gent_real} | B2 {b2} | stage-2 share {p2_all:.3f} | label rate {y.mean():.3f}", flush=True)
print("SELECTED " + res["selected"] + " " + json.dumps({w: res["arms"][w]["auroc_selection_stage2_mean"] for w in res["arms"]}), flush=True)
print("DONE", flush=True)
