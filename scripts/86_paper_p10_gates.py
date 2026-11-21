"""Paper P10: thresholds and trained gates from the gate-fitting set ONLY (train splits; scripts/84 --mode fit rows). Runs on the
pod after the fitting rows (GPU if present, else CPU). No evaluation row is read. 2026-11-20 amendment: 3,000 questions per
source, feature group H, ~1.0M-parameter arms, learning curve.

  split    80 / 20 by image (img_id = dHash; all questions of an image on one side), per source, seeded (SPLIT_SEED); fit/split.json.
  T1       P1's B = 560 g75 threshold (0.0047; thresholds.json, sha256 asserted), for every dataset.
  rates    target overall thinking rates r = 25 / 50 / 75% of ALL fitting questions. p2 = share with e1 > T1 (reach stage 2).
           If r >= p2 the threshold is -inf (think whenever stage 2 ran; realised rate p2, reported). Otherwise, among the
           stage-2 questions, think iff score > quantile(score, 1 - r / p2) (np.quantile, linear).
  G-ent    score = e2; quantiles on the whole fitting set.
  B2       think iff the stock-1120 non-thinking first-token entropy > quantile(e1120, 1 - r) on the whole fitting set.
  G-trn    y = 1 iff score(a3 = zt_p1120 answer) > score(a2). Arms (src/merger/p10gate.py): references lr (S), probe (H);
           mlp (S), cnn / tf (S + A) at ~0.2M; mlp_h / cnn_h / tf_h (S + A + H) at ~1.0M. Seeds 0 / 1 / 2. Data fractions 25 / 50
           / 100% of the 80% split (nested, by image, seeded): the learning curve. BCE with logits, AdamW, batch 64, settings in
           p10gate.TRAIN; the scalers of S and H are fitted on each fraction's own subset (ruling of 2026-11-20); the epoch with the lowest loss on the 20% split is kept; per-epoch train and validation loss logged for
           every arm, seed and fraction (gate/train_log.jsonl). Thresholds per arm and seed (100% models): the rate rule on the
           20% split's scores. Selected arm (headline G-trn row): the trained arm (mlp / cnn / tf / mlp_h / cnn_h / tf_h) with the
           highest seed-mean AUROC of "thinking beats a2" on the stage-2 questions of the 20% split (100% models); ties -> fewer
           parameters.
Writes DIR/gate/gate.json, DIR/gate/scaler_h.safetensors, DIR/gate/weights/<arm>_s<seed>.safetensors (100% models; the 25% / 50%
models are logged, not saved), DIR/gate/train_log.jsonl, DIR/fit/split.json.
Usage: python scripts/86_paper_p10_gates.py --dir RES [--quick: 2 epochs per arm, synthetic tests only, never on the pod]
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
ap.add_argument("--quick", action="store_true", help="synthetic test only: 2 epochs per arm")
ap.add_argument("--thresholds-only", action="store_true", help="fallback (2026-11-21 order change): T1, G-ent and B2 from pass A only; no trained arm "
                "(used only if the fitting pass B cannot finish; G-trn and TRAINED GATE HELPS are then 'not run')")
args = ap.parse_args()
SPLIT_SEED, FRAC_SEED = 20261119, 20261120
RATES = {"lbt25": 0.25, "lbt50": 0.50, "lbt75": 0.75}
NEG_INF = -1e30
DEV = "cuda" if torch.cuda.is_available() else "cpu"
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
IMGID = {(i["src"], i["k"]): i["img_id"] for i in items}
assert all(k in A for k in keys), "fitting pass A incomplete"
if args.thresholds_only:
    th_raw = open(args.thresholds, "rb").read()
    assert hashlib.sha256(th_raw).hexdigest().startswith(args.thresholds_sha)
    T1 = json.loads(th_raw)["T"]["560"]["g75"]
    e1 = np.array([A[k]["e1"] for k in keys]); e2 = np.array([A[k]["e2"] for k in keys]); e1120 = np.array([A[k]["e1120"] for k in keys])
    st2 = e1 > T1; p2 = st2.mean()
    gent = {nm: (NEG_INF if r >= p2 else float(np.quantile(e2[st2], 1 - r / p2))) for nm, r in RATES.items()}
    b2 = {nm: float(np.quantile(e1120, 1 - r)) for nm, r in RATES.items()}
    res = {"thresholds_only": True, "note": "fitting pass B incomplete (%d of %d): no trained arm" % (sum(k in Bt for k in keys), len(keys)),
           "T1": T1, "thresholds_sha256": hashlib.sha256(th_raw).hexdigest(), "rates": RATES, "neg_inf": NEG_INF, "n_fitting_questions": len(keys),
           "stage2_share_fit": float(p2), "gent": gent, "gent_realised_fit": {nm: float((st2 & (e2 > gent[nm])).mean()) for nm in RATES},
           "b2": b2, "b2_realised_fit": {nm: float((e1120 > b2[nm]).mean()) for nm in RATES}, "arms": {}, "selected": None,
           "inputs_sha256": {f: sha(os.path.join(fd, f)) for f in ("items.jsonl", "rows.jsonl", "dedup_report.json")}}
    json.dump(res, open(os.path.join(gd, "gate.json"), "w"), indent=1)
    print(f"THRESHOLDS ONLY: T1 {T1:.6f} | G-ent {gent} | B2 {b2} | stage-2 share {p2:.3f}", flush=True)
    print("DONE", flush=True)
    sys.exit(0)
assert all(k in Bt for k in keys), "fitting rows incomplete"
dd = json.load(open(os.path.join(fd, "dedup_report.json")))
assert dd["final_overlap_with_evaluation_images"] == {"dhash_in_eval": 0, "md5_in_eval": 0}
th_raw = open(args.thresholds, "rb").read()
assert hashlib.sha256(th_raw).hexdigest().startswith(args.thresholds_sha)
T1 = json.loads(th_raw)["T"]["560"]["g75"]
assert abs(T1 - 0.0047) < 1e-4

# ---- split by image, per source (seeded); nested learning-curve fractions of the fitting split, by image
g = np.random.default_rng(SPLIT_SEED)
gf = np.random.default_rng(FRAC_SEED)
sel_imgs, frac_imgs = set(), {f: set() for f in G10.FRACS}
for src in ("infographic_vqa", "docvqa", "chartqa"):
    ims = sorted({IMGID[k] for k in keys if k[0] == src})
    perm = g.permutation(len(ims))
    n_sel = round(0.2 * len(ims))
    sel_imgs |= {(src, ims[i]) for i in perm[:n_sel]}
    rest = [ims[i] for i in perm[n_sel:]]
    p2_ = gf.permutation(len(rest))
    for f in G10.FRACS:
        frac_imgs[f] |= {(src, rest[i]) for i in p2_[:round(f * len(rest))]}
is_sel = np.array([(k[0], IMGID[k]) in sel_imgs for k in keys])
in_frac = {f: np.array([(k[0], IMGID[k]) in frac_imgs[f] for k in keys]) for f in G10.FRACS}
assert not (in_frac[1.0] & is_sel).any() and (in_frac[1.0] | is_sel).all()
split = {"seed": SPLIT_SEED, "frac_seed": FRAC_SEED, "by": "image (img_id = dHash), per source",
         "selection_images": sorted([list(x) for x in sel_imgs]), "n_fit": int((~is_sel).sum()), "n_selection": int(is_sel.sum()),
         "n_frac": {str(f): int(in_frac[f].sum()) for f in G10.FRACS},
         "procedure": "per source: default_rng(SPLIT_SEED).permutation over the sorted image ids, first 20% = model selection; the rest "
                      "permuted by default_rng(FRAC_SEED), the first 25% / 50% / 100% of its images = the learning-curve fractions (nested)"}
json.dump(split, open(os.path.join(fd, "split.json"), "w"), indent=0)
e1 = np.array([A[k]["e1"] for k in keys]); e2 = np.array([A[k]["e2"] for k in keys]); e1120 = np.array([A[k]["e1120"] for k in keys])
s2 = np.array([A[k]["s2"] for k in keys]); s3 = np.array([Bt[k]["score"] for k in keys])
y = (s3 > s2).astype(np.float32)
stage2 = e1 > T1
S_raw = np.array([G10.scalar_vec(A[k]) for k in keys], np.float32)
MAPS = np.stack([np.stack([G10.dec16(A[k]["map1"]), G10.dec16(A[k]["map2"])]) for k in keys]).astype(np.float32)
hfiles = sorted({A[k]["h_file"] for k in keys})
H = np.zeros((len(keys), 2, G10.HDIM), np.float32)
for hf in hfiles:
    ix = [i for i, k in enumerate(keys) if A[k]["h_file"] == hf]
    H[ix] = G10.read_h(os.path.join(fd, hf), [A[keys[i]]["h_off"] for i in ix])
tr_all = in_frac[1.0]
mean, std = S_raw[tr_all].mean(0), S_raw[tr_all].std(0) + 1e-6
hmean, hstd = H[tr_all].mean(0), H[tr_all].std(0) + 1e-3
S = (S_raw - mean) / std
Hs = (H - hmean) / hstd
MI = G10.map_input(MAPS)


def rate_thresholds(score, st2, n_all):
    """score over all questions; think iff st2 and score > tau. -> {point: tau}, realised rates."""
    p2 = st2.sum() / n_all
    out, real = {}, {}
    for nm, r in RATES.items():
        out[nm] = NEG_INF if r >= p2 else float(np.quantile(score[st2], 1 - r / p2))
        real[nm] = float((st2 & (score > out[nm])).sum() / n_all)
    return out, real, float(p2)


gent, gent_real, p2_all = rate_thresholds(e2, stage2, len(keys))
b2 = {nm: float(np.quantile(e1120, 1 - r)) for nm, r in RATES.items()}
b2_real = {nm: float((e1120 > b2[nm]).mean()) for nm in RATES}
from safetensors.torch import save_file  # noqa: E402

save_file({"mean": torch.tensor(hmean), "std": torch.tensor(hstd)}, os.path.join(gd, "scaler_h.safetensors"))
res = {"T1": T1, "T1_source": "outputs/results/paper_p1/thresholds.json T['560']['g75']", "thresholds_sha256": hashlib.sha256(th_raw).hexdigest(),
       "rates": RATES, "neg_inf": NEG_INF, "n_fitting_questions": len(keys), "n_by_source": {s: sum(k[0] == s for k in keys) for s in ("infographic_vqa", "docvqa", "chartqa")},
       "stage2_share_fit": p2_all, "stage2_share_by_source": {s: float(stage2[[k[0] == s for k in keys]].mean()) for s in ("infographic_vqa", "docvqa", "chartqa")},
       "gent": gent, "gent_realised_fit": gent_real, "b2": b2, "b2_realised_fit": b2_real,
       "label": "y = 1 iff score(zt_p1120 answer) > score(a2)", "label_rate_fit": float(y.mean()), "label_rate_stage2": float(y[stage2].mean()),
       "scaler": {"features": G10.SCALARS, "mean": mean.tolist(), "std": std.tolist()},
       "scaler_h": {"file": "scaler_h.safetensors", "note": "per-dimension mean / std (+1e-3) of H over the fitting split (float16 records read as float32)"},
       "map": "16x16 adaptive avg pool, sum 1, log1p(256 m)", "feats": G10.FEATS, "train": G10.TRAIN, "batch": G10.BATCH, "seeds": G10.SEEDS,
       "fracs": G10.FRACS, "split_seed": SPLIT_SEED, "frac_seed": FRAC_SEED, "n_train": int(tr_all.sum()), "n_selection": int(is_sel.sum()),
       "quick_test": bool(args.quick), "device": DEV,
       "inputs_sha256": {f: sha(os.path.join(fd, f)) for f in ["items.jsonl", "rows.jsonl", "think.jsonl", "dedup_report.json", "split.json"] + hfiles},
       "auroc_selection_stage2_gent_e2": G10.auroc(e2[is_sel & stage2], y[is_sel & stage2]), "arms": {}, "learning_curve": {}}

tM, tY = torch.tensor(MI).to(DEV), torch.tensor(y).to(DEV)
SC = {}                              # fraction -> standardised (S, H) on the GPU, scalers fitted on that fraction's own subset


def scaled(frac):
    """Coordinator's ruling (2026-11-20): a 25% / 50% learning-curve model's scalers are fitted on its own subset; 100% = the
    fitting split (the saved scaler)."""
    if frac not in SC:
        ix = in_frac[frac]
        m_, s_ = S_raw[ix].mean(0), S_raw[ix].std(0) + 1e-6
        hm_, hs_ = H[ix].mean(0), H[ix].std(0) + 1e-3
        SC[frac] = (torch.tensor((S_raw - m_) / s_).to(DEV), torch.tensor((H - hm_) / hs_).to(DEV))
    return SC[frac]


SC[1.0] = (torch.tensor(S).to(DEV), torch.tensor(Hs).to(DEV))
va_idx = np.where(is_sel)[0]
logf = open(os.path.join(gd, "train_log.jsonl"), "w")


def eval_loss(m, idx, tS, tH):
    with torch.no_grad():
        return float(F.binary_cross_entropy_with_logits(m(tS[idx], tM[idx], tH[idx]), tY[idx]))


def scores(m, tS, tH):
    with torch.no_grad():
        return torch.sigmoid(m(tS, tM, tH)).cpu().numpy().astype(np.float64)


for arm in G10.ARMS:
    cfg = dict(G10.TRAIN[arm])
    if args.quick: cfg["epochs"] = 2
    a = {"features": G10.FEATS[arm], "params": None, "seeds": {}}
    for frac in G10.FRACS:
        tr_idx = np.where(in_frac[frac])[0]
        tS, tH = scaled(frac)
        lc = []
        for seed in G10.SEEDS:
            torch.manual_seed(seed)
            m = G10.ARMS[arm]().to(DEV)
            a["params"] = G10.n_params(m)
            opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
            gen = torch.Generator().manual_seed(seed)
            best = (float("inf"), None, -1)
            for ep in range(cfg["epochs"]):
                m.train()
                perm = tr_idx[torch.randperm(len(tr_idx), generator=gen).numpy()]
                for i in range(0, len(perm), G10.BATCH):
                    b = perm[i:i + G10.BATCH]
                    loss = F.binary_cross_entropy_with_logits(m(tS[b], tM[b], tH[b]), tY[b])
                    opt.zero_grad(); loss.backward(); opt.step()
                m.eval()
                tl, vl = eval_loss(m, tr_idx, tS, tH), eval_loss(m, va_idx, tS, tH)
                logf.write(json.dumps({"arm": arm, "frac": frac, "seed": seed, "epoch": ep, "train_loss": tl, "val_loss": vl}) + "\n")
                if vl < best[0]:
                    best = (vl, copy.deepcopy(m.state_dict()), ep)
            logf.flush()
            m.load_state_dict(best[1]); m.eval()
            sc = scores(m, tS, tH)
            au = G10.auroc(sc[is_sel & stage2], y[is_sel & stage2])
            lc.append({"seed": seed, "best_epoch": best[2], "val_loss": best[0], "auroc_selection_stage2": au, "n_train": int(len(tr_idx))})
            if frac == 1.0:
                thr, real, p2s = rate_thresholds(sc[is_sel], stage2[is_sel], int(is_sel.sum()))
                fn = f"{arm}_s{seed}.safetensors"
                save_file({k: v.detach().cpu().contiguous() for k, v in m.state_dict().items()}, os.path.join(gd, "weights", fn))
                a["seeds"][str(seed)] = {"file": "weights/" + fn, "best_epoch": best[2], "val_loss": best[0], "train_loss_at_best": eval_loss(m, tr_idx, tS, tH),
                                         "thr": thr, "realised_rate_selection": real, "stage2_share_selection": p2s, "auroc_selection_stage2": au,
                                         "auroc_selection_all": G10.auroc(sc[is_sel], y[is_sel]), "auroc_train_stage2": G10.auroc(sc[tr_idx][stage2[tr_idx]], y[tr_idx][stage2[tr_idx]])}
            print(f"{arm} ({G10.FEATS[arm]}) frac {frac} seed {seed}: params {a['params']}, best epoch {best[2]}, val loss {best[0]:.4f}, AUROC sel/stage2 {au:.3f}", flush=True)
        res["learning_curve"].setdefault(arm, {})[str(frac)] = {
            "n_train": int(len(tr_idx)), "auroc_mean": float(np.mean([x["auroc_selection_stage2"] for x in lc])),
            "auroc_sd": float(np.std([x["auroc_selection_stage2"] for x in lc])), "val_loss_mean": float(np.mean([x["val_loss"] for x in lc])),
            "val_loss_sd": float(np.std([x["val_loss"] for x in lc])), "per_seed": lc}
    a["auroc_selection_stage2_mean"] = res["learning_curve"][arm]["1.0"]["auroc_mean"]
    a["auroc_selection_stage2_sd"] = res["learning_curve"][arm]["1.0"]["auroc_sd"]
    res["arms"][arm] = a
logf.close()
cand = sorted(G10.TRAINED, key=lambda w: (-res["arms"][w]["auroc_selection_stage2_mean"], res["arms"][w]["params"]))
res["selected"] = cand[0]
res["selection_rule"] = ("highest seed-mean AUROC (thinking beats a2) on the stage-2 questions of the 20% split among " + " / ".join(G10.TRAINED)
                         + " (100% models); ties -> fewer parameters")
res["param_counts"] = {w: res["arms"][w]["params"] for w in res["arms"]}
json.dump(res, open(os.path.join(gd, "gate.json"), "w"), indent=1)
print("PARAMS " + json.dumps(res["param_counts"]), flush=True)
print(f"T1 {T1:.6f} | G-ent T2 {gent} realised {gent_real} | B2 {b2} | stage-2 share {p2_all:.3f} | label rate {y.mean():.3f}", flush=True)
print("SELECTED " + res["selected"] + " " + json.dumps({w: round(res["arms"][w]["auroc_selection_stage2_mean"], 4) for w in res["arms"]}), flush=True)
print("DONE", flush=True)
