"""Small trained row selectors on frozen Gemma 4 E4B, trained and scored from the action tables.
Decision rule: notes/decisions.md, "Selector heads" (2026-11-13). Gemma is not loaded here: the
heads read stored first-look features (scripts/30) and every policy is scored exactly by lookup
in the validation tables. Only the head trains; its parameter count is printed and asserted
(< 0.5M).

Task: given the first look at the blurry page, score the page rows; the chosen band is the
candidate band with the highest summed row score ("where"); a second output predicts whether
the attention band beats the blurry page ("whether").
Heads: cnn (2-D convolutions over the token grid), tf (Transformer over the grid cells),
mamba (bidirectional Mamba over the cells in page order, only if `mamba_ssm` is installed),
mlp (per cell, no spatial context: control).
Inputs (--feats, any of): att = last-prompt-token attention per head at layers 23/29/35/41
(ViCrop / LookZoom-style signal); att29 = layer 29 only; qatt = attention of the question's
tokens at layers 17 and 23, max and mean over tokens (HiDe-style signal); the "whether" output
also gets the last token's hidden states at layers 29 and 41 and the first-token confidence
(GapSight-style signal).
`--residual` adds the training-free attention row score to the head's row score (learned scale),
so the head starts from the training-free selector; without it the head learns from scratch.
Controls: shuffled labels (band targets permuted within each question); baselines from the
tables (attention band, random band, top band, best band).

Usage: python scripts/34_train_heads.py --tables DIR --stock preds.jsonl --out DIR
"""
import argparse, json, math, os, random, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--tables", required=True, help="folder with train_mix/, val_docvqa/, val_infovqa/")
ap.add_argument("--stock", default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--archs", nargs="+", default=["cnn", "tf", "mamba", "mlp"])
ap.add_argument("--feats", nargs="+", default=["att+qatt", "att", "att29", "qatt"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--eps", type=float, default=0.05, help="bands within eps of the best band's utility count as correct choices")
ap.add_argument("--device", default="cpu", help="the heads are tiny; the CPU is enough and leaves the GPU alone")
ap.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 1.0], help="learning curve (first arch and feature set)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
dev = args.device
torch.set_num_threads(min(6, os.cpu_count() or 1))
try:
    from mamba_ssm import Mamba
except Exception as e:  # optional
    Mamba = None
    print(f"mamba_ssm not available ({type(e).__name__}); the mamba head is skipped", flush=True)

ROWS = 3


def zlog(a):
    """log-attention standardised per map; a: [..., h, w]."""
    x = np.log(a.astype(np.float32) + 1e-6)
    return (x - x.mean((-1, -2), keepdims=True)) / (x.std((-1, -2), keepdims=True) + 1e-6)


def load(name):
    d = os.path.join(args.tables, name)
    rows = [json.loads(l) for l in open(os.path.join(d, "table.jsonl"))]
    shards, out = {}, []
    for r in rows:
        if not r["bands"]: continue
        if r["shard"] not in shards: shards[r["shard"]] = np.load(os.path.join(d, f"feat_{r['shard']:04d}.npz"))
        z = shards[r["shard"]]
        key = f"{r['src']}__{r['qid']}__"
        att, hid, qatt = z[key + "att"], z[key + "hid"].astype(np.float32), z[key + "qatt"].astype(np.float32)
        w, h = r["grid"]
        qa = np.stack([qatt.max(1), qatt.mean(1)], 1).reshape(4, h, w) if qatt.shape[1] else np.zeros((4, h, w), np.float32)
        base = att.astype(np.float32)[1].mean(0).sum(-1)                       # layer-29 row mass (the training-free selector)
        b = sorted(r["bands"], key=lambda x: x["start"])
        out.append({"src": r["src"], "qid": r["qid"], "h": h, "w": w,
                    "x": torch.from_numpy(np.concatenate([zlog(att.reshape(32, h, w)), zlog(qa)], 0)),   # 32 + 4 channels
                    "base": torch.from_numpy((base / base.sum()).astype(np.float32)), "hid": hid.reshape(-1),
                    "conf": np.array([r["conf"]["p1"], r["conf"]["margin"], r["conf"]["entropy"]], np.float32),
                    "starts": [x["start"] for x in b], "anls": np.array([x["anls"] for x in b], np.float32),
                    "lp": np.array([x["lp"] if x["lp"] is not None else -5.0 for x in b], np.float32),
                    "coarse": r["coarse"]["anls"], "attn_start": r["attn_start"]})
    return out


t0 = time.time()
TRAIN, VAL = load("train_mix"), {"DocVQA": load("val_docvqa"), "InfographicVQA": load("val_infovqa")}
hid_mean = np.mean([q["hid"] for q in TRAIN], 0); hid_std = np.std([q["hid"] for q in TRAIN], 0) + 1e-6
for q in TRAIN + [q for V in VAL.values() for q in V]:
    q["g"] = torch.from_numpy(np.concatenate([(q["hid"] - hid_mean) / hid_std, q["conf"]]).astype(np.float32))
    q["u"] = q["anls"] + 0.05 * np.clip(q["lp"], -5, 0) / 5          # band utility: ANLS, ties broken by the gold log-probability
print(f"loaded {len(TRAIN)} training and {', '.join(f'{len(v)} {k}' for k, v in VAL.items())} validation questions with bands, {time.time() - t0:.0f}s", flush=True)
CH = {"att": list(range(32)), "att29": list(range(8, 16)), "qatt": list(range(32, 36)), "att+qatt": list(range(36))}


def collate(qs, feats):
    H, W = max(q["h"] for q in qs), max(q["w"] for q in qs)
    ch = CH[feats]
    x = torch.zeros(len(qs), len(ch), H, W); m = torch.zeros(len(qs), H, W, dtype=torch.bool); base = torch.zeros(len(qs), H)
    for i, q in enumerate(qs):
        x[i, :, :q["h"], :q["w"]] = q["x"][ch]; m[i, :q["h"], :q["w"]] = True
        base[i, :q["h"]] = q["base"]
    return x.to(dev), m.to(dev), base.to(dev), torch.stack([q["g"] for q in qs]).to(dev)


class Head(nn.Module):
    def __init__(self, arch, c_in, g_dim, residual, d=48):
        super().__init__()
        self.arch, self.residual = arch, residual
        if arch == "cnn":
            self.net = nn.Sequential(nn.Conv2d(c_in, d, 3, padding=1), nn.GELU(), nn.Conv2d(d, d, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(d, d, 3, padding=1), nn.GELU())
        else:
            self.inp = nn.Linear(c_in + 8, d)
            if arch == "tf":
                self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True), 2)
            elif arch == "mamba":
                self.fwd, self.bwd, self.norm = Mamba(d_model=d, d_state=16, d_conv=4, expand=2), Mamba(d_model=d, d_state=16, d_conv=4, expand=2), nn.LayerNorm(d)
            else:
                self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.row = nn.Conv1d(d, 1, 3, padding=1) if arch != "mlp" else nn.Conv1d(d, 1, 1)
        self.g = nn.Linear(g_dim, 32)
        self.gate = nn.Sequential(nn.Linear(d + 32, 32), nn.GELU(), nn.Linear(32, 1))
        self.alpha = nn.Parameter(torch.full((), 10.0))
        if residual:                                   # start exactly at the training-free selector: the head's own row score is zero
            nn.init.zeros_(self.row.weight); nn.init.zeros_(self.row.bias)

    def forward(self, x, m, base, g):
        B, C, H, W = x.shape
        if self.arch == "cnn":
            f = self.net(x)
        else:
            ys = torch.linspace(0, 1, H, device=x.device)[None, :, None].expand(B, H, W)
            xs = torch.linspace(0, 1, W, device=x.device)[None, None, :].expand(B, H, W)
            pe = torch.stack([fn(k * math.pi * v) for v in (ys, xs) for k in (1, 4) for fn in (torch.sin, torch.cos)], 1)
            t = self.inp(torch.cat([x, pe], 1).flatten(2).transpose(1, 2))                    # [B, H*W, d]
            if self.arch == "tf":
                t = self.net(t, src_key_padding_mask=~m.flatten(1))
            elif self.arch == "mamba":
                t = t * m.flatten(1)[..., None]
                t = self.norm(t + self.fwd(t) + self.bwd(t.flip(1)).flip(1))
            else:
                t = self.net(t)
            f = t.transpose(1, 2).reshape(B, -1, H, W)
        f = f * m[:, None]
        rowf = f.sum(3) / m.sum(2).clamp_min(1)[:, None]
        rs = self.row(rowf).squeeze(1)
        if self.residual: rs = rs + self.alpha * base
        pooled = f.sum((2, 3)) / m.sum((1, 2)).clamp_min(1)[:, None]
        return rs, self.gate(torch.cat([pooled, self.g(g)], 1)).squeeze(1)


def band_scores(rs, qs):
    """Summed row score of every candidate band: [B, S] (padded entries are -inf)."""
    S = max(len(q["starts"]) for q in qs)
    st = torch.zeros(len(qs), S, dtype=torch.long, device=rs.device); ok = torch.zeros(len(qs), S, dtype=torch.bool, device=rs.device)
    for i, q in enumerate(qs):
        st[i, :len(q["starts"])] = torch.tensor(q["starts"], device=rs.device); ok[i, :len(q["starts"])] = True
    cs = F.pad(rs, (1, ROWS)).cumsum(1)                      # cs[:, k] = sum of the first k row scores (rows past the page are padding)
    return (cs.gather(1, st + ROWS) - cs.gather(1, st)).masked_fill(~ok, float("-inf"))


def run(arch, feats, seed, residual, shuffle=False, frac=1.0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    c_in = len(CH[feats])
    head = Head(arch, c_in, TRAIN[0]["hid"].size + 3, residual).to(dev)
    n_par = sum(p.numel() for p in head.parameters())
    assert n_par < 500_000, n_par
    data = TRAIN[:int(len(TRAIN) * frac)]
    perm = {id(q): np.random.permutation(len(q["starts"])) for q in data} if shuffle else None
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * math.ceil(len(data) / args.bs))
    for ep in range(args.epochs):
        head.train(); order = np.random.permutation(len(data))
        for a in range(0, len(order), args.bs):
            qs = [data[i] for i in order[a:a + args.bs]]
            x, m, base_, g = collate(qs, feats)
            rs, gate = head(x, m, base_, g)
            rs = rs.masked_fill(~m.any(2), 0.0)
            sc = band_scores(rs, qs)
            # "where" loss: put the probability mass on the bands that are (nearly) as good as the best one.
            # Questions on which every band is equally good say nothing about where to look and are skipped,
            # otherwise they would push the scores towards uniform and erase the attention prior.
            pos = torch.zeros_like(sc, dtype=torch.bool)
            for i, q in enumerate(qs):
                u = q["u"] if perm is None else q["u"][perm[id(q)]]
                pos[i, :len(u)] = torch.from_numpy(u >= u.max() - args.eps)
            informative = pos.any(1) & (pos.sum(1) < torch.isfinite(sc).sum(1))
            lsm = torch.log_softmax(sc, 1)
            where = -(torch.logsumexp(lsm.masked_fill(~pos, float("-inf")), 1)[informative]).mean() if informative.any() else sc.sum() * 0
            y = torch.tensor([float(q["anls"][q["starts"].index(q["attn_start"])] > q["coarse"]) for q in qs], device=dev)
            loss = where + F.binary_cross_entropy_with_logits(gate, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    head.eval(); res = {"params": n_par}
    with torch.no_grad():
        for ds, V in VAL.items():
            sel, gates = [], []
            for a in range(0, len(V), 256):
                qs = V[a:a + 256]
                x, m, base_, g = collate(qs, feats)
                rs, gate = head(x, m, base_, g)
                pick = band_scores(rs.masked_fill(~m.any(2), 0.0), qs).argmax(1).tolist()
                sel += [float(q["anls"][k]) for q, k in zip(qs, pick)]
                gates += gate.tolist()
            res[ds] = {"anls": float(np.mean(sel)), "sel": sel, "gate": gates}
    return res


def auroc(score, y):
    s, y = np.asarray(score), np.asarray(y, bool)
    if y.all() or not y.any(): return float("nan")
    r = np.argsort(np.argsort(s)) + 1.0
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


base = {}
for ds, V in VAL.items():
    at = [float(q["anls"][q["starts"].index(q["attn_start"])]) for q in V]
    base[ds] = {"page": float(np.mean([q["coarse"] for q in V])), "attention band": float(np.mean(at)),
                "random band": float(np.mean([q["anls"].mean() for q in V])), "top band": float(np.mean([q["anls"][0] for q in V])),
                "best band": float(np.mean([q["anls"].max() for q in V])), "_attn": at,
                "_helps": [a > q["coarse"] for a, q in zip(at, V)]}
print("baselines: " + json.dumps({ds: {k: round(v, 3) for k, v in b.items() if not k.startswith("_")} for ds, b in base.items()}), flush=True)

results = []
def record(tag, arch, feats, residual, shuffle=False, frac=1.0):
    per_seed = [run(arch, feats, s, residual, shuffle, frac) for s in args.seeds]
    row = {"tag": tag, "arch": arch, "feats": feats, "residual": residual, "shuffle": shuffle, "frac": frac, "params": per_seed[0]["params"]}
    for ds in VAL:
        a = [r[ds]["anls"] for r in per_seed]
        row[ds] = {"mean": float(np.mean(a)), "std": float(np.std(a)), "seeds": a,
                   "vs_attention": float(np.mean(a) - base[ds]["attention band"]),
                   "gate_auroc": float(np.mean([auroc(r[ds]["gate"], base[ds]["_helps"]) for r in per_seed])),
                   "sel_seed0": per_seed[0][ds]["sel"]}
    results.append(row)
    print(f"{tag:34s} params {row['params']:6d} | " + " | ".join(
        f"{ds}: {row[ds]['mean']:.3f} ± {row[ds]['std']:.3f} ({row[ds]['vs_attention']:+.3f} vs attention), gate AUROC {row[ds]['gate_auroc']:.3f}"
        for ds in VAL) + f" | {time.time() - t0:.0f}s", flush=True)


archs = [a for a in args.archs if a != "mamba" or Mamba is not None]
for arch in archs:                                   # architecture comparison, default inputs, starting from the attention selector
    record(f"{arch} / {args.feats[0]} / residual", arch, args.feats[0], True)
for feats in args.feats[1:]:                         # which first-look signal
    record(f"{archs[0]} / {feats} / residual", archs[0], feats, True)
for arch in archs[:2]:                               # learning from scratch, without the attention prior
    record(f"{arch} / {args.feats[0]} / scratch", arch, args.feats[0], False)
record(f"{archs[0]} / {args.feats[0]} / scratch / SHUFFLED", archs[0], args.feats[0], False, shuffle=True)
record(f"{archs[0]} / {args.feats[0]} / residual / SHUFFLED", archs[0], args.feats[0], True, shuffle=True)
for fr in args.fractions[:-1]:                       # learning curve
    record(f"{archs[0]} / {args.feats[0]} / residual / {fr:.0%} data", archs[0], args.feats[0], True, frac=fr)

json.dump({"baselines": {ds: {k: v for k, v in b.items() if not k.startswith("_")} for ds, b in base.items()},
           "results": [{k: ({kk: vv for kk, vv in v.items() if kk != "sel_seed0"} if isinstance(v, dict) else v) for k, v in r.items()} for r in results],
           "args": vars(args), "git": os.environ.get("GIT_COMMIT", "unknown")}, open(os.path.join(args.out, "heads.json"), "w"), indent=1)
lines = ["Trained row selectors (frozen Gemma, heads under 0.5M parameters), scored by lookup in the validation tables; "
         f"mean ± std over seeds {args.seeds}. Baselines: " + "; ".join(
             f"{ds}: page {b['page']:.3f}, random band {b['random band']:.3f}, top band {b['top band']:.3f}, attention band "
             f"{b['attention band']:.3f}, best band {b['best band']:.3f}" for ds, b in base.items()), "",
         "| Head / inputs / start | Params | " + " | ".join(f"{ds} ANLS | vs attention band | gate AUROC" for ds in VAL) + " |",
         "|---|---|" + "---|---|---|" * len(VAL)]
for r in results:
    lines.append(f"| {r['tag']} | {r['params']} | " + " | ".join(
        f"{r[ds]['mean']:.3f} ± {r[ds]['std']:.3f} | {r[ds]['vs_attention']:+.3f} | {r[ds]['gate_auroc']:.3f}" for ds in VAL) + " |")
open(os.path.join(args.out, "heads.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines)); print("DONE", flush=True)
