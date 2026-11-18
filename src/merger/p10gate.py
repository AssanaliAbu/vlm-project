"""P10 trained gate (stage 2 -> 3 of the "look closer or think" cascade): features and the three matched arms.

Target: y = 1 iff the thinking answer a3 (`zt_p1120`) scores strictly higher than the zoom answer a2.
Inputs (fixed in notes/decisions.md, P10 implementation entry, before any fitting row):
  scalars (7): e1, e2 (first-answer-token entropies before / after the zoom), maxp1, maxp2, margin1, margin2,
               same = float(a1 == a2); standardised with the mean / std of the 80% fitting split.
  maps (2 x 16 x 16): layer-29 attention of the last prompt position, head mean, (1) first look over the page tokens
               (ph x pw), (2) band turn over the band tokens (2k x Wp/3); each resized with adaptive average pooling
               to 16 x 16, renormalised to sum 1, then log1p(256 * m).
Arms (about 0.2M parameters each, matched; counts printed by scripts/86): `mlp` (scalars), `cnn` (maps + scalars),
`tf` (one Transformer layer over 4 x 4 map patches + a scalar token + CLS), and `lr` (logistic regression, scalars).
"""
import base64

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID = 16
SCALARS = ["e1", "e2", "maxp1", "maxp2", "margin1", "margin2", "same"]


def map16(att_map):
    """[h, w] attention over an image span (any device) -> [16, 16] float32, sums to 1."""
    m = att_map.float()[None, None]
    m = F.adaptive_avg_pool2d(m, (GRID, GRID))[0, 0]
    return m / m.sum().clamp_min(1e-30)


def enc16(m):
    return base64.b64encode(m.detach().cpu().numpy().astype(np.float16).tobytes()).decode()


def dec16(s):
    return np.frombuffer(base64.b64decode(s), dtype=np.float16).astype(np.float32).reshape(GRID, GRID)


def map_input(m):
    """[.., 16, 16] normalised maps -> network input."""
    return np.log1p(256.0 * m) if isinstance(m, np.ndarray) else torch.log1p(256.0 * m)


class MLPGate(nn.Module):
    def __init__(self, h=448, p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(len(SCALARS), h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, 1))

    def forward(self, s, m=None):
        return self.net(s)[:, 0]


class CNNGate(nn.Module):
    def __init__(self, p=0.1):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
                                  nn.Conv2d(64, 96, 3, padding=1), nn.GELU(), nn.MaxPool2d(2), nn.Conv2d(96, 128, 3, padding=1), nn.GELU(),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.sp = nn.Sequential(nn.Linear(len(SCALARS), 64), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(192, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, s, m):
        return self.head(torch.cat([self.conv(m), self.sp(s)], 1))[:, 0]


class TFGate(nn.Module):
    """4 x 4 patches of each 16 x 16 map (2 x 16 tokens) + one scalar token + CLS, one pre-norm Transformer layer."""

    def __init__(self, d=128, heads=4, p=0.1):
        super().__init__()
        self.patch = nn.Linear(16, d)
        self.scal = nn.Linear(len(SCALARS), d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, 34, d))
        nn.init.normal_(self.pos, std=0.02); nn.init.normal_(self.cls, std=0.02)
        self.layer = nn.TransformerEncoderLayer(d, heads, 4 * d, p, activation="gelu", batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)

    def forward(self, s, m):
        B = m.shape[0]
        x = m.reshape(B, 2, 4, 4, 4, 4).permute(0, 1, 2, 4, 3, 5).reshape(B, 32, 16)  # (map, row block, col block) x 16 pixels
        t = torch.cat([self.cls.expand(B, -1, -1), self.scal(s)[:, None], self.patch(x)], 1) + self.pos
        return self.out(self.norm(self.layer(t)[:, 0]))[:, 0]


class LRGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(len(SCALARS), 1)

    def forward(self, s, m=None):
        return self.lin(s)[:, 0]


ARMS = {"mlp": MLPGate, "cnn": CNNGate, "tf": TFGate, "lr": LRGate}
USES_MAPS = {"mlp": False, "cnn": True, "tf": True, "lr": False}
# training settings (fixed before any fitting row)
TRAIN = {"mlp": {"lr": 1e-3, "wd": 1e-2, "epochs": 40}, "cnn": {"lr": 1e-3, "wd": 1e-2, "epochs": 40},
         "tf": {"lr": 1e-3, "wd": 1e-2, "epochs": 40}, "lr": {"lr": 1e-2, "wd": 0.0, "epochs": 100}}
BATCH = 64
SEEDS = [0, 1, 2]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def scalar_vec(f):
    """f: dict with the stage-1 / stage-2 signals of one question -> 7 raw scalars."""
    return [f["e1"], f["e2"], f["maxp1"], f["maxp2"], f["margin1"], f["margin2"], float(f["a1"] == f["a2"])]


def auroc(score, y):
    """Mann-Whitney AUROC with ties counted half; nan if one class is empty."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    p, n = score[y], score[~y]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([p, n]), kind="mergesort")
    allv = np.concatenate([p, n])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):
        k = i
        while k + 1 < len(allv) and allv[k + 1] == allv[i]: k += 1
        ranks[i:k + 1] = 0.5 * (i + k) + 1
        i = k + 1
    r = np.empty(len(allv)); r[order] = ranks
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))
