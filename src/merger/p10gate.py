"""P10 trained gate (stage 2 -> 3 of the "look closer or think" cascade): features and the matched arms.

Target: y = 1 iff the thinking answer a3 (`zt_p1120`) scores strictly higher than the zoom answer a2.
Feature groups (fixed in the project's decision log before any fitting row; group H added by the 2026-11-20 amendment):
  S (7 scalars): e1, e2 (first-answer-token entropies before / after the zoom), maxp1, maxp2, margin1, margin2,
         same = float(a1 == a2); standardised with the mean / std of the fitting split.
  A (2 x 16 x 16 maps): layer-29 attention of the last prompt position, head mean, (1) first look over the page tokens
         (ph x pw), (2) band turn over the band tokens (2k x Wp/3); each resized with adaptive average pooling to 16 x 16,
         renormalised to sum 1, then log1p(256 * m).
  H (2 x 2560): the LLM's last-position hidden state at the output of decoder layer 29 at the stage-1 prompt and at the
         stage-2 (band) prompt (float16 on disk), standardised per dimension with the fitting split's mean / std.
Arms (forward(s, m, h) for all; unused inputs ignored):
  lr     logistic regression on S                                       (reference)
  probe  linear probe on H alone (Linear(5120, 1))                      (reference)
  mlp    S;         cnn  S + A;      tf  S + A           about 0.2M parameters each
  mlp_h, cnn_h, tf_h: the same readers + H through per-stage linear projections, about 1.0M parameters each
         (`cnn_h` and `tf_h` differ only in how they read the maps).
"""

import base64

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID = 16
HDIM = 2560
SCALARS = ["e1", "e2", "maxp1", "maxp2", "margin1", "margin2", "same"]
NS = len(SCALARS)


def map16(att_map: torch.Tensor) -> torch.Tensor:
    """[h, w] attention over an image span (any device) -> [16, 16] float32, sums to 1."""
    m = att_map.float()[None, None]
    m = F.adaptive_avg_pool2d(m, (GRID, GRID))[0, 0]
    return m / m.sum().clamp_min(1e-30)


def enc16(m: torch.Tensor) -> str:
    """[16, 16] map -> base64 string of its float16 bytes (compact JSON storage)."""
    return base64.b64encode(m.detach().cpu().numpy().astype(np.float16).tobytes()).decode()


def dec16(s: str) -> np.ndarray:
    """Inverse of `enc16`: base64 string -> float32 [16, 16] array."""
    return np.frombuffer(base64.b64decode(s), dtype=np.float16).astype(np.float32).reshape(GRID, GRID)


def map_input(m: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """[.., 16, 16] normalised maps -> network input."""
    return np.log1p(256.0 * m) if isinstance(m, np.ndarray) else torch.log1p(256.0 * m)


class HProj(nn.Module):
    """Per-stage linear projections of the two standardised hidden states -> [B, 2, d]."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.p1, self.p2 = nn.Linear(HDIM, d), nn.Linear(HDIM, d)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h [B, 2, 2560] -> [B, 2, d]."""
        return torch.stack([self.p1(h[:, 0]), self.p2(h[:, 1])], 1)


class LRGate(nn.Module):
    """Logistic regression on the 7 scalars S (reference arm)."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(NS, 1)

    def forward(self, s: torch.Tensor, m: torch.Tensor | None = None, h: torch.Tensor | None = None) -> torch.Tensor:
        """Logits [B] from the scalars s [B, 7]; m and h are ignored."""
        return self.lin(s)[:, 0]


class ProbeGate(nn.Module):
    """Linear probe on the two hidden states H alone (reference arm)."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(2 * HDIM, 1)

    def forward(self, s: torch.Tensor, m: torch.Tensor | None = None, h: torch.Tensor | None = None) -> torch.Tensor:
        """Logits [B] from h [B, 2, 2560]; s and m are ignored."""
        return self.lin(h.reshape(h.shape[0], -1))[:, 0]


class MLPGate(nn.Module):
    """S only (0.2M) or, with hd > 0, S + flattened maps + projected H (1.0M)."""

    def __init__(self, h: int = 448, hd: int = 0, p: float = 0.1) -> None:
        super().__init__()
        self.hd = hd
        self.hp = HProj(hd) if hd else None
        n_in = NS + (2 * GRID * GRID + 2 * hd if hd else 0)
        self.net = nn.Sequential(
            nn.Linear(n_in, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, 1)
        )

    def forward(self, s: torch.Tensor, m: torch.Tensor | None = None, h: torch.Tensor | None = None) -> torch.Tensor:
        """Logits [B]; maps and hidden states are read only when hd > 0."""
        x = s if not self.hd else torch.cat([s, m.reshape(m.shape[0], -1), self.hp(h).reshape(h.shape[0], -1)], 1)
        return self.net(x)[:, 0]


class CNNGate(nn.Module):
    """Small CNN over the two 16 x 16 attention maps + an MLP on S (+ projected H when hd > 0)."""

    def __init__(self, hd: int = 0, head: int = 64, p: float = 0.1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(96, 128, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.sp = nn.Sequential(nn.Linear(NS, 64), nn.GELU())
        self.hd = hd
        self.hp = HProj(hd) if hd else None
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(192 + 2 * hd, head), nn.GELU(), nn.Linear(head, 1))

    def forward(self, s: torch.Tensor, m: torch.Tensor, h: torch.Tensor | None = None) -> torch.Tensor:
        """Logits [B] from s [B, 7], maps m [B, 2, 16, 16] and optionally h [B, 2, 2560]."""
        parts = [self.conv(m), self.sp(s)]
        if self.hd:
            parts.append(F.gelu(self.hp(h)).reshape(h.shape[0], -1))
        return self.head(torch.cat(parts, 1))[:, 0]


class TFGate(nn.Module):
    """4 x 4 patches of each 16 x 16 map (2 x 16 tokens) + one scalar token (+ two H tokens) + CLS, one pre-norm layer."""

    def __init__(self, d: int = 128, heads: int = 4, use_h: bool = False, p: float = 0.1) -> None:
        super().__init__()
        self.use_h = use_h
        self.patch = nn.Linear(16, d)
        self.scal = nn.Linear(NS, d)
        self.hp = HProj(d) if use_h else None
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, 34 + (2 if use_h else 0), d))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.cls, std=0.02)
        self.layer = nn.TransformerEncoderLayer(
            d, heads, 4 * d, p, activation="gelu", batch_first=True, norm_first=True
        )
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)

    def forward(self, s: torch.Tensor, m: torch.Tensor, h: torch.Tensor | None = None) -> torch.Tensor:
        """Logits [B] read from the CLS token."""
        B = m.shape[0]
        x = (
            m.reshape(B, 2, 4, 4, 4, 4).permute(0, 1, 2, 4, 3, 5).reshape(B, 32, 16)
        )  # (map, row block, col block) x 16 pixels
        toks = (
            [self.cls.expand(B, -1, -1), self.scal(s)[:, None]] + ([self.hp(h)] if self.use_h else []) + [self.patch(x)]
        )
        t = torch.cat(toks, 1) + self.pos
        return self.out(self.norm(self.layer(t)[:, 0]))[:, 0]


ARMS = {
    "lr": LRGate,
    "probe": ProbeGate,
    "mlp": MLPGate,
    "cnn": CNNGate,
    "tf": TFGate,
    "mlp_h": lambda: MLPGate(h=320, hd=128),
    "cnn_h": lambda: CNNGate(hd=128, head=320),
    "tf_h": lambda: TFGate(d=144, use_h=True),
}
FEATS = {
    "lr": "S",
    "probe": "H",
    "mlp": "S",
    "cnn": "S+A",
    "tf": "S+A",
    "mlp_h": "S+A+H",
    "cnn_h": "S+A+H",
    "tf_h": "S+A+H",
}
USES_MAPS = {a: "A" in f for a, f in FEATS.items()}
USES_H = {a: "H" in f for a, f in FEATS.items()}
TRAINED = ["mlp", "cnn", "tf", "mlp_h", "cnn_h", "tf_h"]  # candidates for the headline G-trn row
# training settings (fixed before any fitting row): loss = BCE with logits, AdamW, batch 64, best epoch by validation loss
TRAIN = {
    "lr": {"lr": 1e-2, "wd": 0.0, "epochs": 100},
    "probe": {"lr": 1e-3, "wd": 1e-2, "epochs": 60},
    "mlp": {"lr": 1e-3, "wd": 1e-2, "epochs": 40},
    "cnn": {"lr": 1e-3, "wd": 1e-2, "epochs": 40},
    "tf": {"lr": 1e-3, "wd": 1e-2, "epochs": 40},
    "mlp_h": {"lr": 5e-4, "wd": 5e-2, "epochs": 40},
    "cnn_h": {"lr": 5e-4, "wd": 5e-2, "epochs": 40},
    "tf_h": {"lr": 5e-4, "wd": 5e-2, "epochs": 40},
}
BATCH = 64
SEEDS = [0, 1, 2]
FRACS = [0.25, 0.5, 1.0]


def n_params(m: nn.Module) -> int:
    """Total number of parameters of a module."""
    return sum(p.numel() for p in m.parameters())


def scalar_vec(f: dict) -> list[float]:
    """f: dict with the stage-1 / stage-2 signals of one question -> 7 raw scalars."""
    return [f["e1"], f["e2"], f["maxp1"], f["maxp2"], f["margin1"], f["margin2"], float(f["a1"] == f["a2"])]


def read_h(path: str, offs) -> np.ndarray:
    """float16 H records (2 x 2560 per question) at record indices `offs` -> float32 [n, 2, 2560]."""
    mm = np.memmap(path, dtype=np.float16, mode="r").reshape(-1, 2, HDIM)
    return np.asarray(mm[np.asarray(offs, int)], np.float32)


def auroc(score, y) -> float:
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
        while k + 1 < len(allv) and allv[k + 1] == allv[i]:
            k += 1
        ranks[i : k + 1] = 0.5 * (i + k) + 1
        i = k + 1
    r = np.empty(len(allv))
    r[order] = ranks
    return float((r[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))
