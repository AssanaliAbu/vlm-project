"""Merger modules.

API (fixed for every merger of the project): a merger reads the unpooled ViT patch grid and returns the pooled tokens
*before* Gemma's sqrt(768) scale:

    forward(patches[B, H, W, D], k) -> avg_k(patches) + residual   # [B, H/k, W/k, D]

The base path is always the plain k x k average. The trainable branch ends in a
zero-initialized layer, so at init residual == 0 exactly and the merger is plain average
pooling (step-0 equivalence: at initialisation the merger output equals plain average pooling). `patch_gemma.py` adds `residual(...)` to Gemma's own pooled output, so the
base path stays bit-identical to stock Gemma.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def avg_pool_grid(patches: torch.Tensor, k: int) -> torch.Tensor:
    """[B, H, W, D] -> [B, H/k, W/k, D] plain k x k average (fp32 in, fp32 out)."""
    x = patches.permute(0, 3, 1, 2)
    return F.avg_pool2d(x, k).permute(0, 2, 3, 1)


def _rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x.pow(2).mean(-1, keepdim=True).add(eps).sqrt()


class Merger(nn.Module):
    """Base class: subclasses implement `residual(patches, avg, k)`."""

    def residual(self, patches: torch.Tensor, avg: torch.Tensor, k: int) -> torch.Tensor:
        """Trainable residual [B, H/k, W/k, D] added to the k x k average `avg`."""
        raise NotImplementedError

    def forward(self, patches: torch.Tensor, k: int) -> torch.Tensor:
        """patches [B, H, W, D] -> avg_k(patches) + residual, [B, H/k, W/k, D] fp32."""
        patches = patches.float()
        avg = avg_pool_grid(patches, k)
        return avg + self.residual(patches, avg, k)


class PostPoolMLP(Merger):
    """Arm B: avg + W_o . MLP(avg). Sees only the average (capacity control).

    The branch works on RMS-normalized tokens and its output is rescaled by the token's RMS,
    so one learning rate fits every token. ViT outlier channels make raw magnitudes vary
    widely, and only direction reaches the LLM anyway: embed_vision is a scale-free RMSNorm.
    """

    def __init__(self, dim: int = 768, hidden: int = 320) -> None:
        super().__init__()
        self.fc = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.w_o = nn.Linear(hidden, dim)
        nn.init.zeros_(self.w_o.weight)
        nn.init.zeros_(self.w_o.bias)

    def residual(self, patches: torch.Tensor, avg: torch.Tensor, k: int) -> torch.Tensor:
        """MLP residual on the RMS-normalised average, rescaled by its RMS."""
        scale = _rms(avg)
        return scale * self.w_o(self.act(self.fc(avg / scale)))


class HiResConv(Merger):
    """Hybrid pilot (2026-11-10): residual read from a HIGH-RES patch grid, added to a base token.

    `patches` is the high-res grid [B, H, W, D]; `avg` is the base token grid [B, H/k, W/k, D].
    In the hybrid setup the base is the stock low-res token (downscaled image, 3x3 pool), not
    the k x k average of `patches`. Branch: per-patch RMS-norm -> Linear(D, r) -> k x k conv
    with stride k (order-aware: each window slot has its own weights) -> + Linear(base) -> GELU
    -> zero-init W_o, rescaled by the base token's RMS. Zero at init (step-0 equivalence).
    """

    def __init__(self, dim: int = 768, r: int = 32, hidden: int = 512, k: int = 6) -> None:
        super().__init__()
        self.reduce = nn.Linear(dim, r)
        self.conv = nn.Conv2d(r, hidden, k, stride=k)
        self.fc_b = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.w_o = nn.Linear(hidden, dim)
        nn.init.zeros_(self.w_o.weight)
        nn.init.zeros_(self.w_o.bias)

    def residual(self, patches: torch.Tensor, avg: torch.Tensor, k: int) -> torch.Tensor:
        """Residual read from the high-res patch grid (k x k stride-k conv) plus the base token."""
        x = self.reduce(patches / _rms(patches))
        x = self.conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        scale = _rms(avg)
        return scale * self.w_o(self.act(x + self.fc_b(avg / scale)))


class PostPoolMLPWide(PostPoolMLP):
    """Control for the hybrid pilot: sees only the base token; params matched to HiResConv."""

    def __init__(self, dim: int = 768, hidden: int = 912) -> None:
        super().__init__(dim, hidden)


MERGERS = {"B": PostPoolMLP, "Bwide": PostPoolMLPWide, "H": HiResConv}


def build_merger(name: str, **kw) -> Merger:
    """A freshly initialised merger of arm `name` (a key of MERGERS); `kw` go to its constructor."""
    return MERGERS[name](**kw)


def n_trainable(m: nn.Module) -> int:
    """Number of trainable (requires_grad) parameters of a module."""
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
