"""Merger modules.

API (CLAUDE.md): a merger reads the unpooled ViT patch grid and returns the pooled tokens
*before* Gemma's sqrt(768) scale:

    forward(patches[B, H, W, D], k) -> avg_k(patches) + residual   # [B, H/k, W/k, D]

The base path is always the plain k x k average. The trainable branch ends in a
zero-initialized layer, so at init residual == 0 exactly and the merger is plain average
pooling (rule 2). `patch_gemma.py` adds `residual(...)` to Gemma's own pooled output, so the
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
        raise NotImplementedError

    def forward(self, patches: torch.Tensor, k: int) -> torch.Tensor:
        patches = patches.float()
        avg = avg_pool_grid(patches, k)
        return avg + self.residual(patches, avg, k)


class PostPoolMLP(Merger):
    """Arm B: avg + W_o . MLP(avg). Sees only the average (capacity control).

    The branch works on RMS-normalized tokens and its output is rescaled by the token's RMS,
    so one learning rate fits every token. ViT outlier channels make raw magnitudes vary
    widely, and only direction reaches the LLM anyway: embed_vision is a scale-free RMSNorm.
    """

    def __init__(self, dim: int = 768, hidden: int = 320):
        super().__init__()
        self.fc = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.w_o = nn.Linear(hidden, dim)
        nn.init.zeros_(self.w_o.weight)
        nn.init.zeros_(self.w_o.bias)

    def residual(self, patches, avg, k):
        scale = _rms(avg)
        return scale * self.w_o(self.act(self.fc(avg / scale)))


MERGERS = {"B": PostPoolMLP}


def build_merger(name: str, **kw) -> Merger:
    return MERGERS[name](**kw)


def n_trainable(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
