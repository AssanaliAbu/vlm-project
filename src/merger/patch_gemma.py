"""Hook a merger into Gemma 4's vision pooler and make the window size switchable.

Verified facts this relies on (notes/gemma4_internals.md, transformers 5.15.0):
- `Gemma4VisionPooler.forward` average-pools by patch position, then scales by sqrt(768) in fp32.
  We add the merger residual *before* that scale, on top of Gemma's own pooled output, so at
  init (residual == 0) the output is bit-identical to stock Gemma.
- The window size k is read from `config.vision_config.pooling_kernel_size` (the same object as
  `vision_tower.config`), and the processor must be called with the same k (rule 6: pass
  `max_soft_tokens` and `pooling_kernel_size` explicitly on every call).
- Patches are row-major (y outer, x inner) with padding at the end; both grid sides must be
  divisible by k, or Gemma's pooling silently mixes rows. Asserted here.
- The ViT encoder output doesn't depend on k, so one encoder pass can feed both a k=3 teacher
  and a k=6 student (`EncoderCache`).
"""
import torch

from .modules import Merger


def set_pooling_kernel(model, k: int) -> None:
    model.config.vision_config.pooling_kernel_size = k
    vt = model.model.vision_tower
    if vt.config is not model.config.vision_config:  # defensive; verified to be the same object
        vt.config.pooling_kernel_size = k


def _grid_from_positions(hidden: torch.Tensor, pos: torch.Tensor, valid: torch.Tensor):
    """hidden [N, D], pos [N, 2] (x, y), valid [N] -> grid [H, W, D] (row-major check enforced)."""
    p = pos[valid]
    W, H = int(p[:, 0].max()) + 1, int(p[:, 1].max()) + 1
    n = H * W
    if int(valid.sum()) != n or not bool(valid[:n].all()):
        raise ValueError("expected real patches first, padding last")
    xs = torch.arange(W, device=pos.device).repeat(H)
    ys = torch.arange(H, device=pos.device).repeat_interleave(W)
    if not (torch.equal(p[:, 0], xs) and torch.equal(p[:, 1], ys)):
        raise ValueError("patch order is not row-major")
    return hidden[:n].reshape(H, W, -1), H, W


class MergerPatch:
    """Replaces `vision_tower.pooler.forward`. `enabled=False` gives plain Gemma pooling."""

    def __init__(self, model, merger: Merger | None):
        self.model = model
        self.merger = merger
        self.enabled = merger is not None
        self.pooler = model.model.vision_tower.pooler
        self._orig_forward = self.pooler.forward
        self.pooler.forward = self._forward

    def remove(self):
        self.pooler.forward = self._orig_forward

    def _forward(self, hidden_states, pixel_position_ids, padding_positions, output_length=None):
        if not self.enabled or hidden_states.shape[1] == output_length:
            return self._orig_forward(hidden_states, pixel_position_ids, padding_positions, output_length)
        pooler = self.pooler
        hs = hidden_states.masked_fill(padding_positions.unsqueeze(-1), 0.0)
        base, mask = pooler._avg_pool_by_positions(hs, pixel_position_ids, output_length)  # Gemma's own avg
        k = int((hs.shape[1] // output_length) ** 0.5)
        out = base.float()
        res_rows = []
        for b in range(hs.shape[0]):
            grid, H, W = _grid_from_positions(hs[b], pixel_position_ids[b], ~padding_positions[b])
            if H % k or W % k:
                raise ValueError(f"patch grid {W}x{H} not divisible by k={k}; Gemma would mix rows")
            patches = grid[None].float()
            avg = torch.nn.functional.avg_pool2d(patches.permute(0, 3, 1, 2), k).permute(0, 2, 3, 1)
            r = self.merger.residual(patches, avg, k)[0].reshape(-1, hs.shape[-1])
            pad = torch.zeros(base.shape[1] - r.shape[0], r.shape[1], device=r.device, dtype=r.dtype)
            res_rows.append(torch.cat([r, pad], 0))
        out = out + torch.stack(res_rows, 0)
        return out * pooler.root_hidden_size, mask  # same scale, same fp32 return as stock


class TrainableProjector(torch.nn.Module):
    """Trainable stand-in for `model.model.embed_vision` (CLAUDE.md rule 1 amendment, 2026-11-06).

    Holds an fp32 master copy of `embedding_projection.weight` but computes exactly like stock
    (scale-free RMSNorm, then a bf16 matmul), so at init it is bit-identical to the original.
    `swap(model, which)` switches between it and the frozen original (used by the teacher).
    """

    def __init__(self, orig):
        super().__init__()
        self.norm = orig.embedding_pre_projection_norm  # no parameters (with_scale=False)
        self.weight = torch.nn.Parameter(orig.embedding_projection.weight.detach().float().clone())
        self.orig = [orig]  # list: keep the frozen original out of this module's parameters

    def forward(self, inputs_embeds):
        x = self.norm(inputs_embeds)
        return torch.nn.functional.linear(x, self.weight.to(x.dtype))

    def swap(self, model, which: str):
        model.model.embed_vision = self if which == "trainable" else self.orig[0]


class EncoderCache:
    """Reuse one ViT encoder output across forward passes (teacher k=3, student k=6)."""

    def __init__(self, model):
        self.enc = model.model.vision_tower.encoder
        self._orig = self.enc.forward
        self.out = None
        self.mode = "off"  # "off" | "store" | "reuse"
        self.enc.forward = self._forward

    def _forward(self, *a, **kw):
        if self.mode == "reuse" and self.out is not None:
            return self.out
        out = self._orig(*a, **kw)
        if self.mode == "store":
            self.out = out
        return out

    def remove(self):
        self.enc.forward = self._orig
