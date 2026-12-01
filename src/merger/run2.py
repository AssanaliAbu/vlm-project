"""Helpers for refiner run 2 (2026-11-16): patch capture and a suffix-only pass of the KV-shared layers.

PatchCapture
    A forward pre-hook on `vision_tower.pooler` keeps the pooler's input (the ViT encoder output,
    padded, with positions). `grid(w, h)` returns the valid patches as P [3h, 3w, 768] in grid
    order (row-major check from `patch_gemma._grid_from_positions`). Gemma's pooler averages each
    3x3 window of P and scales by sqrt(768), so mean3x3(P) * sqrt(768) must reproduce the pooled
    tokens T to bf16 tolerance; `check(P, T)` measures that. No second ViT pass is run.

SuffixLayers
    Gemma 4 E4B's layers 24..41 share the keys/values of layers 22/23 (notes/gemma4_internals.md,
    `src/merger/prefill.py`): a position's output there depends only on its own hidden state and
    the shared keys/values. Training reads logits at the last K = L + 1 positions only (teacher-
    forced answer tokens), so `with sfx(K):` runs layers 24..41 on those K positions only; the
    other positions' outputs above layer 23 are never read. Same maths as the full forward
    (gradients reach the image tokens through layers 0..23 and the shared keys/values); checked
    against the full forward on the first training sample (logits, bf16 tolerance).
    `prefill.FastPrefill` is the K = 1 case used at evaluation time (generation).
"""

import contextlib

import torch

from .patch_gemma import _grid_from_positions


class PatchCapture:
    """Keeps the input of `vt.pooler` (the un-pooled ViT output) from the last forward pass; see the module docstring."""

    def __init__(self, vt: torch.nn.Module) -> None:
        self.pooler, self.last = vt.pooler, None
        self.root = float(vt.pooler.root_hidden_size)
        self.handle = vt.pooler.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, mod, args, kwargs):
        names = ("hidden_states", "pixel_position_ids", "padding_positions")
        vals = list(args) + [kwargs.get(n) for n in names[len(args) :]]
        self.last = tuple(v.detach() if torch.is_tensor(v) else v for v in vals[:3])

    def grid(self, w: int, h: int) -> torch.Tensor:
        """Valid patches of the last captured image as P [3h, 3w, 768] in grid order (token grid w x h)."""
        hs, pos, pad = self.last
        assert hs.shape[0] == 1, "one image per call expected"
        P, H, W = _grid_from_positions(hs[0], pos[0], ~pad[0])
        assert (H, W) == (3 * h, 3 * w), f"patch grid {W}x{H} != 3 x token grid {w}x{h}"
        return P

    def check(self, P: torch.Tensor, T: torch.Tensor) -> tuple[float, float]:
        """P [3h, 3w, 768], T [h, w, 768]: max per-token relative L2 error and min cosine of the reconstruction."""
        h, w = T.shape[:2]
        rec = P.float().reshape(h, 3, w, 3, -1).mean((1, 3)) * self.root
        t = T.float()
        rel = ((rec - t).norm(dim=-1) / t.norm(dim=-1).clamp_min(1e-6)).max().item()
        cos = (
            torch.nn.functional.cosine_similarity(rec.reshape(-1, rec.shape[-1]), t.reshape(-1, t.shape[-1]), dim=-1)
            .min()
            .item()
        )
        return rel, cos


class _LastK(torch.nn.Module):
    """Runs a KV-shared decoder layer on the last `owner.k` positions only."""

    def __init__(self, layer, owner):
        super().__init__()
        self.layer, self.owner = layer, owner

    def forward(
        self,
        hidden_states,
        per_layer_input=None,
        shared_kv_states=None,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        **kw,
    ):
        K = self.owner.k
        cos, sin = position_embeddings
        N = cos.shape[1]
        if attention_mask is None:  # sdpa left the mask implicit (pure causal): give the K queries their causal rows
            att = self.layer.self_attn
            win = getattr(att, "sliding_window", None)
            assert not (getattr(att, "is_sliding", False) and win is not None and N > win), (
                "implicit mask beyond the sliding window"
            )
            q = torch.arange(N - K, N, device=cos.device)[:, None]
            mask = (torch.arange(N, device=cos.device)[None, :] <= q)[None, None]
        else:
            assert torch.is_tensor(attention_mask) and attention_mask.shape[-1] == N, type(attention_mask)
            mask = attention_mask[..., -K:, :]
        return self.layer(
            hidden_states[:, -K:],
            None if per_layer_input is None else per_layer_input[:, -K:],
            shared_kv_states=shared_kv_states,
            position_embeddings=(cos[:, -K:], sin[:, -K:]),
            attention_mask=mask,
            position_ids=None if position_ids is None else position_ids[:, -K:],
            past_key_values=past_key_values,
            **kw,
        )


class SuffixLayers:
    """`with sfx(K):` the KV-shared decoder layers of `lm` run on the last K positions only (module docstring)."""

    def __init__(self, lm: torch.nn.Module) -> None:
        cfg = lm.config
        self.lm, self.n = lm, len(lm.layers)
        self.first = cfg.num_hidden_layers - getattr(cfg, "num_kv_shared_layers", 0)
        assert 0 < self.first < self.n
        self.orig = list(lm.layers)
        assert all(self.orig[i].self_attn.is_kv_shared_layer == (i >= self.first) for i in range(self.n))
        self.wrapped = {i: _LastK(self.orig[i], self) for i in range(self.first, self.n)}
        self.k = None

    @contextlib.contextmanager
    def __call__(self, k: int):
        self.k = int(k)
        try:
            for i in range(self.first, self.n):
                self.lm.layers[i] = self.wrapped[i]
            yield self
        finally:
            for i in range(self.first, self.n):
                self.lm.layers[i] = self.orig[i]
            self.k = None
