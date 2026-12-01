"""Foveation inside the frozen Gemma 4 vision encoder (2026-11-16 oracle gate, scripts/45).

Patchify at the 1120 budget; run ALL patches through the first L ViT layers; keep the patches of
the selected cells as they are; MERGE every non-selected 2x2 patch block into one token (mean of
the layer-L hidden states); run the remaining 16 - L layers on the mixed set. Nothing is trained.

Facts used (transformers 5.15.0 `models/gemma4/modeling_gemma4.py`, see notes/gemma4_internals.md):
  - the encoder computes the 2-D RoPE tables once from `pixel_position_ids` (L1050) and hands the
    same (cos, sin) and positions to every layer (L1053-1060); the RoPE forward casts positions
    to float (L762, L765) and `apply_multidimensional_rope` reads only `position_ids.shape[-1]`
    (L880), so non-integer positions are accepted;
  - the learned absolute x / y tables are added once, in the patch embedder (L606-621), before
    layer 0, so a merge after layer L >= 1 never touches them (L = 0 averages them with the
    patch embeddings);
  - the mask is a bidirectional mask over valid tokens (L1042); with no padding every token
    sees every token, so the order of the mixed sequence does not matter except for bf16 sums.

Geometry: the input is resized by the processor at max_soft_tokens=280 with pooling_kernel_size=6
(max_patches = 280 * 36 = 10080, the same patch budget as Stock-1120 = 1120 * 9), which rounds both
sides down to multiples of 96 px, so the patch grid (Wp x Hp) divides by 6. A cell = 6 x 6 patches
(cw = Wp / 6 by ch = Hp / 6 cells). A sharp cell gives 2 x 2 final tokens through the stock 3 x 3
pooling (1120 density); a merged cell holds 3 x 3 merged tokens and gives ONE token (their mean)
(280 density). Every final token is scaled by sqrt(768) in fp32 as in the stock pooler (L687).
"""

import torch
from transformers.masking_utils import create_bidirectional_mask


class Fovea:
    """Run the frozen Gemma 4 vision tower `vt` in two parts (prefix on all patches, suffix on a mixed
    sharp / merged set), as described in the module docstring."""

    def __init__(self, vt: torch.nn.Module) -> None:
        self.vt, self.enc = vt, vt.encoder
        self.n_layers = len(self.enc.layers)
        self.scale = vt.pooler.root_hidden_size

    def _run(self, hs, pos, lo, hi):
        if lo >= hi:
            return hs
        mask = create_bidirectional_mask(
            config=self.enc.config,
            inputs_embeds=hs,
            attention_mask=torch.ones(hs.shape[:2], dtype=torch.bool, device=hs.device),
        )
        pe = self.enc.rotary_emb(hs, pos)
        for layer in self.enc.layers[lo:hi]:
            hs = layer(hs, attention_mask=mask, position_embeddings=pe, position_ids=pos)
        return hs

    @torch.no_grad()
    def prefix(self, pv: torch.Tensor, pos: torch.Tensor, L: int) -> torch.Tensor:
        """Patch embedding + layers 0..L-1 on all valid patches. pv [1, N, 768] / pos [1, N, 2] are
        the valid (row-major) patches only. Returns the layer-L hidden states [1, N, 768]."""
        pad = torch.zeros(pos.shape[:2], dtype=torch.bool, device=pos.device)
        emb = self.vt.patch_embedder(pv, pos, pad)
        return self._run(emb, pos, 0, L)

    @torch.no_grad()
    def suffix(
        self,
        hs: torch.Tensor,
        pos: torch.Tensor,
        Wp: int,
        Hp: int,
        L: int,
        keep: torch.Tensor,
        pos_rule: str = "mean",
    ) -> dict:
        """hs: layer-L hidden states [1, Wp*Hp, D] (row-major); keep: bool [ch, cw] sharp cells.
        Returns dict (unscaled hidden states are never returned; all outputs are x sqrt(768), bf16):
          page   [ch*cw, D]  280-density page, raster order of cells (sharp cell = mean of its 36
                             final patches, merged cell = mean of its 9 merged tokens)
          cells  [n_keep, 4, D]  2x2 final tokens of each sharp cell, cells in raster order,
                             within a cell (top-left, top-right, bottom-left, bottom-right)
          fine   [2ch, 2cw, D] or None  the full 1120-density grid (only when every cell is sharp)
          n_mixed  length of the sequence in layers L..15
        """
        D, dev = hs.shape[-1], hs.device
        cw, ch = Wp // 6, Hp // 6
        assert Wp % 6 == 0 and Hp % 6 == 0 and hs.shape[1] == Wp * Hp and keep.shape == (ch, cw)
        keep = keep.to(dev)
        pkeep = keep.repeat_interleave(6, 0).repeat_interleave(6, 1).reshape(-1)  # [Hp*Wp] patch kept
        sidx = pkeep.nonzero().flatten()  # raster order of the patch grid
        g = hs[0].reshape(ch, 3, 2, cw, 3, 2, D)
        merged = g.float().mean((2, 5)).to(hs.dtype).permute(0, 2, 1, 3, 4)  # [ch, cw, 3, 3, D]
        merged = merged[~keep].reshape(-1, D)  # merged cells in raster order
        pf = pos[0].float().reshape(ch, 3, 2, cw, 3, 2, 2)
        mpos = pf.mean((2, 5)) if pos_rule == "mean" else pf[:, :, 0, :, :, 0]  # mean or top-left of the 2x2 block
        mpos = mpos.permute(0, 2, 1, 3, 4)[~keep].reshape(-1, 2)
        n_s, n_m = sidx.numel(), merged.shape[0]
        x = torch.cat([hs[0, sidx], merged], 0)[None]
        if n_m == 0:
            p = pos[:, sidx]  # integer positions, unchanged
        else:
            p = torch.cat([pos[0, sidx].float(), mpos], 0)[None]
            if pos_rule != "mean":
                p = p.long()
        x = self._run(x, p, L, self.n_layers)[0]
        out = {"n_mixed": n_s + n_m}
        # sharp cells: 2x2 tokens from the stock 3x3 pooling of their final patches
        full = torch.zeros(Hp * Wp, D, dtype=torch.float32, device=dev)
        full[sidx] = x[:n_s].float()
        tok = full.reshape(ch, 2, 3, cw, 2, 3, D).mean((2, 5))  # [ch, 2, cw, 2, D]
        cell_tok = tok.permute(0, 2, 1, 3, 4).reshape(ch, cw, 4, D)  # [ch, cw, 4, D]
        page = torch.zeros(ch, cw, D, dtype=torch.float32, device=dev)
        page[keep] = cell_tok[keep].mean(1)
        if n_m:
            page[~keep] = x[n_s:].float().reshape(-1, 9, D).mean(1)
        out["page"] = (page.reshape(-1, D) * self.scale).to(hs.dtype)
        out["cells"] = (cell_tok[keep] * self.scale).to(hs.dtype)
        out["fine"] = (tok.reshape(2 * ch, 2 * cw, D) * self.scale).to(hs.dtype) if bool(keep.all()) else None
        return out


def sharp_tokens(out: dict, keep: torch.Tensor, order: str) -> torch.Tensor:
    """Sharp tokens of `Fovea.suffix` as one sequence. order "cells": cells in raster order, 2x2
    raster inside each cell; order "fine": raster order of the 1120-density grid restricted to the
    sharp cells (for a full-width band of cell rows this is the zoom's band layout, mixed.py)."""
    c = out["cells"]
    if order == "cells" or c.shape[0] == 0:
        return c.reshape(-1, c.shape[-1])
    ch, cw = keep.shape
    D = c.shape[-1]
    grid = torch.zeros(ch, cw, 4, D, dtype=c.dtype, device=c.device)
    grid[keep.to(c.device)] = c
    m = keep.to(c.device)[:, :, None].expand(ch, cw, 4)
    fine = grid.reshape(ch, cw, 2, 2, D).permute(0, 2, 1, 3, 4).reshape(2 * ch, 2 * cw, D)
    fm = m.reshape(ch, cw, 2, 2).permute(0, 2, 1, 3).reshape(2 * ch, 2 * cw)
    return fine[fm]


def topk_cells(score: torch.Tensor, frac: float) -> torch.Tensor:
    """score [ch, cw] -> bool mask of the top round(frac * n) cells (at least 1 if frac > 0)."""
    n = score.numel()
    k = 0 if frac <= 0 else max(1, round(frac * n))
    m = torch.zeros(n, dtype=torch.bool)
    if k:
        m[score.reshape(-1).float().argsort(descending=True)[:k]] = True
    return m.reshape(score.shape)


def random_cells(shape: tuple[int, int], frac: float, gen: torch.Generator) -> torch.Tensor:
    """Bool mask [ch, cw] of round(frac * n) cells (at least 1 if frac > 0) drawn uniformly with `gen`."""
    n = shape[0] * shape[1]
    k = 0 if frac <= 0 else max(1, round(frac * n))
    m = torch.zeros(n, dtype=torch.bool)
    m[torch.randperm(n, generator=gen)[:k]] = True
    return m.reshape(shape)


def band_cells(row_score: torch.Tensor, cw: int, frac: float, start: int | None = None) -> torch.Tensor:
    """Full-width band of round(frac * ch) contiguous cell rows (at least 1): the window with the
    largest summed row score, or the given start row. row_score [ch] -> bool mask [ch, cw]; ties go to
    the topmost window (argmax returns the first maximum)."""
    ch = row_score.numel()
    k = min(ch, max(1, round(frac * ch)))
    if start is None:
        start = int(torch.stack([row_score[i : i + k].sum() for i in range(ch - k + 1)]).argmax())
    m = torch.zeros(ch, cw, dtype=torch.bool)
    m[start : start + k] = True
    return m
