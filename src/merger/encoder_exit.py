"""Early exit of the frozen Gemma 4 vision encoder with a small trained adapter (2026-11-17).

What follows the last ViT layer in the stock path (transformers 5.15.0, models/gemma4/modeling_gemma4.py,
recorded in notes/gemma4_internals.md): `Gemma4VisionEncoder.forward` ends with the layer loop and
returns `last_hidden_state` with NO final norm (L1052-1062); `Gemma4VisionModel.forward` then calls
the pooler (masked_fill of padding, 3x3 average by position, x sqrt(768) in fp32; L624-688), strips
padding, `standardize` is off for E4B, casts back (L2035-2061); `embed_vision` = scale-free RMSNorm
-> Linear(768, 2560) (L2079-2090). So "layer-k output fed into whatever follows layer 16" = the
layer-k hidden states straight into the pooler.

Conventions here:
  h[n]       hidden states after the first n encoder layers (layers 0..n-1); h[16] = stock.
  exit_k     h[k] -> pooler.                                   k layers
  skip_k     layers 0..k-3, then layers 14 and 15 -> pooler.    k layers (k-2 + 2)
  adapter    A(x) = x + rms(x) * branch(x / rms(x)), last layer zero-initialised, so A(x) == x at
             step 0 (bitwise: x.float() + rms * 0). Runs on the un-pooled patch grid [Hp, Wp, 768].
The encoder is run through its own `forward` with `encoder.layers` swapped for the wanted layer
list (mask and 2-D RoPE are computed by the stock code); chaining segments is the same sequence of
ops as one call (checked bitwise in scripts/56 --mode selftest).
"""

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from merger.refiner import ConvRefiner, Refiner, sincos_2d

N_LAYERS = 16


class Encoder:
    """Run arbitrary layer lists of the frozen vision encoder on valid (trimmed) patches."""

    def __init__(self, vt: nn.Module) -> None:
        self.vt, self.full = vt, vt.encoder.layers
        assert len(self.full) == N_LAYERS == vt.config.num_hidden_layers

    @contextlib.contextmanager
    def _layers(self, idx):
        enc = self.vt.encoder
        enc.layers = nn.ModuleList([self.full[i] for i in idx])
        try:
            yield
        finally:
            enc.layers = self.full

    def embed(self, pv: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Patch embedding of pixel patches pv [1, N, 768] at positions pos [1, N, 2] -> (x, padding mask)."""
        pad = torch.zeros(pos.shape[:2], dtype=torch.bool, device=pv.device)
        return self.vt.patch_embedder(pv, pos, pad), pad

    def run(self, x: torch.Tensor, pad: torch.Tensor, pos: torch.Tensor, idx) -> torch.Tensor:
        """Run the encoder layers with indices `idx` (in that order) on hidden states x; empty idx -> x."""
        if len(idx) == 0:
            return x
        with self._layers(list(idx)):
            return self.vt.encoder(inputs_embeds=x, attention_mask=~pad, pixel_position_ids=pos).last_hidden_state

    def plan(self, pv: torch.Tensor, pos: torch.Tensor, layers: list[int]) -> torch.Tensor:
        """One arm: patch embedding then the given layer list -> [1, N, 768]."""
        x, pad = self.embed(pv, pos)
        return self.run(x, pad, pos, layers)

    def depths(
        self, pv: torch.Tensor, pos: torch.Tensor, depths: list[int]
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
        """h[n] for every n in `depths` (sorted, last <= 16), computed by chaining segments."""
        x, pad = self.embed(pv, pos)
        out, cur = {}, 0
        for n in sorted(depths):
            x = self.run(x, pad, pos, range(cur, n))
            out[n], cur = x, n
        return out, pad


def exit_layers(k: int) -> list[int]:
    """Layer list of exit_k: layers 0..k-1."""
    return list(range(k))


def skip_layers(k: int) -> list[int]:
    """Layer list of skip_k: layers 0..k-3, then the last two layers 14 and 15."""
    return list(range(k - 2)) + [14, 15]


def pool3(hs: torch.Tensor, Wp: int, Hp: int, root: float) -> torch.Tensor:
    """[1, Hp*Wp, 768] patch features (any float dtype) -> [1, Hp/3*Wp/3, 768] bf16, as the stock
    pooler on unpadded patches (3x3 mean in fp32, x sqrt(768)), as scripts/52 encode_pool3."""
    return (hs.float().reshape(1, Hp // 3, 3, Wp // 3, 3, -1).mean((2, 4)).reshape(1, -1, hs.shape[-1]) * root).to(
        torch.bfloat16
    )


class AttnAdapter(Refiner):
    """One pre-norm Transformer block over the full patch grid (GLOBAL attention, flash SDPA),
    fixed 2-D sine/cosine positions, zero-initialised output layer. d = 336, 6 heads (head dim 56)."""

    def __init__(self, dim: int = 768, d: int = 336, heads: int = 6) -> None:
        super().__init__()
        self.d, self.h = d, heads
        self.fc = nn.Linear(dim, d)
        self.n1, self.qkv, self.proj = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n2, self.mlp = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.w_o = nn.Linear(d, dim)
        nn.init.zeros_(self.w_o.weight)
        nn.init.zeros_(self.w_o.bias)

    def branch(self, x: torch.Tensor) -> torch.Tensor:
        """Global self-attention residual over the [Hp, Wp] patch grid."""
        Hp, Wp, _ = x.shape
        N = Hp * Wp
        y = (self.fc(x) + sincos_2d(Hp, Wp, self.d, x.device)).reshape(1, N, self.d)
        q, k, v = self.qkv(self.n1(y)).view(1, N, 3, self.h, self.d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)
        y = y + self.proj(a.transpose(1, 2).reshape(1, N, self.d))
        y = y + self.mlp(self.n2(y))
        return self.w_o(y).reshape(Hp, Wp, -1)


ADAPTERS = {
    "cnn": lambda: ConvRefiner(r=320),  # 1,414,528 parameters (the CNN refiner of refiner run 1, on patches)
    "tr": lambda: AttnAdapter(),  # 1,424,064
}


def build_adapter(name: str) -> nn.Module:
    """A freshly initialised adapter of arm `name` ("cnn" or "tr")."""
    return ADAPTERS[name]()


def apply_adapter(m: nn.Module, hs: torch.Tensor, Wp: int, Hp: int) -> torch.Tensor:
    """hs [1, Hp*Wp, 768] -> [1, Hp*Wp, 768] fp32 (bf16 autocast inside, as in training)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = m(hs[0].reshape(Hp, Wp, -1))
    return y.float().reshape(1, Hp * Wp, -1)


def feat_loss(p: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Per-patch regression loss: MSE on target-RMS-normalised vectors + (1 - cosine). p, y [N, 768]."""
    p, y = p.float(), y.float()
    r = y.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    mse = ((p - y) / r).pow(2).mean(-1)
    cos = F.cosine_similarity(p, y, dim=-1)
    return (mse + 1 - cos).mean(), float(mse.mean()), float(cos.mean())


def pooled_cos(p: torch.Tensor, y: torch.Tensor, Wp: int, Hp: int) -> float:
    """Mean cosine of the 3x3-pooled vectors (what reaches the LLM: embed_vision's scale-free
    RMSNorm keeps only the direction)."""
    a = p.float().reshape(Hp // 3, 3, Wp // 3, 3, -1).mean((1, 3)).reshape(-1, p.shape[-1])
    b = y.float().reshape(Hp // 3, 3, Wp // 3, 3, -1).mean((1, 3)).reshape(-1, y.shape[-1])
    return float(F.cosine_similarity(a, b, dim=-1).mean())
