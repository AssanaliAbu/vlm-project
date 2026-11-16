"""Budget-ladder self-distillation refiners (2026-11-14).

A refiner reads the frozen model's own image tokens at a cheap budget (Stock-140 or Stock-280:
the pooled ViT output, [h, w, 768]) and adds a zero-initialised residual. It is taught by the
same frozen model at four times the budget (KL on the answer tokens). It never sees more pixels
than the cheap budget, so its cost is the cheap budget's cost plus the module.

The residual is computed on RMS-normalised tokens and rescaled by each token's RMS, as in
`modules.PostPoolMLP`. `embed_vision` starts with a scale-free RMSNorm, so adding
`rms(T) * g(T / rms(T))` to the already scaled pooler output T is the same as adding the residual
before Gemma's sqrt(768) scale. Every arm ends in a zero-initialised layer: at step 0 the output
is exactly T (CLAUDE.md rule 2).

Arms, matched at about 1.40M parameters:
  mlp   per token, no context (the pilot's `Bwide`, `modules.PostPoolMLPWide`)
  conv  3x3 convolution over the token grid (local context)
  attn  one pre-norm Transformer encoder layer over the token grid (global context),
        fixed 2-D sine/cosine positions
Run 2 (2026-11-16) adds, leaving the three above unchanged:
  convL   the token-only CNN widened to about 5.0M parameters
  pconv   patch-reading CNN (tokens + the un-pooled ViT patches), about 1.42M
  pconvL  the same at about 5.0M
"""
import math

import torch
import torch.nn as nn


def _rms(x, eps=1e-6):
    return x.pow(2).mean(-1, keepdim=True).add(eps).sqrt()


class Refiner(nn.Module):
    def branch(self, x):  # x: [h, w, 768] RMS-normalised -> [h, w, 768]
        raise NotImplementedError

    def forward(self, T):  # T: [h, w, 768] pooled, scaled tokens (any float dtype) -> same shape, fp32
        T = T.float()
        s = _rms(T)
        return T + s * self.branch(T / s)


class MLPRefiner(Refiner):
    def __init__(self, dim=768, hidden=912):
        super().__init__()
        self.fc, self.act, self.w_o = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        nn.init.zeros_(self.w_o.weight); nn.init.zeros_(self.w_o.bias)

    def branch(self, x):
        return self.w_o(self.act(self.fc(x)))


class ConvRefiner(Refiner):
    def __init__(self, dim=768, r=320):
        super().__init__()
        self.fc, self.conv, self.act, self.w_o = nn.Linear(dim, r), nn.Conv2d(r, r, 3, padding=1), nn.GELU(), nn.Linear(r, dim)
        nn.init.zeros_(self.w_o.weight); nn.init.zeros_(self.w_o.bias)

    def branch(self, x):
        y = self.act(self.fc(x))
        y = self.act(self.conv(y.permute(2, 0, 1)[None])[0].permute(1, 2, 0))
        return self.w_o(y)


def sincos_2d(h, w, d, device):
    """[h, w, d] fixed 2-D sine/cosine positions (d divisible by 4)."""
    q = d // 4
    f = torch.exp(-math.log(10000.0) * torch.arange(q, device=device) / q)
    y, x = torch.arange(h, device=device)[:, None] * f, torch.arange(w, device=device)[:, None] * f
    py = torch.cat([y.sin(), y.cos()], -1)[:, None].expand(h, w, 2 * q)
    px = torch.cat([x.sin(), x.cos()], -1)[None].expand(h, w, 2 * q)
    return torch.cat([py, px], -1)


class AttnRefiner(Refiner):
    def __init__(self, dim=768, d=336, heads=8):
        super().__init__()
        self.d = d
        self.fc = nn.Linear(dim, d)
        self.block = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.w_o = nn.Linear(d, dim)
        nn.init.zeros_(self.w_o.weight); nn.init.zeros_(self.w_o.bias)

    def branch(self, x):
        h, w, _ = x.shape
        y = self.fc(x) + sincos_2d(h, w, self.d, x.device)
        return self.w_o(self.block(y.reshape(1, h * w, -1))[0].reshape(h, w, -1))


class PatchConvRefiner(nn.Module):
    """Patch-reading CNN (2026-11-16, run 2). Reads the pooled tokens T [h, w, 768] AND the
    un-pooled ViT patch features P [3h, 3w, 768] that Gemma's pooler averages into T (captured from
    the pooler's input, so no second ViT pass). P and T are each RMS-normalised per vector.
    P -> Linear(768->d) -> Conv2d(d->d, kernel 3, stride 3) gives [h, w, d] (one output per 3x3
    window); + Linear(768->d)(T); GELU; Conv2d 3x3 (d->d); GELU; Linear(d->768, zero-init).
    Output T + rms(T) * branch, so at step 0 it equals T exactly (rule 2).
    d = 224: 1,420,928 parameters (CNN arm: 1,414,528; +0.45%). d = 466: 4,985,104 (pconvL)."""
    needs_patches = True

    def __init__(self, dim=768, d=224):
        super().__init__()
        self.fp, self.down = nn.Linear(dim, d), nn.Conv2d(d, d, 3, stride=3)
        self.ft, self.conv, self.act = nn.Linear(dim, d), nn.Conv2d(d, d, 3, padding=1), nn.GELU()
        self.w_o = nn.Linear(d, dim)
        nn.init.zeros_(self.w_o.weight); nn.init.zeros_(self.w_o.bias)

    def forward(self, T, P):  # T [h, w, 768] pooled, scaled; P [3h, 3w, 768] pooler input -> [h, w, 768] fp32
        T, P = T.float(), P.float()
        s = _rms(T)
        y = self.down(self.fp(P / _rms(P)).permute(2, 0, 1)[None])[0].permute(1, 2, 0)
        y = self.act(y + self.ft(T / s))
        y = self.act(self.conv(y.permute(2, 0, 1)[None])[0].permute(1, 2, 0))
        return T + s * self.w_o(y)


REFINERS = {"mlp": MLPRefiner, "conv": ConvRefiner, "attn": AttnRefiner,
            # run 2 (2026-11-16): capacity check of the token-only CNN, and patch-reading CNNs
            "convL": lambda: ConvRefiner(r=664),          # 4,990,064 parameters
            "pconv": lambda: PatchConvRefiner(d=224),     # 1,420,928
            "pconvL": lambda: PatchConvRefiner(d=466)}    # 4,985,104


def build_refiner(name):
    return REFINERS[name]()


def needs_patches(m):
    return bool(getattr(m, "needs_patches", False))


def apply_refiner(m, grid, P=None):
    """grid [h, w, 768] pooled tokens; P [3h, 3w, 768] pooler input (only patch-reading arms use it)."""
    return m(grid, P) if needs_patches(m) else m(grid)


def parse_arm(spec):
    """"mlp:0" -> (arch, seed, excluded source or None); "mlp:0:-docvqa" leaves one training source out."""
    p = spec.split(":")
    return p[0], int(p[1]), (p[2][1:] if len(p) > 2 else None)
