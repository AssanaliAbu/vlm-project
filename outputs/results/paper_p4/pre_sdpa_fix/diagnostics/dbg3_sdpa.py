"""Diagnostic 3 (not a result): torch SDPA with a boolean causal(+sliding) mask, q shorter than kv
(chunk continuing a cache), bf16, vs fp32 math reference. Shapes as Gemma 4 E2B / E4B.
Usage: python dbg3_sdpa.py"""
import json, torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
dev = "cuda"
torch.manual_seed(0)
print(torch.__version__, torch.cuda.get_device_name(0), flush=True)


def run(H, Hkv, D, Q, K, window=None, backend=None, gqa=False):
    q = torch.randn(1, H, Q, D, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, Hkv, K, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, Hkv, K, D, device=dev, dtype=torch.bfloat16)
    qi = torch.arange(K - Q, K, device=dev)[:, None]
    ki = torch.arange(K, device=dev)[None]
    m = ki <= qi
    if window: m &= (qi - ki) < window
    m = m[None, None]
    kr, vr = (k.repeat_interleave(H // Hkv, 1), v.repeat_interleave(H // Hkv, 1)) if not gqa else (k, v)
    ref = torch.softmax((q.float() @ k.float().repeat_interleave(H // Hkv, 1).transpose(-1, -2)) * 1.0 + torch.where(m, 0.0, float("-inf")), -1) @ v.float().repeat_interleave(H // Hkv, 1)
    kw = {"enable_gqa": True} if gqa else {}
    if backend is None:
        o = F.scaled_dot_product_attention(q, kr, vr, attn_mask=m, scale=1.0, **kw)
    else:
        with sdpa_kernel([backend]):
            o = F.scaled_dot_product_attention(q, kr, vr, attn_mask=m, scale=1.0, **kw)
    return float((o.float() - ref).abs().max())


out = []
for name, H, Hkv, D in (("E2B_full", 8, 1, 512), ("E2B_slide", 8, 1, 256), ("E4B_full", 8, 2, 512), ("E4B_slide", 8, 2, 256)):
    for Q in (247, 255, 256, 257, 258, 273, 279, 288, 289, 290, 297, 321, 334):
        K = 284 + Q
        r = {"layer": name, "Q": Q, "K": K, "default": run(H, Hkv, D, Q, K, 512 if "slide" in name else None)}
        for b in (SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH, SDPBackend.CUDNN_ATTENTION):
            try:
                r[b.name] = run(H, Hkv, D, Q, K, 512 if "slide" in name else None, b)
            except Exception as e:
                r[b.name] = f"n/a ({type(e).__name__})"
        print(json.dumps(r), flush=True)
