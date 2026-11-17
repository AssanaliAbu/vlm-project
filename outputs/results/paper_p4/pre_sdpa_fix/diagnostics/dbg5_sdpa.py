"""Diagnostic 5 (not a result): torch SDPA, strides as in transformers 5.15 Gemma 4 (query = [B,Q,H,D].transpose(1,2),
K/V = repeat_kv of n_kv heads (stride-0 head dim when n_kv = 1)), explicit bool mask (causal lower-right + sliding 512).
Reports the last-row error of the default call vs contiguous inputs, against an fp32 reference, over Q (and K = Q + past)."""
import json, torch
import torch.nn.functional as F
from transformers.models.gemma4.modeling_gemma4 import repeat_kv
dev = "cuda"
torch.manual_seed(0)


def case(nkv, D, Q, past, window):
    K = Q + past
    q = torch.randn(1, Q, 8, D, device=dev, dtype=torch.bfloat16).transpose(1, 2)
    k = torch.randn(1, nkv, K, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, nkv, K, D, device=dev, dtype=torch.bfloat16)
    kr, vr = repeat_kv(k, 8 // nkv), repeat_kv(v, 8 // nkv)
    qi = torch.arange(past, K, device=dev)[:, None]; ki = torch.arange(K, device=dev)[None]
    m = (ki <= qi)
    if window: m &= (qi - ki) < window
    m = m[None, None]
    ref = (torch.softmax(q[:, :, -1:].float() @ kr.float().transpose(-1, -2) / 16 + torch.where(m[..., -1:, :], 0.0, float("-inf")), -1) @ vr.float())
    o = F.scaled_dot_product_attention(q, kr, vr, attn_mask=m, scale=1 / 16)[:, :, -1:]
    oc = F.scaled_dot_product_attention(q.contiguous(), kr.contiguous(), vr.contiguous(), attn_mask=m, scale=1 / 16)[:, :, -1:]
    oq = F.scaled_dot_product_attention(q.contiguous(), kr, vr, attn_mask=m, scale=1 / 16)[:, :, -1:]
    return float((o.float() - ref).abs().max()), float((oc.float() - ref).abs().max()), float((oq.float() - ref).abs().max()), list(kr.stride())


for nkv in (1, 2):
    for D, window in ((256, 512), (512, None)):
        for past in (0, 284):
            bad, badc, badq = [], 0, 0
            for Q in range(200, 1300) if past == 0 else range(200, 700):
                if past == 0 and window and Q < 512: continue          # square prefill below the window: transformers passes no mask
                e, ec, eq, st = case(nkv, D, Q, past, window)
                if e > 0.1: bad.append(Q)
                badc += ec > 0.1; badq += eq > 0.1
            print(json.dumps({"n_kv": nkv, "head_dim": D, "window": window, "past": past, "k_stride": st, "n_bad_default": len(bad),
                              "bad_Q_first": bad[:25], "bad_Q_mod32": sorted({b % 32 for b in bad}), "bad_Q_mod64": sorted({b % 64 for b in bad})[:10],
                              "n_bad_all_contiguous": badc, "n_bad_q_contiguous_only": badq}), flush=True)
