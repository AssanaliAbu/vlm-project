"""Diagnostic 4 (not a result): failing case DocVQA j=290 B=280, cache split at the stock prompt end.
Per decoder layer, last-position attention output under sdpa vs eager on the continuation chunk; at the first
diverging layer, re-run torch SDPA on the captured q/k/v/mask with contiguous copies and with the math backend."""
import sys, os, json
CODE = sys.argv[1]
src = open(os.path.join(CODE, "scripts/72_paper_p4.py")).read()
src = src[:src.index("# ======================================================================================= selftest")]
sys.argv = [os.path.join(CODE, "scripts/72_paper_p4.py"), "--mode", "selftest", "--out", "/workspace/dbg_p4", "--threads", "2"]
g = {"__file__": sys.argv[0], "__name__": "dbg"}
exec(compile(src, sys.argv[0], "exec"), g)
torch, model, inj, lm, TRIGGER = g["torch"], g["model"], g["inj"], g["lm"], g["TRIGGER"]
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
TI = __import__("transformers.integrations.sdpa_attention", fromlist=["x"])
for ds in ("DocVQA",):
    for j, ex in g["val_stream"](ds):
        if j == 290: break
x = g["Q"](ex["image"].convert("RGB"), ex["question"])
B = 280
page, pw, ph = x.page(B)
_, _, band, ti = g["step1"](x, B)
S = x.band(*band)
sfx = g["cont_inputs"](x.q, S.shape[0])


def fwd(ids, tt, feats, cache=None, uc=False):
    kw = {"input_ids": ids, "mm_token_type_ids": tt, "pixel_values": TRIGGER[0], "image_position_ids": TRIGGER[1]}
    inj.feats = [feats]
    try:
        with torch.no_grad():
            return model(**kw, past_key_values=cache, use_cache=uc or cache is not None, logits_to_keep=1)
    finally:
        inj.feats = None


CAP = {}
orig = TI.sdpa_attention_forward


def run(impl):
    model.set_attn_implementation(impl)
    outs = {}
    hs = [lm.layers[i].self_attn.register_forward_hook(lambda m, a, o, i=i: outs.__setitem__(i, o[0][0, -1].float().clone())) for i in range(len(lm.layers))]
    c = fwd(ti["input_ids"], ti["mm_token_type_ids"], page, uc=True)
    lg = fwd(sfx["input_ids"], sfx["mm_token_type_ids"], S, cache=c.past_key_values).logits[0, -1]
    for h in hs: h.remove()
    return outs, lg


def cap_sdpa(module, query, key, value, attention_mask, **kw):
    CAP.__setitem__(module.layer_idx, (query.clone(), key.clone(), value.clone(), None if attention_mask is None else attention_mask.clone(), kw.get("scaling"), module.num_key_value_groups))
    return orig(module, query, key, value, attention_mask, **kw)


oe, le = run("eager")
TI.sdpa_attention_forward = cap_sdpa
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
ALL_ATTENTION_FUNCTIONS["sdpa"] = cap_sdpa
CAP.clear()
os_, ls = run("sdpa")
print("final logits maxdiff sdpa vs eager", float((ls.float() - le.float()).abs().max()), int(ls.argmax()), int(le.argmax()), flush=True)
first = None
for i in range(len(lm.layers)):
    d = float((os_[i] - oe[i]).abs().max())
    print(f"layer {i} {lm.config.layer_types[i]} attn-out last-pos maxdiff {d:.4f}", flush=True)
    if first is None and d > 0.5: first = i
print("first diverging layer", first, flush=True)
for li in sorted({first, 0, 4} - {None}):
    if li not in CAP: print("no capture for", li); continue
    q, k, v, m, sc, ng = CAP[li]
    print(json.dumps({"layer": li, "q": [list(q.shape), q.stride(), q.is_contiguous()], "k": [list(k.shape), k.stride(), k.is_contiguous()],
                      "mask": None if m is None else [list(m.shape), str(m.dtype), m.stride(), int(m.sum()) if m.dtype == torch.bool else None]}), flush=True)
    from transformers.models.gemma4.modeling_gemma4 import repeat_kv; kr, vr = repeat_kv(k, ng), repeat_kv(v, ng)
    ref = torch.softmax((q.float() @ kr.float().transpose(-1, -2)) * sc + (torch.where(m, 0.0, float("-inf")) if m.dtype == torch.bool else m.float()), -1) @ vr.float()
    for name, fn in (("default", lambda: F.scaled_dot_product_attention(q, kr, vr, attn_mask=m, scale=sc)),
                     ("contig", lambda: F.scaled_dot_product_attention(q.contiguous(), kr.contiguous(), vr.contiguous(), attn_mask=m.contiguous(), scale=sc)),
                     ("efficient", lambda: (sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]).__enter__(), F.scaled_dot_product_attention(q, kr, vr, attn_mask=m, scale=sc))[1]),
                     ("math", lambda: (sdpa_kernel([SDPBackend.MATH]).__enter__(), F.scaled_dot_product_attention(q, kr, vr, attn_mask=m, scale=sc))[1])):
        try:
            o = fn()
            dd = (o.float() - ref).abs()
            print(json.dumps({"layer": li, "variant": name, "maxdiff": float(dd.max()), "rows_bad": int((dd.amax((0, 1, 3)) > 0.1).sum()),
                              "bad_rows_idx_first": (dd.amax((0, 1, 3)) > 0.1).nonzero().flatten()[:10].tolist()}), flush=True)
        except Exception as e:
            print(name, "error", e, flush=True)
os._exit(0)
