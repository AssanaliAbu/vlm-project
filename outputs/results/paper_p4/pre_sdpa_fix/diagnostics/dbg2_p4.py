"""Diagnostic 2 (not a result): cache continuation vs single forward, plain path (no layer skip), for
several split points of the same full c1 sequence, sdpa and eager. Usage: python dbg2_p4.py CODE_DIR MODEL"""
import sys, os, copy, json
CODE, MODEL = sys.argv[1], sys.argv[2]
src = open(os.path.join(CODE, "scripts/72_paper_p4.py")).read()
src = src[:src.index("# ======================================================================================= selftest")]
sys.argv = [os.path.join(CODE, "scripts/72_paper_p4.py"), "--mode", "selftest", "--out", "/workspace/dbg_p4", "--threads", "2", "--model", MODEL]
g = {"__file__": sys.argv[0], "__name__": "dbg"}
exec(compile(src, sys.argv[0], "exec"), g)
torch, model, inj, dev = g["torch"], g["model"], g["inj"], g["dev"]
img_tok, TRIGGER = g["img_tok"], g["TRIGGER"]
CASES = [("DocVQA", 290, 280), ("DocVQA", 230, 280), ("InfographicVQA", 75, 280), ("DocVQA", 0, 280)]


@torch.no_grad()
def fwd(ids, tt, feats, cache=None, uc=False):
    kw = {"input_ids": ids, "mm_token_type_ids": tt}
    if feats is not None and feats.shape[0] > 0:
        kw["pixel_values"], kw["image_position_ids"] = TRIGGER
        inj.feats = [feats]
    try:
        return model(**kw, past_key_values=cache, use_cache=uc or cache is not None, logits_to_keep=1)
    finally:
        inj.feats = None


want = {}
for ds, j, B in CASES:
    want.setdefault((ds, j), []).append(B)
for impl in ("sdpa", "eager"):
    model.set_attn_implementation(impl)
    for ds in g["SETS"]:
        for j, ex in g["val_stream"](ds):
            if (ds, j) not in want: continue
            if j > max(jj for d, jj in want if d == ds): break
            x = g["Q"](ex["image"].convert("RGB"), ex["question"])
            for B in want[(ds, j)]:
                page, pw, ph = x.page(B)
                _, _, band, ti = g["step1"](x, B)
                S = x.band(*band)
                sfx = g["cont_inputs"](x.q, S.shape[0])
                ids = torch.cat([ti["input_ids"], sfx["input_ids"]], 1)
                tt = torch.cat([ti["mm_token_type_ids"], sfx["mm_token_type_ids"]], 1)
                feats = torch.cat([page, S], 0)
                N, P = ids.shape[1], ti["input_ids"].shape[1]
                ref = fwd(ids, tt, feats).logits[0, -1]
                isimg = (ids[0] == img_tok).cpu()
                res = {}
                for s in sorted({P, P - 40, P + 10, 100, N - 1, N - 30, 450, 511, 512, 520}):
                    if not 0 < s < N: continue
                    nf = int(isimg[:s].sum())
                    c = fwd(ids[:, :s], tt[:, :s], feats[:nf], uc=True)
                    cache = c.past_key_values
                    lz = fwd(ids[:, s:], tt[:, s:], feats[nf:], cache=cache).logits[0, -1]
                    res[s] = [round(float((lz.float() - ref.float()).abs().max()), 3), int(lz.argmax()) == int(ref.argmax())]
                print(json.dumps({"impl": impl, "model": MODEL, "ds": ds, "j": j, "B": B, "N": N, "P": P, "split_maxdiff_sameTok": res}), flush=True)
os._exit(0)
