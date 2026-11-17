"""Diagnostic (not a result): where does the E2B cached c1 zoom differ from the single no-cache forward?
Runs scripts/72's setup (exec up to the selftest block), then for given (ds, j, B) compares last logits of:
  ref   plain, no cache, full sequence
  pc    plain, step-1 cache (plain prefill), continuation plain
  fc    fast step-1 cache (as deployed), continuation plain
  ff    fast step-1 cache, continuation fast (as deployed)
  fnc   fast, no cache, full sequence
Usage: python dbg_p4.py CODE_DIR"""
import sys, os, copy, json
CODE = sys.argv[1]
src = open(os.path.join(CODE, "scripts/72_paper_p4.py")).read()
src = src[:src.index("# ======================================================================================= selftest")]
sys.argv = [os.path.join(CODE, "scripts/72_paper_p4.py"), "--mode", "selftest", "--out", "/workspace/dbg_p4", "--threads", "2"]
g = {"__file__": sys.argv[0], "__name__": "dbg"}
exec(compile(src, sys.argv[0], "exec"), g)
torch = g["torch"]
CASES = [("DocVQA", 290, 280), ("DocVQA", 230, 280), ("InfographicVQA", 75, 280), ("DocVQA", 290, 560), ("DocVQA", 0, 280)]
want = {}
for ds, j, B in CASES:
    want.setdefault((ds, j), []).append(B)
for ds in g["SETS"]:
    for j, ex in g["val_stream"](ds):
        if (ds, j) not in want: continue
        x = g["Q"](ex["image"].convert("RGB"), ex["question"])
        for B in want[(ds, j)]:
            page, pw, ph = x.page(B)
            cache, lg, band, ti = g["step1"](x, B)                  # fast, cached (deployed)
            S = x.band(*band)
            sfx = g["cont_inputs"](x.q, S.shape[0])
            full = {k: torch.cat([ti[k], sfx[k]], 1) for k in ("input_ids", "mm_token_type_ids")}
            feats = torch.cat([page, S], 0)
            ch = g["chunk"]
            ref = ch(full, feats).logits[0, -1]
            fnc = ch(full, feats, mode="fast").logits[0, -1]
            stock_ti = {k: ti[k] for k in ("input_ids", "mm_token_type_ids")}
            pcache = ch(stock_ti, page, use_cache=True).past_key_values
            pc = ch(sfx, S, cache=copy.deepcopy(pcache), use_cache=True).logits[0, -1]
            pf = ch(sfx, S, cache=copy.deepcopy(pcache), use_cache=True, mode="fast").logits[0, -1]
            fc = ch(sfx, S, cache=copy.deepcopy(cache), use_cache=True).logits[0, -1]
            ff = ch(sfx, S, cache=copy.deepcopy(cache), use_cache=True, mode="fast").logits[0, -1]
            md = lambda a: round(float((a.float() - ref.float()).abs().max()), 3)
            out = {"ds": ds, "j": j, "B": B, "prefix_len": int(ti["input_ids"].shape[1]), "suffix_len": int(sfx["input_ids"].shape[1]),
                   "band": band, "ref_tok": int(ref.argmax()),
                   **{k: [md(v), int(v.argmax())] for k, v in (("fnc", fnc), ("pc_plaincache_plaincont", pc), ("pf_plaincache_fastcont", pf),
                                                              ("fc_fastcache_plaincont", fc), ("ff_deployed", ff))}}
            # cache contents: fast vs plain prefill caches, per layer
            dl = []
            for li, (a, b) in enumerate(zip(cache.layers, pcache.layers)):
                if getattr(a, "keys", None) is None or getattr(b, "keys", None) is None or a.keys is None or b.keys is None: continue
                if a.keys.shape != b.keys.shape: dl.append((li, "shape", list(a.keys.shape), list(b.keys.shape))); continue
                d = float((a.keys.float() - b.keys.float()).abs().max())
                if d > 0: dl.append((li, round(d, 3)))
            out["cache_layers_fast_vs_plain_diff"] = dl
            out["cache_types"] = sorted({type(l).__name__ for l in cache.layers})
            print(json.dumps(out), flush=True)
os._exit(0)
