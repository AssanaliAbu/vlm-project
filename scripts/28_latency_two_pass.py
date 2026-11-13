"""Latency of the two-pass attention selector against Gemma's stock budgets.
Decision rule: notes/decisions.md, "Latency gate" (2026-11-13). Summary: scripts/29_summarize_latency.py.

Method timed: `attn-gen29-band3-before` of scripts/22 (F10): Stock-140 page -> LLM attention of
the last prompt token at layer 29 -> the 3 most attended page rows re-encoded at Stock-560
detail -> answer from [page, sharp rows, question].

Settings (time from pixel tensors to the first generated token, GPU-synchronised; CPU
preprocessing excluded, as in scripts/13_latency.py):
  stock-N/generate  ViT pass + model.generate(max_new_tokens=1): the plain HF path.
  stock-N/fast      ViT pass + one forward with the KV-shared layers (24..41) on the last position
                    only (src/merger/prefill.py). The stock model gets the same shortcut as ours.
  ours/naive        ViT(140) + full 42-layer pass over [page, question] with the read-out
                    + sharp rows through the ViT + generate on [page, sharp rows, question].
  ours/fast         pass 1 stops after layer 29, shared layers on the last position only, in both passes.
  ours/fast-kv      ours/fast, and pass 2 reuses pass 1's keys/values of the page prefix.
Each setting runs at every --batch size; a batch is B copies of the same item (no padding), which
shows the regime where time follows compute instead of per-call overhead.

Self-tests first (B = 1, first --selftest items per dataset; results in selftest.json):
  A  injected stock tokens give the same first token as the untouched model;
  B  the fast path gives the same last-position logits as the full forward;
  C  the cached pass 2 gives the same logits as the uncached one;
  D  the hook read-out picks the same rows as eager attention weights, and as the rows logged by
     the full-validation run (outputs/results/attn_full/preds_full.jsonl), if that file is present;
  E  the first token agrees with the start of the logged prediction.

Usage: python scripts/28_latency_two_pass.py [--n 30] [--batch 1 8] [--out /workspace/results/latency_two_pass]
"""
import argparse, contextlib, json, os, statistics, sys, time

import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.mixed import Injector, batch, fine_list_rows, image_runs, prompt_for, select_rows, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill, Readout, crop_cache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=30, help="items per dataset")
ap.add_argument("--datasets", nargs="+", default=["InfographicVQA", "DocVQA"])
ap.add_argument("--warmup", type=int, default=5, help="items run through every setting before timing")
ap.add_argument("--reps", type=int, default=3, help="repetitions per item and setting; the median is kept")
ap.add_argument("--batch", type=int, nargs="+", default=[1, 8])
ap.add_argument("--selftest", type=int, default=8, help="items per dataset for the self-tests")
ap.add_argument("--layer", type=int, default=29)
ap.add_argument("--rows", type=int, default=3, help="band height in page rows (band3 in F10)")
ap.add_argument("--logged", default=os.path.join(ROOT, "outputs/results/attn_full/preds_full.jsonl"))
ap.add_argument("--logged-setting", default="attn-gen29-band3-before")
ap.add_argument("--out", default="/workspace/results/latency_two_pass")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID, dev, BUDGETS = "google/gemma-4-E4B-it", "cuda", (140, 280, 560)
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()  # default attention
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
inj, fast, ro = Injector(model), FastPrefill(lm), Readout(lm, args.layer)
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
L, FIRST = fast.n, fast.first
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "layers": L, "first_shared_layer": FIRST, "read_layer": args.layer,
        "args": vars(args)}
print(json.dumps(meta), flush=True)


def sync():
    torch.cuda.synchronize(); return time.perf_counter()


def rep(t, B):
    return t if B == 1 else t.repeat(B, *([1] * (t.dim() - 1)))


def proj(x):  # pooled ViT tokens [B, n, 768] -> LLM space [B, n, 2560]
    return core.embed_vision(inputs_embeds=x)


@torch.no_grad()
def vis_full(st, B):
    """Stock vision path (ViT + 3x3 pooling) on B copies -> [B, n, 768]."""
    out = vt(pixel_values=rep(st["pv"], B), pixel_position_ids=rep(st["pos"], B)).last_hidden_state
    return out.reshape(B, -1, out.shape[-1])


@torch.no_grad()
def vis_sparse(p, rows, B):
    """ViT over only the patches of the chosen page rows (mixed.encode_sparse, batched) -> [B, s, 768]."""
    fl, wp = fine_list_rows(rows, p["w"]), 6 * p["w"]
    idx = torch.tensor([(3 * fy + dy) * wp + (3 * fx + dx) for fy, fx in fl for dy in range(3) for dx in range(3)], device=dev)
    pv, pos = rep(p["hi_pv"][:, idx], B), rep(p["hi_pos"][:, idx], B)
    pad = torch.zeros(B, idx.numel(), dtype=torch.bool, device=dev)
    emb = vt.patch_embedder(pv, pos, pad)
    hs = vt.encoder(inputs_embeds=emb, attention_mask=~pad, pixel_position_ids=pos).last_hidden_state
    return (hs.float().reshape(B, len(fl), 9, -1).mean(2) * vt.pooler.root_hidden_size).to(emb.dtype)


@torch.no_grad()
def run_llm(ti, feats, B, st, mode, cache=None, use_cache=False, stop_after=None, head=True):
    """mode: "generate" (returns the first token ids), "full" or "fast" (returns the model output).
    feats: [B, n, 2560] image features in prompt order; st only supplies pixel tensors that
    trigger the merge (the Injector ignores their content)."""
    kw = {k: rep(v, B) for k, v in ti.items()}
    kw["pixel_values"], kw["image_position_ids"] = st["pv"], st["pos"]
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        if mode == "generate":
            return model.generate(**kw, max_new_tokens=1, do_sample=False)[:, -1]
        f = model if head else core
        with (fast(stop_after) if mode == "fast" else contextlib.nullcontext()):
            return f(**kw, past_key_values=cache, use_cache=use_cache)
    finally:
        inj.feats = None


def rows_from(att, p):
    """att: [heads, K] attention of the last prompt token in pass 1 -> page rows (as scripts/22)."""
    s, e = p["span"]
    r = att[:, s:e].mean(0).reshape(p["h"], p["w"]).sum(-1)
    return select_rows((r / r.sum().clamp_min(1e-9)).cpu(), f"band{args.rows}")


def prepare(img, q):
    p = {"stock": {}}
    for N in BUDGETS:
        b = proc(text=[prompt_for(proc, q, ("image", "text"))], images=[[img]], max_soft_tokens=N,
                 pooling_kernel_size=3, return_tensors="pt").to(dev)
        w, h = token_grid(b["image_position_ids"][0], 3)
        ti = with_spans(b, [w * h], img_tok)
        p["stock"][N] = {"b": b, "pv": b["pixel_values"], "pos": b["image_position_ids"], "ti": ti, "n_tok": w * h,
                         "patches": int((b["image_position_ids"][0] != -1).all(-1).sum()), "T": ti["input_ids"].shape[1]}
    s140 = p["stock"][140]
    w, h = token_grid(s140["pos"][0], 3)
    hi = proc.image_processor(images=[img], max_soft_tokens=140, pooling_kernel_size=6, return_tensors="pt").to(dev)
    if token_grid(hi["image_position_ids"][0], 3) != (2 * w, 2 * h):
        return None
    n_rows = min(args.rows, h)
    s = 4 * w * n_rows
    ti2 = with_spans(batch(proc, q, [img, img], ("image", "image", "text")), [w * h, s], img_tok)
    ids1, ids2 = s140["ti"]["input_ids"][0], ti2["input_ids"][0]
    n = min(ids1.numel(), ids2.numel())
    d = (ids1[:n] != ids2[:n]).nonzero().flatten()
    P = int(d[0]) if d.numel() else n          # the two prompts share this prefix (through the blurry page)
    span = image_runs(ids1, img_tok)[0]
    assert span[1] <= P < ids1.numel() and int((ids2[P:] == img_tok).sum()) == s, (span, P, s)
    suffix = {k: (torch.ones_like(v) if k == "attention_mask" else v[:, P:]) for k, v in ti2.items()}
    p.update(w=w, h=h, hi_pv=hi["pixel_values"], hi_pos=hi["image_position_ids"], ti2=ti2, suffix=suffix, P=P,
             span=span, n_rows=n_rows, s=s, T1=ids1.numel(), T2=ids2.numel())
    return p


def t_stock(p, N, mode, B):
    st = p["stock"][N]
    t0 = sync(); T = vis_full(st, B)
    t1 = sync()
    if mode == "generate":
        tok, logits = run_llm(st["ti"], proj(T), B, st, "generate"), None
    else:
        logits = run_llm(st["ti"], proj(T), B, st, mode).logits[:, -1]
        tok = logits.argmax(-1)
    t2 = sync()
    return {"vision": t1 - t0, "llm": t2 - t1, "total": t2 - t0}, tok, logits


def t_ours(p, variant, B, rows=None):
    """variant: naive | full (self-test reference: full forwards, no generate) | fast | fast-kv."""
    st = p["stock"][140]
    t0 = sync(); C = proj(vis_full(st, B))
    t1 = sync()
    ro.on = True
    try:
        if variant in ("naive", "full"):
            out = run_llm(st["ti"], C, B, st, "full", head=False)
        else:
            out = run_llm(st["ti"], C, B, st, "fast", stop_after=args.layer, head=False, use_cache=variant == "fast-kv")
    finally:
        ro.on = False
    picked = rows_from(ro.att[0], p)
    rows = picked if rows is None else rows   # self-tests may force the rows
    t2 = sync(); S = proj(vis_sparse(p, rows, B))
    t3 = sync()
    both, logits = torch.cat([C, S], 1), None
    if variant == "naive":
        tok = run_llm(p["ti2"], both, B, st, "generate")
    else:
        if variant == "fast-kv":
            cache = crop_cache(out.past_key_values, p["T1"] - p["P"])
            logits = run_llm(p["suffix"], S, B, st, "fast", cache=cache, use_cache=True).logits[:, -1]
        else:
            logits = run_llm(p["ti2"], both, B, st, "fast" if variant == "fast" else "full").logits[:, -1]
        tok = logits.argmax(-1)
    t4 = sync()
    return ({"vision": (t1 - t0) + (t3 - t2), "llm": (t2 - t1) + (t4 - t3), "total": t4 - t0, "vis1": t1 - t0,
             "llm1": t2 - t1, "vis2": t3 - t2, "llm2": t4 - t3}, tok, logits, picked)


def eager_rows(p):
    """Reference read-out: eager attention weights of layer `--layer`, as scripts/22 obtained them."""
    st = p["stock"][140]
    cfgs = list({id(c): c for c in (lm.config, model.config.get_text_config(), core.config.get_text_config())}.values())
    prev = [c._attn_implementation for c in cfgs]
    for c in cfgs: c._attn_implementation = "eager"
    try:
        with torch.no_grad():
            f = proj(vis_full(st, 1))
            inj.feats = [f.reshape(-1, f.shape[-1])]
            out = model(**st["ti"], pixel_values=st["pv"], image_position_ids=st["pos"], output_attentions=True)
    finally:
        inj.feats = None
        for c, v in zip(cfgs, prev): c._attn_implementation = v
    return rows_from(out.attentions[args.layer][0, :, -1].float(), p)


# ---------- data ----------
logged = {}
if os.path.exists(args.logged):
    for r in map(json.loads, open(args.logged)):
        if r["setting"] == args.logged_setting:
            logged[(r["ds"], r["qid"])] = r
print(f"logged rows/predictions available for {len(logged)} questions", flush=True)

items, skipped = [], 0
for ds in args.datasets:
    k = 0
    for ex in load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True):
        if k >= args.n: break
        p = prepare(ex["image"].convert("RGB"), ex["question"])
        if p is None:
            skipped += 1; continue
        p.update(ds=ds, qid=str(ex["questionId"]))
        items.append(p); k += 1
print(f"{len(items)} items prepared, {skipped} skipped (grids not aligned)", flush=True)

# ---------- self-tests ----------
assert args.selftest >= 1, "the timing is not trusted without the self-tests"
decode = lambda t: proc.decode([int(t)], skip_special_tokens=True).strip()
st_rows, seen = [], {}
for p in items:
    if seen.get(p["ds"], 0) >= args.selftest: continue
    seen[p["ds"]] = seen.get(p["ds"], 0) + 1
    rec = {"ds": p["ds"], "qid": p["qid"], "stock": {}}
    with torch.no_grad():
        for N in BUDGETS:
            st = p["stock"][N]
            real = model.generate(**st["b"], max_new_tokens=1, do_sample=False)[0, -1]
            _, tok_g, _ = t_stock(p, N, "generate", 1)
            _, tok_full, lg_full = t_stock(p, N, "full", 1)
            _, tok_fast, lg_fast = t_stock(p, N, "fast", 1)
            rec["stock"][N] = {"A_injected_eq_real": int(tok_g[0]) == int(real),
                               "B_fast_eq_full": int(tok_fast[0]) == int(tok_full[0]),
                               "B_max_abs_logit_diff": float((lg_fast.float() - lg_full.float()).abs().max()),
                               "generate_eq_full": int(tok_g[0]) == int(tok_full[0])}
        _, tok_ref, lg_ref, rows_full = t_ours(p, "full", 1)
        _, tok_fast, lg_fast, rows_fast = t_ours(p, "fast", 1, rows=rows_full)
        _, tok_kv, lg_kv, rows_kv = t_ours(p, "fast-kv", 1, rows=rows_full)
        _, tok_nv, _, _ = t_ours(p, "naive", 1, rows=rows_full)
    try:
        rows_eager, err = eager_rows(p), None
    except Exception as ex:  # the reference is optional; the comparison with the logged rows remains
        rows_eager, err = None, f"{type(ex).__name__}: {ex}"[:300]
    lg = logged.get((p["ds"], p["qid"]))
    first = decode(tok_fast[0])
    rec["ours"] = {"B_fast_eq_full": int(tok_fast[0]) == int(tok_ref[0]),
                   "B_max_abs_logit_diff": float((lg_fast.float() - lg_ref.float()).abs().max()),
                   "C_kv_eq_full": int(tok_kv[0]) == int(tok_ref[0]),
                   "C_max_abs_logit_diff": float((lg_kv.float() - lg_ref.float()).abs().max()),
                   "naive_eq_full": int(tok_nv[0]) == int(tok_ref[0]),
                   "D_rows_fast_eq_full": rows_fast == rows_full, "D_rows_kv_eq_full": rows_kv == rows_full,
                   "D_rows_eq_eager": None if rows_eager is None else rows_full == rows_eager, "eager_error": err,
                   "D_rows_eq_logged": None if lg is None else rows_full == lg["rows"],
                   "E_first_token_starts_logged_pred": None if lg is None or not first else lg["pred"].lower().startswith(first.lower()),
                   "rows": rows_full, "rows_eager": rows_eager, "rows_logged": None if lg is None else lg["rows"],
                   "first_token": first, "logged_pred": None if lg is None else lg["pred"]}
    st_rows.append(rec)


def share(vals):
    vals = [v for v in vals if v is not None]
    return None if not vals else sum(bool(v) for v in vals) / len(vals)


o, sk = [r["ours"] for r in st_rows], [r["stock"][N] for r in st_rows for N in BUDGETS]
summary = {"n": len(st_rows),
           "A_injected_eq_real": share(x["A_injected_eq_real"] for x in sk),
           "B_stock_fast_eq_full": share(x["B_fast_eq_full"] for x in sk),
           "B_stock_max_abs_logit_diff": max(x["B_max_abs_logit_diff"] for x in sk),
           "B_ours_fast_eq_full": share(x["B_fast_eq_full"] for x in o),
           "B_ours_max_abs_logit_diff": max(x["B_max_abs_logit_diff"] for x in o),
           "C_kv_eq_full": share(x["C_kv_eq_full"] for x in o),
           "C_max_abs_logit_diff": max(x["C_max_abs_logit_diff"] for x in o),
           "D_rows_fast_eq_full": share(x["D_rows_fast_eq_full"] for x in o),
           "D_rows_eq_eager": share(x["D_rows_eq_eager"] for x in o),
           "D_rows_eq_logged": share(x["D_rows_eq_logged"] for x in o),
           "E_first_token_starts_logged_pred": share(x["E_first_token_starts_logged_pred"] for x in o),
           "eager_errors": sorted({x["eager_error"] for x in o if x["eager_error"]})}
ok = lambda v: v is not None and v >= 0.9
readout_ok = ok(summary["D_rows_eq_eager"]) or ok(summary["D_rows_eq_logged"])
summary["valid"] = {"stock/generate": ok(summary["A_injected_eq_real"]),
                    "stock/fast": ok(summary["A_injected_eq_real"]) and ok(summary["B_stock_fast_eq_full"]),
                    "ours/naive": readout_ok,
                    "ours/fast": readout_ok and ok(summary["B_ours_fast_eq_full"]) and ok(summary["D_rows_fast_eq_full"]),
                    "ours/fast-kv": readout_ok and ok(summary["C_kv_eq_full"]) and ok(summary["D_rows_fast_eq_full"])}
json.dump({"meta": meta, "summary": summary, "items": st_rows}, open(os.path.join(args.out, "selftest.json"), "w"), indent=1)
print("SELFTEST " + json.dumps(summary), flush=True)

# ---------- timing ----------
SETTINGS = [(f"stock-{N}/{m}", ("stock", N, m)) for N in BUDGETS for m in ("generate", "fast")] + \
           [(f"ours/{v}", ("ours", v)) for v in ("naive", "fast", "fast-kv")]


def call(spec, p, B):
    with torch.no_grad():
        return t_stock(p, spec[1], spec[2], B)[0] if spec[0] == "stock" else t_ours(p, spec[1], B)[0]


def proxy(spec, p):
    """Compute proxies: (image tokens in the answering prompt, ViT patches, LLM position-layers)."""
    if spec[0] == "stock":
        st = p["stock"][spec[1]]
        return st["n_tok"], st["patches"], st["T"] * L if spec[2] == "generate" else st["T"] * FIRST + (L - FIRST)
    st, T1, T2 = p["stock"][140], p["T1"], p["T2"]
    read = args.layer + 1 - FIRST
    pl = {"naive": (T1 + T2) * L, "fast": T1 * FIRST + read + T2 * FIRST + (L - FIRST),
          "fast-kv": T1 * FIRST + read + (T2 - p["P"]) * FIRST + (L - FIRST)}[spec[1]]
    return st["n_tok"] + p["s"], st["patches"] + 36 * p["w"] * p["n_rows"], pl


fout = open(os.path.join(args.out, "raw.jsonl"), "w")
fout.write(json.dumps({"meta": meta}) + "\n")
for B in args.batch:
    t_start = time.time()
    for p in items[:args.warmup]:
        for name, spec in SETTINGS: call(spec, p, B)
    for i, p in enumerate(items):
        for name, spec in SETTINGS:
            runs = [call(spec, p, B) for _ in range(args.reps)]
            ms = {k: statistics.median(r[k] for r in runs) * 1000 for k in runs[0]}
            n_tok, patches, pl = proxy(spec, p)
            fout.write(json.dumps({"ds": p["ds"], "qid": p["qid"], "setting": name, "B": B, "ms": ms,
                                   "image_tokens": n_tok, "vit_patches": patches, "llm_position_layers": pl,
                                   "prompt_tokens": p["T2"] if spec[0] == "ours" else p["stock"][spec[1]]["T"]}) + "\n")
        fout.flush()
        if (i + 1) % 10 == 0:
            print(f"B={B}: {i + 1}/{len(items)} items, {time.time() - t_start:.0f}s, "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
fout.close()
print("DONE", flush=True)
os._exit(0)
