"""Un-pooling (2026-11-16, training-free; rule in notes/decisions.md, "Un-pooling"): hand the frozen
Gemma 4 E4B LLM smaller pooling windows from the SAME encoder pass (same pixels, same encoder cost,
more image tokens).

For each encoder budget R in {280, 560, 1120}: the processor is called with max_soft_tokens = R / 4
and pooling_kernel_size = 6 (max_patches = 9R, the Stock-R patch budget; sides rounded down to
multiples of 96 px, so the patch grid divides by 6); the stock encoder runs once on the valid
patches; tokens = k x k mean of the final patches for k = 3 (paired reference; checked against the
stock pooler), 2 and 1 (no pooling), x sqrt(768) in fp32 as the stock pooler, then `embed_vision`,
in raster order, injected with the image-token count adjusted (Injector). Plain Stock-R (normal
processor call, trimmed path of scripts/38) is reported for each R. Greedy, non-thinking, max 32
new tokens, ANLS; the same questions as gate 1 (InfoVQA val j % 5 == 0, DocVQA val j % 10 == 0).

k = 1 at R = 1120 (about 10,000 image tokens) is dropped if it runs out of memory or its row takes
more than 2 s per question on average over the first 10 questions (recorded in k1_1120.json).

Modes: selftest (k = 3 vs the stock pooler), eval (preds.jsonl, resumable), timing (60 distinct
pages per set, batch 1, PIL image -> first token, stages pre / vision / llm, median of 3).
Usage: python scripts/48_unpool.py --mode eval --out DIR [--n 500]
"""
import argparse, hashlib, json, os, statistics, sys, time

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.mixed import Injector, anls, prompt_for, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["selftest", "eval", "timing"])
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--stride", type=int, nargs=2, default=[5, 10])
ap.add_argument("--budgets", type=int, nargs="+", default=[280, 560, 1120])
ap.add_argument("--ks", type=int, nargs="+", default=[3, 2, 1])
ap.add_argument("--timing-n", type=int, default=60)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--k1-limit-s", type=float, default=2.0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

MID, dev = "google/gemma-4-E4B-it", "cuda"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
assert sum(p.requires_grad for p in model.parameters()) == 0
print("trainable parameters: 0 (Gemma frozen, nothing trained)", flush=True)
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
inj, fast = Injector(model), FastPrefill(lm)
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
TINY = Image.new("RGB", (96, 96), "white")
TEXT = ("input_ids", "attention_mask", "mm_token_type_ids")
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "mode": args.mode, "args": vars(args)}
print(json.dumps(meta), flush=True)
K1_PATH = os.path.join(os.path.dirname(os.path.abspath(args.out)), "k1_1120.json")


def sync():
    torch.cuda.synchronize(); return time.perf_counter()


def proj(x):
    return core.embed_vision(inputs_embeds=x)


@torch.no_grad()
def encode(pv, pos):
    """Stock encoder on the valid patches -> final hidden states [1, N, 768] (bf16)."""
    pad = torch.zeros(pos.shape[:2], dtype=torch.bool, device=dev)
    return vt.encoder(inputs_embeds=vt.patch_embedder(pv, pos, pad), attention_mask=~pad, pixel_position_ids=pos).last_hidden_state


def pool(hs, Wp, Hp, k):
    """k x k mean of the final patches, raster order, x sqrt(768) in fp32, back to bf16 -> [1, n, 768]."""
    x = hs.float().reshape(1, Hp // k, k, Wp // k, k, -1).mean((2, 4)).reshape(1, (Hp // k) * (Wp // k), -1)
    return (x * vt.pooler.root_hidden_size).to(hs.dtype)


def aligned(img, R):
    hi = proc.image_processor(images=[img], max_soft_tokens=R // 4, pooling_kernel_size=6, return_tensors="pt")
    Wp, Hp = token_grid(hi["image_position_ids"][0], 1)
    n = Wp * Hp
    assert Wp % 6 == 0 and Hp % 6 == 0
    return hi, hi["pixel_values"][:, :n].to(dev), hi["image_position_ids"][:, :n].to(dev), Wp, Hp


def stock_inputs(img, q, N):
    return proc(text=[prompt_for(proc, q, ("image", "text"))], images=[[img]], max_soft_tokens=N,
                pooling_kernel_size=3, return_tensors="pt").to(dev)


def text_inputs(q, n):
    tb = proc(text=[prompt_for(proc, q, ("image", "text"))], images=[[TINY]], max_soft_tokens=140,
              pooling_kernel_size=3, return_tensors="pt")
    return {k: v.to(dev) for k, v in with_spans(tb, [n], img_tok).items()}, (tb["pixel_values"].to(dev), tb["image_position_ids"].to(dev))


@torch.no_grad()
def generate(ti, pix, feats):
    kw = {k: ti[k] for k in TEXT if k in ti}
    inj.feats = [feats]
    try:
        o = model.generate(**kw, pixel_values=pix[0], image_position_ids=pix[1], max_new_tokens=args.max_new, do_sample=False)
    finally:
        inj.feats = None
    return proc.decode(o[0, kw["input_ids"].shape[1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def first_token(ti, pix, feats):
    kw = {k: ti[k] for k in TEXT if k in ti}
    kw["pixel_values"], kw["image_position_ids"] = pix
    inj.feats = [feats.reshape(-1, feats.shape[-1])]
    try:
        with fast():
            return int(model(**kw, use_cache=False).logits[0, -1].argmax())
    finally:
        inj.feats = None


def questions(n):
    for ds, stride in zip(["InfographicVQA", "DocVQA"], args.stride):
        k = 0
        for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
            if k >= n: break
            if j % stride: continue
            k += 1
            yield ds, ex


# ======================================================================================= selftest
if args.mode == "selftest":
    recs = []
    for ds, ex in questions(args.n):
        img, q = ex["image"].convert("RGB"), ex["question"]
        r = {"ds": ds, "qid": str(ex["questionId"])}
        for R in args.budgets:
            hi, pv, pos, Wp, Hp = aligned(img, R)
            with torch.no_grad():
                mine = pool(encode(pv, pos), Wp, Hp, 3)[0].float()
                ref = vt(pixel_values=hi["pixel_values"].to(dev), pixel_position_ids=hi["image_position_ids"].to(dev)).last_hidden_state.float()
            assert ref.shape == mine.shape, (ref.shape, mine.shape)
            with torch.no_grad():   # the stock pooler module itself on the same (unpadded) encoder output
                hs0 = encode(pv, pos)
                po, _ = vt.pooler(hidden_states=hs0, pixel_position_ids=pos, padding_positions=torch.zeros(pos.shape[:2], dtype=torch.bool, device=dev),
                                  output_length=hs0.shape[1] // 9)
                po = po[0].float()
            dp = mine - po
            r[f"R{R}_k3_vs_pooler_module_maxabs"] = float(dp.abs().max())
            r[f"R{R}_k3_vs_pooler_module_relmax"] = float((dp.norm(dim=-1) / po.norm(dim=-1)).max())
            r[f"R{R}_k3_vs_pooler_module_mincos"] = float(torch.nn.functional.cosine_similarity(mine, po, dim=-1).min())
            d = (mine - ref)   # against the untouched HF vision path (also encodes the processor's padding)
            r[f"R{R}_k3_vs_stock_pooler_maxabs"] = float(d.abs().max())
            r[f"R{R}_k3_vs_stock_pooler_relmax"] = float((d.norm(dim=-1) / ref.norm(dim=-1)).max())
            r[f"R{R}_k3_vs_stock_pooler_mincos"] = float(torch.nn.functional.cosine_similarity(mine, ref, dim=-1).min())
            ti, pix = text_inputs(q, mine.shape[0])
            r[f"R{R}_grid"] = [Wp, Hp]
            b = stock_inputs(img, q, R)
            w, h = token_grid(b["image_position_ids"][0], 3)
            r[f"R{R}_stock_grid_patches"] = [3 * w, 3 * h]
            r[f"R{R}_text_ids_match_stock"] = bool(torch.equal(text_inputs(q, w * h)[0]["input_ids"], b["input_ids"]))
            with torch.no_grad():
                hs = encode(pv, pos)
                for k in (3, 2):
                    fk = proj(pool(hs, Wp, Hp, k))[0]
                    tik, pixk = text_inputs(q, fk.shape[0])
                    inj.feats = [fk]
                    try:
                        g = model.generate(**{kk: tik[kk] for kk in TEXT if kk in tik}, pixel_values=pixk[0], image_position_ids=pixk[1],
                                           max_new_tokens=1, do_sample=False)
                    finally:
                        inj.feats = None
                    r[f"R{R}_k{k}_fast_first_token_equals_generate"] = first_token(tik, pixk, fk) == int(g[0, -1])
        print(json.dumps(r), flush=True)
        recs.append(r)
    keys = [k for k in recs[0] if k.endswith(("maxabs", "relmax"))]
    summ = {k: max(r[k] for r in recs) for k in keys}
    summ.update({k: min(r[k] for r in recs) for k in recs[0] if k.endswith("mincos")})
    summ.update({k: sum(bool(r[k]) for r in recs) / len(recs) for k in recs[0] if k.endswith(("match_stock", "equals_generate"))})
    summ["n"] = len(recs)
    json.dump({"meta": meta, "summary": summ, "items": recs}, open(os.path.join(args.out, "selftest.json"), "w"), indent=1)
    print("SELFTEST " + json.dumps(summ), flush=True)
    print("DONE", flush=True)
    os._exit(0)

# ======================================================================================= eval
if args.mode == "eval":
    k1 = json.load(open(K1_PATH)) if os.path.exists(K1_PATH) else {"keep": True, "times": [], "reason": None}
    path = os.path.join(args.out, "preds.jsonl")
    done = {(r["ds"], r["qid"]) for r in map(json.loads, open(path)) if "qid" in r} if os.path.exists(path) else set()
    fout = open(path, "a")
    if not done:
        fout.write(json.dumps({"meta": meta}) + "\n")
    t0, n_q, agg = time.time(), 0, {}
    for ds, ex in questions(args.n):
        qid = str(ex["questionId"])
        if (ds, qid) in done: continue
        img, q, golds = ex["image"].convert("RGB"), ex["question"], list(ex["answers"])
        rec = {"ds": ds, "qid": qid, "answers": golds, "rows": {}}
        for R in args.budgets:
            b = stock_inputs(img, q, R)
            w, h = token_grid(b["image_position_ids"][0], 3)
            with torch.no_grad():
                Fs = proj(pool(encode(b["pixel_values"][:, :9 * w * h], b["image_position_ids"][:, :9 * w * h]), 3 * w, 3 * h, 3))[0]
            p = generate(b, (b["pixel_values"], b["image_position_ids"]), Fs)
            rec["rows"][f"stock{R}"] = {"pred": p, "anls": anls(p, golds), "tokens": w * h}
            _, pv, pos, Wp, Hp = aligned(img, R)
            with torch.no_grad():
                hs = encode(pv, pos)
            for k in args.ks:
                name = f"R{R}_k{k}"
                if R == 1120 and k == 1 and not k1["keep"]: continue
                with torch.no_grad():
                    F = proj(pool(hs, Wp, Hp, k))[0]
                ti, pix = text_inputs(q, F.shape[0])
                ta = sync()
                try:
                    p = generate(ti, pix, F)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if R == 1120 and k == 1:
                        k1.update(keep=False, reason="out of memory"); json.dump(k1, open(K1_PATH, "w")); continue
                    raise
                tb_ = sync()
                if R == 1120 and k == 1 and len(k1["times"]) < 10:
                    k1["times"].append(tb_ - ta)
                    if len(k1["times"]) == 10 and sum(k1["times"]) / 10 > args.k1_limit_s:
                        k1.update(keep=False, reason=f"mean {sum(k1['times']) / 10:.2f} s per question > {args.k1_limit_s} s")
                    json.dump(k1, open(K1_PATH, "w"))
                rec["rows"][name] = {"pred": p, "anls": anls(p, golds), "tokens": int(F.shape[0])}
        fout.write(json.dumps(rec) + "\n"); fout.flush(); n_q += 1
        for nm, v in rec["rows"].items(): agg.setdefault((ds, nm), []).append(v["anls"])
        if n_q % 25 == 0:
            line = "; ".join(f"{l} {sum(v) / len(v):.3f}" for (d, l), v in agg.items() if d == ds)
            print(f"[{n_q}] {ds} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.2f} s/question, peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB) | {line}", flush=True)
    fout.close()
    print(f"k1 at 1120: {json.dumps(k1)}", flush=True)
    print("FINAL " + "; ".join(f"{d}/{l} {sum(v) / len(v):.3f} (n={len(v)})" for (d, l), v in agg.items()), flush=True)
    print("DONE", flush=True)
    os._exit(0)

# ======================================================================================= timing
k1 = json.load(open(K1_PATH)) if os.path.exists(K1_PATH) else {"keep": True}


@torch.no_grad()
def t_stock(img, q, N):
    t0 = sync(); b = stock_inputs(img, q, N)
    t1 = sync()
    w, h = token_grid(b["image_position_ids"][0], 3)
    T = pool(encode(b["pixel_values"][:, :9 * w * h], b["image_position_ids"][:, :9 * w * h]), 3 * w, 3 * h, 3)
    t2 = sync()
    tok = first_token(b, (b["pixel_values"], b["image_position_ids"]), proj(T))
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0}, tok, {"tokens": w * h}


@torch.no_grad()
def t_unpool(img, q, R, k):
    t0 = sync()
    _, pv, pos, Wp, Hp = aligned(img, R)
    ti, pix = text_inputs(q, (Wp // k) * (Hp // k))
    t1 = sync()
    T = pool(encode(pv, pos), Wp, Hp, k)
    t2 = sync()
    tok = first_token(ti, pix, proj(T))
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "llm": t3 - t2, "total": t3 - t0}, tok, {"tokens": int(T.shape[1])}


items = []
for ds, stride in zip(["InfographicVQA", "DocVQA"], args.stride):
    seen, k = set(), 0
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
        if k >= args.timing_n: break
        if j % stride: continue
        img = ex["image"].convert("RGB")
        key = hashlib.md5(img.resize((32, 32)).tobytes()).hexdigest()
        if key in seen: continue
        seen.add(key)
        items.append({"ds": ds, "qid": str(ex["questionId"]), "img": img, "q": ex["question"], "size": list(img.size)})
        k += 1
print(f"{len(items)} pages; k1 at 1120 kept: {k1['keep']}", flush=True)
SETTINGS = []
for R in args.budgets:
    SETTINGS.append((f"stock{R}", lambda it, R=R: t_stock(it["img"], it["q"], R)))
    for kk in args.ks:
        if R == 1120 and kk == 1 and not k1["keep"]: continue
        SETTINGS.append((f"R{R}_k{kk}", lambda it, R=R, kk=kk: t_unpool(it["img"], it["q"], R, kk)))
for it in items[:args.warmup]:
    for name, fn in SETTINGS: fn(it)
fout = open(os.path.join(args.out, "raw.jsonl"), "w")
fout.write(json.dumps({"meta": meta}) + "\n")
t_start, agg = time.time(), {}
for i, it in enumerate(items):
    for name, fn in SETTINGS:
        runs = [fn(it) for _ in range(args.reps)]
        ms = {k_: statistics.median(r[0][k_] for r in runs) * 1000 for k_ in runs[0][0]}
        fout.write(json.dumps({"ds": it["ds"], "qid": it["qid"], "setting": name, "size": it["size"], "ms": ms,
                               "first_token": runs[0][1], **(runs[0][2] or {})}) + "\n")
        agg.setdefault((it["ds"], name), []).append(ms)
    fout.flush()
    if (i + 1) % 20 == 0:
        print(f"{i + 1}/{len(items)} pages, {time.time() - t_start:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
fout.close()
lines = ["| Dataset | Setting | n | total ms (mean) | pre | vision | llm |", "|---|---|---|---|---|---|---|"]
for (ds, name), v in agg.items():
    m = lambda k_: sum(x[k_] for x in v) / len(v)
    lines.append(f"| {ds} | {name} | {len(v)} | {m('total'):.1f} | {m('pre'):.1f} | {m('vision'):.1f} | {m('llm'):.1f} |")
open(os.path.join(args.out, "timing_summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines), flush=True)
print("DONE", flush=True)
os._exit(0)
