"""P0 thinking-mode reference check on the frozen stock Gemma 4 E4B (2026-11-17; rule and procedure in
notes/decisions.md, "P0 thinking-mode reference check" (16:00 UTC) and "P0 extended" (16:15 UTC), fixed
before any result). Nothing is trained; no merger, no injected features: the stock processor and
`model.generate`, greedy.

Rows (one per question x budget x mode):
  n  non-thinking (enable_thinking=False, our standard prompt), max_new_tokens 32; answer = decode with
     skip_special_tokens=True, stripped (as every earlier eval). Must reproduce the stored stock rows.
  t  thinking switched on the way the model's chat template defines it (enable_thinking=True puts
     "<|think|>" at the top of a leading system turn: chat_template.jinja L186-196), max_new_tokens 2048;
     answer = the `content` field of the tokenizer's own response parser (`tokenizer.parse_response`,
     response_template of tokenizer_config.json). A row whose thinking channel is opened and not closed
     within the cap is counted as wrong (anls 0) and flagged.
Batched generation, left padding (generate derives position ids from the attention mask); the vision
tower is run in chunks of --vchunk images (each image is padded to max_soft_tokens*9 patches at any batch
size, so chunking only changes kernel shapes). The selftest compares batched rows with batch-1 rows.

Modes:  selftest  (first --bs InfographicVQA questions; n at every budget, t at 280: batched vs batch-1
                   on the first --selftest-n; n batch-1 vs the stored stock rows)
        eval      (resume-safe append to OUT/preds.jsonl; key (ds, j, budget, mode))
Usage:  python scripts/60_thinking_check.py --mode eval --out DIR [--full] [--t-sets InfographicVQA]
"""
import argparse, json, os, sys, time

import torch
from datasets import load_dataset
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from merger.mixed import SUFFIX, anls, prompt_for  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["selftest", "eval"])
ap.add_argument("--out", required=True)
ap.add_argument("--sets", nargs="+", default=["InfographicVQA", "DocVQA"])
ap.add_argument("--n-info", type=int, default=500, help="questions of InfographicVQA (j %% 5 == 0 unless --full)")
ap.add_argument("--n-doc", type=int, default=500, help="questions of DocVQA (j %% 10 == 0)")
ap.add_argument("--full", action="store_true", help="every question of the set (stride 1); j = stream index")
ap.add_argument("--budgets", type=int, nargs="+", default=[280, 1120])
ap.add_argument("--modes", nargs="+", default=["n", "t"], choices=["n", "t"])
ap.add_argument("--t-sets", nargs="+", default=None, help="sets that get thinking rows (default: every --sets)")
ap.add_argument("--bs", type=int, default=64, help="questions per generate call")
ap.add_argument("--max-new-n", type=int, default=32)
ap.add_argument("--max-new-t", type=int, default=2048)
ap.add_argument("--vchunk", type=int, default=8, help="images per vision-tower call")
ap.add_argument("--selftest-n", type=int, default=6)
ap.add_argument("--stored", default=os.path.join(ROOT, "outputs/results/prefill_zoom_v2/test/preds.jsonl"))
args = ap.parse_args()
STRIDE = {"InfographicVQA": 5, "DocVQA": 10}
NQ = {"InfographicVQA": args.n_info, "DocVQA": args.n_doc}
T_SETS = set(args.t_sets if args.t_sets is not None else args.sets)
MAXNEW = {"n": args.max_new_n, "t": args.max_new_t}
os.makedirs(args.out, exist_ok=True)

MID, dev = "google/gemma-4-E4B-it", "cuda"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map="cpu").eval()
# the audio tower never runs for image inputs (as scripts/52-58)
n_audio = sum(p.numel() for p in model.model.audio_tower.parameters()) if model.model.audio_tower is not None else 0
model.model.audio_tower = None
model.model.embed_audio = None
model.to(dev)
for p in model.parameters():
    p.requires_grad_(False)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert n_train == 0
print(f"trainable parameters: {n_train} (Gemma frozen, nothing trained); audio tower removed ({n_audio} params)", flush=True)
core, tok = model.model, proc.tokenizer
EOS = model.generation_config.eos_token_id
EOS = set(EOS if isinstance(EOS, (list, tuple)) else [EOS])
SOC, EOC = tok.convert_tokens_to_ids("<|channel>"), tok.convert_tokens_to_ids("<channel|>")
THINK = tok.convert_tokens_to_ids("<|think|>")
assert tok.padding_side == "left", tok.padding_side

# ------------------------------------------------------------------ vision tower in chunks
_orig_gif = core.get_image_features


def gif_chunked(pixel_values, image_position_ids=None, **kw):
    n, c = pixel_values.shape[0], args.vchunk
    if n <= c:
        return _orig_gif(pixel_values, image_position_ids, **kw)
    outs = [_orig_gif(pixel_values[i:i + c], image_position_ids[i:i + c], **kw) for i in range(0, n, c)]
    o = outs[0]
    o.pooler_output = tuple(t for x in outs for t in x.pooler_output)
    return o


core.get_image_features = gif_chunked


# ------------------------------------------------------------------ prompts
def prompt(q, mode):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + SUFFIX}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=(mode == "t"))


_qx = "What is the total?"
assert prompt(_qx, "n") == prompt_for(proc, _qx, ("image", "text")), "non-thinking prompt differs from the stock prompt"
_pt, _pn = prompt(_qx, "t"), prompt(_qx, "n")
assert "<|think|>" in _pt and "<|think|>" not in _pn
SYS_PREFIX = _pt[:len(_pt) - len(_pn) + len(tok.bos_token)] if _pt.endswith(_pn[len(tok.bos_token):]) else None
assert SYS_PREFIX is not None, "thinking prompt is not [bos + system turn] + the non-thinking prompt"
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "transformers": __import__("transformers").__version__, "mode": args.mode, "args": vars(args),
        "trainable_params": n_train, "audio_params_removed": n_audio, "eos": sorted(EOS), "soc": SOC, "eoc": EOC, "think_tok": THINK,
        "prompt_n_example": _pn, "prompt_t_example": _pt, "thinking_system_prefix": SYS_PREFIX,
        "chat_template_sha_hint": __import__("hashlib").sha256((proc.chat_template or "").encode()).hexdigest(),
        "gpu_mem_total_gb": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "weights_gb": torch.cuda.memory_allocated() / 2**30}
print(json.dumps(meta), flush=True)


# ------------------------------------------------------------------ generation
def parse_row(ids, mode, prompt_str):
    """ids = generated ids of one row (after the prompt, padding after EOS included)."""
    cut = next((i for i, t in enumerate(ids) if t in EOS), None)
    ids = ids[:cut + 1] if cut is not None else ids
    body = ids[:-1] if cut is not None else ids
    raw = proc.decode(ids, skip_special_tokens=False)
    r = {"n_gen": len(ids), "eos": ids[cut] if cut is not None else None, "hit_cap": cut is None, "raw": raw}
    opened, closed = SOC in body, EOC in body
    if opened and closed:
        nt = body.index(EOC) + 1
    elif opened:
        nt = len(body)
    else:
        nt = 0
    r.update(think_opened=opened, finished_thinking=(not opened) or closed, think_tokens=nt, answer_tokens=len(body) - nt)
    if mode == "n":
        r["answer"] = proc.decode(ids, skip_special_tokens=True).strip()
    else:
        parsed = tok.parse_response(raw, prefix=prompt_str)
        r["answer"] = (parsed.get("content") or "").strip()
        r["thinking_text_len"] = len(parsed.get("thinking") or "")
    return r


@torch.no_grad()
def generate(items, B, mode):
    """items: list of dicts with img, q. -> list of parsed rows (same order) + batch info."""
    ps = [prompt(x["q"], mode) for x in items]
    b = proc(text=ps, images=[[x["img"]] for x in items], max_soft_tokens=B, pooling_kernel_size=3,
             padding=True, return_tensors="pt").to(dev)
    if len(items) > 1:
        assert bool(b["attention_mask"][:, -1].all()), "expected left padding"
    torch.cuda.synchronize(); t0 = time.perf_counter()
    o = model.generate(**b, max_new_tokens=MAXNEW[mode], do_sample=False)
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    L0 = b["input_ids"].shape[1]
    lens = b["attention_mask"].sum(1).tolist()
    rows = []
    for i in range(len(items)):
        r = parse_row(o[i, L0:].tolist(), mode, ps[i])
        r["prompt_tokens"] = int(lens[i])
        rows.append(r)
    info = {"batch_size": len(items), "batch_wall_s": wall, "batch_steps": int(o.shape[1] - L0)}
    return rows, info


def generate_safe(items, B, mode):
    """generate with OOM fallback: halve the batch and retry (logged)."""
    try:
        rows, info = generate(items, B, mode)
        return [(r, info) for r in rows]
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        assert len(items) > 1, "OOM at batch 1"
        h = len(items) // 2
        print(f"OOM at batch {len(items)} (B={B}, mode={mode}); splitting into {h} + {len(items) - h}", flush=True)
        return generate_safe(items[:h], B, mode) + generate_safe(items[h:], B, mode)


def questions(ds, n, full):
    k = 0
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
        if k >= n: break
        if not full and j % STRIDE[ds] != 0: continue
        k += 1
        yield j, ex


def item(ds, j, ex):
    return {"ds": ds, "j": j, "qid": str(ex["questionId"]), "q": ex["question"], "answers": list(ex["answers"]),
            "img": ex["image"].convert("RGB")}


def row_record(x, B, mode, r, info):
    golds = x["answers"]
    score = anls(r["answer"], golds) if r["finished_thinking"] else 0.0
    return {"ds": x["ds"], "qid": x["qid"], "j": x["j"], "budget": B, "mode": mode, "question": x["q"], "answers": golds,
            "raw": r["raw"], "answer": r["answer"], "anls": score, "anls_if_parsed": anls(r["answer"], golds),
            "n_gen": r["n_gen"], "think_tokens": r["think_tokens"], "answer_tokens": r["answer_tokens"],
            "think_opened": r["think_opened"], "finished_thinking": r["finished_thinking"], "hit_cap": r["hit_cap"],
            "eos": r["eos"], "prompt_tokens": r["prompt_tokens"], **info, "time_s": info["batch_wall_s"] / info["batch_size"],
            **({"thinking_text_len": r["thinking_text_len"]} if "thinking_text_len" in r else {})}


# ======================================================================================= selftest
if args.mode == "selftest":
    ds = "InfographicVQA"
    items = [item(ds, j, ex) for j, ex in questions(ds, args.bs, False)]
    S = items[:args.selftest_n]
    stored = {(r["ds"], r["qid"]): r for r in map(json.loads, open(args.stored)) if "qid" in r}
    out, checks = open(os.path.join(args.out, "selftest.jsonl"), "w"), []
    out.write(json.dumps({"meta": meta}) + "\n")
    for mode, budgets in (("n", args.budgets), ("t", [280])):
        for B in budgets:
            bat = generate_safe(items, B, mode)
            for x, (rb, ib) in zip(S, bat):
                (r1, i1), = generate_safe([x], B, mode)
                st = stored.get((ds, x["qid"]), {}).get("rows", {}).get(f"stock{B}_gen", {})
                first_div = next((k for k, (a, c) in enumerate(zip(rb["raw"], r1["raw"])) if a != c), None)
                c = {"ds": ds, "j": x["j"], "qid": x["qid"], "budget": B, "mode": mode,
                     "answer_batch": rb["answer"], "answer_b1": r1["answer"], "answer_eq": rb["answer"] == r1["answer"],
                     "raw_eq": rb["raw"] == r1["raw"], "first_char_diff": first_div, "n_gen_batch": rb["n_gen"], "n_gen_b1": r1["n_gen"],
                     "finished_batch": rb["finished_thinking"], "finished_b1": r1["finished_thinking"],
                     "stored_pred": st.get("pred"), "b1_eq_stored": (r1["answer"] == st.get("pred")) if st else None,
                     "batch_wall_s": ib["batch_wall_s"], "batch_size": ib["batch_size"], "b1_wall_s": i1["batch_wall_s"],
                     "raw_batch": rb["raw"] if mode == "t" else None, "raw_b1": r1["raw"] if mode == "t" else None}
                checks.append(c); out.write(json.dumps(c) + "\n"); out.flush()
                print(json.dumps({k: v for k, v in c.items() if not k.startswith("raw_")}), flush=True)
            print(f"[selftest] mode {mode} B {B}: batch of {len(items)} in {bat[0][1]['batch_wall_s']:.1f}s, "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    out.close()
    summ = {}
    for mode in ("n", "t"):
        cs = [c for c in checks if c["mode"] == mode]
        summ[mode] = {"rows": len(cs), "answer_eq": sum(c["answer_eq"] for c in cs), "raw_eq": sum(c["raw_eq"] for c in cs),
                      "b1_eq_stored": sum(bool(c["b1_eq_stored"]) for c in cs),
                      "stored_available": sum(c["b1_eq_stored"] is not None for c in cs)}
    summ["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    summ["prompt_t_example"] = _pt
    json.dump(summ, open(os.path.join(args.out, "selftest_summary.json"), "w"), indent=1)
    print("SELFTEST " + json.dumps(summ), flush=True)
    # hard check only on the short non-thinking rows; thinking agreement is reported, not asserted
    assert summ["n"]["answer_eq"] >= 0.8 * summ["n"]["rows"], "non-thinking batched answers differ from batch-1"
    print("SELFTEST PASSED", flush=True)
    os._exit(0)

# ======================================================================================= eval
path = os.path.join(args.out, "preds.jsonl")
done = set()
if os.path.exists(path):
    for line in open(path):
        r = json.loads(line)
        if "mode" in r and "j" in r:
            done.add((r["ds"], r["j"], r["budget"], r["mode"]))
fout = open(path, "a")
if not os.path.getsize(path):
    fout.write(json.dumps({"meta": meta}) + "\n")
else:
    fout.write(json.dumps({"meta_resume": meta}) + "\n")
fout.flush()
t_start, agg = time.time(), {}


def run(buf):
    for mode in args.modes:
        for B in args.budgets:
            sub = [x for x in buf if (B, mode) in x["need"]]
            if not sub: continue
            for x, (r, info) in zip(sub, generate_safe(sub, B, mode)):
                rec = row_record(x, B, mode, r, info)
                fout.write(json.dumps(rec) + "\n")
                a = agg.setdefault((x["ds"], mode, B), {"n": 0, "anls": 0.0, "t": 0.0, "unf": 0, "tok": 0})
                a["n"] += 1; a["anls"] += rec["anls"]; a["t"] += rec["time_s"]; a["unf"] += int(not rec["finished_thinking"]); a["tok"] += rec["n_gen"]
            fout.flush()
    print(f"[{time.time() - t_start:.0f}s] peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB | " + "; ".join(
        f"{d[:4]}/{m}{B}: n={a['n']} anls {a['anls'] / a['n']:.3f} {a['t'] / a['n']:.2f} s/q {a['tok'] / a['n']:.0f} tok unf {a['unf']}"
        for (d, m, B), a in sorted(agg.items())), flush=True)


for ds in args.sets:
    modes = [m for m in args.modes if m == "n" or ds in T_SETS]
    buf = []
    for j, ex in questions(ds, NQ[ds] if not args.full else 10**9, args.full):
        need = [(B, m) for m in modes for B in args.budgets if (ds, j, B, m) not in done]
        if not need: continue
        x = item(ds, j, ex); x["need"] = need
        buf.append(x)
        if len(buf) == args.bs:
            run(buf); buf = []
    if buf:
        run(buf)
fout.close()
print("FINAL " + "; ".join(f"{d}/{m}{B} {a['anls'] / a['n']:.4f} (n={a['n']}, {a['t'] / a['n']:.2f} s/q, unfinished {a['unf']})"
                           for (d, m, B), a in sorted(agg.items())), flush=True)
print("DONE", flush=True)
os._exit(0)
