"""Vision-encoder early exit with a small trained adapter, frozen Gemma 4 E4B (2026-11-17; rule and
procedure in notes/decisions.md, "Vision-encoder early exit", fixed before results).

The 16-layer ViT stops after k layers (k in 8, 10, 12, 14); a ~1.4M-parameter adapter maps the
layer-k patch features [Hp, Wp, 768] to what the frozen pooler + projector + LLM expect (the
layer-16 features). Token grid, positions and count are unchanged. Definitions in
src/merger/encoder_exit.py (exit_k, skip_k, adapters, loss).

Modes:
  data      CPU. ~2,000 train-split pages (The Cauldron docvqa + infographic_vqa, train splits),
            de-duplicated by dHash against InfoVQA / DocVQA validation (scripts/06_eval_hashes.py,
            outputs/results/smoke_armA/data/eval_hashes.json) and against each other, plus 100
            held-out train-split pages for the feature cosine. One QA pair per page (for the KL arm).
  selftest  bitwise checks of the layer plumbing and of the adapters' step 0; batched vs batch-1
            generation agreement (reported); source fingerprint of modeling_gemma4.py.
  train     feature regression of all adapters (cnn, tr) x k in one loop: one ViT pass per page
            gives h[k] and h[16]; loss = MSE (target-RMS-normalised) + (1 - cosine), per patch.
            Then the held-out cosine (patch and 3x3-pooled) per arm, before and after training.
  calib     100 + 100 calibration questions (InfoVQA val j % 5 == 1, DocVQA val j % 10 == 1) at
            budget 1120 for stock + cnn_k, plus a 10 + 10-page timing -> best k for the KL arm.
  kl        fine-tune the CNN adapter at the best k with KL(stock-1120 teacher || student) on the
            answer tokens of ~1,000 training rows (scripts/36 style), time-boxed.
  eval      the 500 + 500 test questions of outputs/results/gated_zoom/test (InfoVQA val j % 5 == 0,
            DocVQA val j % 10 == 0); all arms of one budget in ONE batched greedy generate (paired,
            the stock row of that batch is the reference); stock280 alone.
  timing    60 + 60 distinct test pages, batch 1, PIL image -> first token, >= 5 warm-up pages,
            median of --reps, trimmed stock vision path and fast prefill for every arm; stages
            pre / vision (layers + adapter + pool) / adapter / llm.
"""
import argparse, glob, hashlib, json, math, os, random, statistics, sys, time
from importlib import import_module

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["data", "selftest", "train", "calib", "kl", "eval", "timing"])
ap.add_argument("--out", required=True)
ap.add_argument("--data", default="/workspace/data_ee")
ap.add_argument("--ckpt", default=None, help="adapter checkpoint (train output) for calib / kl / eval / timing")
ap.add_argument("--kl-ckpt", default=None, help="KL adapter checkpoint (eval / timing; optional)")
ap.add_argument("--ks", type=int, nargs="+", default=[8, 10, 12, 14])
ap.add_argument("--n", type=int, default=500, help="questions per set (eval / calib / selftest)")
ap.add_argument("--n-train", type=int, default=2000)
ap.add_argument("--n-held", type=int, default=100)
ap.add_argument("--held-n", type=int, default=None, help="train: use only the first N held-out pages for the cosine (smoke)")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--max-steps", type=int, default=None)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--ckpt-every-min", type=float, default=15)
ap.add_argument("--best-k", default=None, help="kl: best_k.json from calib")
ap.add_argument("--kl-n", type=int, default=1000)
ap.add_argument("--kl-lr", type=float, default=3e-4)
ap.add_argument("--kl-accum", type=int, default=8)
ap.add_argument("--kl-minutes", type=float, default=25)
ap.add_argument("--calib-timing-n", type=int, default=10)
ap.add_argument("--timing-n", type=int, default=60)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--warmup-pages", type=int, default=5)
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("--gen-chunk", type=int, default=18)
ap.add_argument("--first", default="InfographicVQA", choices=["InfographicVQA", "DocVQA"])
ap.add_argument("--threads", type=int, default=None)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
SETS = [args.first] + [d for d in ("InfographicVQA", "DocVQA") if d != args.first]
STRIDE = {"InfographicVQA": 5, "DocVQA": 10}
KS = sorted(args.ks)
MID = "google/gemma-4-E4B-it"

# ======================================================================================= data (CPU)
if args.mode == "data":
    from datasets import load_dataset
    dhash = import_module("06_eval_hashes").dhash
    rng = random.Random(0)
    eh = json.load(open(os.path.join(ROOT, "outputs/results/smoke_armA/data/eval_hashes.json")))
    eval_hashes = set(eh["hashes"])
    os.makedirs(os.path.join(args.data, "images"), exist_ok=True)
    per = (args.n_train + args.n_held) // 2
    seen, rows, rep = set(), {"docvqa": [], "infographic_vqa": []}, {"eval_hashes": len(eval_hashes), "eval_sets": eh["report"], "per_source": {}}
    for sub in rows:
        st = {"scanned": 0, "dup_eval": 0, "dup_train": 0, "bad": 0, "kept": 0}
        for ex in load_dataset("HuggingFaceM4/the_cauldron", sub, split="train", streaming=True).shuffle(seed=0, buffer_size=1000):
            if st["kept"] >= per: break
            st["scanned"] += 1
            img = ex["images"][0].convert("RGB")
            h = dhash(img)
            if h in eval_hashes: st["dup_eval"] += 1; continue
            if h in seen: st["dup_train"] += 1; continue
            qa = rng.choice(ex["texts"])
            q = qa["user"].strip()
            q = q.rsplit("\n", 1)[0] if "\n" in q else q
            a = qa["assistant"].strip().rstrip(".").strip()
            if not q or not a or len(a) > 80: st["bad"] += 1; continue
            seen.add(h)
            fn = f"images/{sub}_{st['kept']:05d}.png"
            img.save(os.path.join(args.data, fn), compress_level=1)
            rows[sub].append({"source": sub, "question": q, "answer": a, "image": fn, "dhash": h, "size": list(img.size)})
            st["kept"] += 1
            if st["kept"] % 200 == 0: print(sub, st, flush=True)
        rep["per_source"][sub] = st
        print(sub, st, flush=True)
    hn = args.n_held // 2
    held = [r for s in rows for r in rows[s][-hn:]]
    train = [r for s in rows for r in rows[s][:-hn]]
    rng.shuffle(train)
    for i, r in enumerate(train):
        r["idx"], r["budget"] = i, (1120 if i % 2 == 0 else 560)   # mixed budgets, fixed by position
    for nm, rr in (("manifest_train.jsonl", train), ("manifest_held.jsonl", held)):
        with open(os.path.join(args.data, nm), "w") as f:
            for r in rr: f.write(json.dumps(r) + "\n")
        rep[nm] = {"n": len(rr), "sha256": hashlib.sha256(open(os.path.join(args.data, nm), "rb").read()).hexdigest()}
    json.dump(rep, open(os.path.join(args.data, "dedup_report.json"), "w"), indent=1)
    json.dump(rep, open(os.path.join(args.out, "dedup_report.json"), "w"), indent=1)
    print("DONE", json.dumps(rep), flush=True)
    os._exit(0)

# ======================================================================================= GPU modes
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from datasets import load_dataset  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor, Gemma4ForConditionalGeneration  # noqa: E402

from merger.encoder_exit import (Encoder, apply_adapter, build_adapter, exit_layers, feat_loss, pool3,  # noqa: E402
                                 pooled_cos, skip_layers)
from merger.mixed import Injector, anls, prompt_for, with_spans  # noqa: E402
from merger.patch_gemma import token_grid  # noqa: E402
from merger.prefill import FastPrefill  # noqa: E402

if args.threads:
    torch.set_num_threads(args.threads)
dev = "cuda"
proc = AutoProcessor.from_pretrained(MID)
model = Gemma4ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, device_map=dev).eval()
model.requires_grad_(False)
n_gemma_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
assert n_gemma_train == 0, "Gemma must be frozen"
core, lm, vt = model.model, model.model.language_model, model.model.vision_tower
ENC, inj, fast = Encoder(vt), Injector(model), FastPrefill(lm)
ROOTH = vt.pooler.root_hidden_size
img_tok = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
TINY = Image.new("RGB", (96, 96), "white")
TEXT = ("input_ids", "attention_mask", "mm_token_type_ids")
EOS = model.generation_config.eos_token_id
EOS = set(EOS if isinstance(EOS, (list, tuple)) else [EOS])
meta = {"git": os.environ.get("GIT_COMMIT", "unknown"), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "mode": args.mode, "args": vars(args), "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(),
        "gemma_trainable_params": n_gemma_train}
print(json.dumps(meta), flush=True)
print(f"[rule 1] Gemma fully frozen: {n_gemma_train} trainable Gemma parameters", flush=True)


def sync():
    torch.cuda.synchronize(); return time.perf_counter()


def proj(x):
    return core.embed_vision(inputs_embeds=x)


def pixels(img, B):
    """Processor at budget B (rule 6: both kwargs explicit), trimmed to the valid patches."""
    b = proc.image_processor(images=[img], max_soft_tokens=B, pooling_kernel_size=3, return_tensors="pt")
    w, h = token_grid(b["image_position_ids"][0], 3)
    n = 9 * w * h
    return b["pixel_values"][:, :n].clone(), b["image_position_ids"][:, :n].clone(), 3 * w, 3 * h


# ------------------------------------------------------------------ text path (as scripts/52)
_TRIG = proc(text=[prompt_for(proc, "x", ("image", "text"))], images=[[TINY]], max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
TRIGGER = (_TRIG["pixel_values"].to(dev), _TRIG["image_position_ids"].to(dev))


def text_tiny(q, sizes):
    tb = proc(text=[prompt_for(proc, q, ("image",) * len(sizes) + ("text",))], images=[[TINY] * len(sizes)],
              max_soft_tokens=140, pooling_kernel_size=3, return_tensors="pt")
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


def text_fast(q, sizes):
    s = prompt_for(proc, q, ("image",) * len(sizes) + ("text",)).replace(proc.image_token, proc.boi_token + proc.image_token + proc.eoi_token)
    tb = proc.tokenizer([s], padding=True, return_tensors="pt")
    tb = {"input_ids": tb["input_ids"], "attention_mask": tb["attention_mask"],
          "mm_token_type_ids": torch.tensor(proc.create_mm_token_type_ids(tb["input_ids"]))}
    return {k: v.to(dev) for k, v in with_spans(tb, sizes, img_tok).items()}


for _q, _sz in (("What is the total?", [260]), ("Who signed the letter on page two?", [1081])):
    _a, _b = text_tiny(_q, _sz), text_fast(_q, _sz)
    assert all(torch.equal(_a[k], _b[k]) for k in TEXT), "text_fast differs from the processor's text"


def stock_inputs(img, q, N):
    return proc(text=[prompt_for(proc, q, ("image", "text"))], images=[[img]], max_soft_tokens=N,
                pooling_kernel_size=3, return_tensors="pt").to(dev)


@torch.no_grad()
def gen_batch(q, feats):
    """Greedy, all rows in one generate (same prompt, same token count): feats = list of [N, 2560]."""
    ti = text_fast(q, [feats[0].shape[0]])
    out, i, chunk = [None] * len(feats), 0, args.gen_chunk
    while i < len(feats):
        part = feats[i:i + chunk]
        R = len(part)
        kw = {k: ti[k].repeat(R, 1) for k in TEXT if k in ti}
        inj.feats = [torch.cat(part, 0)]
        try:
            o = model.generate(**kw, pixel_values=TRIGGER[0], image_position_ids=TRIGGER[1], max_new_tokens=args.max_new, do_sample=False)
        except torch.OutOfMemoryError:
            inj.feats = None; torch.cuda.empty_cache()
            assert chunk > 1, "OOM at one row"
            chunk = max(1, chunk // 2); print(f"OOM: generation chunk -> {chunk}", flush=True)
            continue
        finally:
            inj.feats = None
        L0 = kw["input_ids"].shape[1]
        for r in range(R):
            ids = o[r, L0:].tolist()
            cut = next((j for j, t in enumerate(ids) if t in EOS), len(ids))
            out[i + r] = proc.decode(ids[:cut], skip_special_tokens=True).strip()
        i += R
    return out


def questions(n, rem):
    for ds in SETS:
        k = 0
        for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
            if k >= n: break
            if j % STRIDE[ds] != rem: continue
            k += 1
            yield ds, ex


def timing_items(n, rem):
    items = []
    for ds in SETS:
        seen, k = set(), 0
        for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", ds, split="validation", streaming=True)):
            if k >= n: break
            if j % STRIDE[ds] != rem: continue
            img = ex["image"].convert("RGB")
            key = hashlib.md5(img.resize((32, 32)).tobytes()).hexdigest()
            if key in seen: continue
            seen.add(key)
            items.append({"ds": ds, "qid": str(ex["questionId"]), "img": img, "q": ex["question"], "size": list(img.size)})
            k += 1
    return items


def load_adapters(path):
    ck = torch.load(path, map_location="cpu")
    ads = {}
    for key, sd in ck["state_dicts"].items():
        fam, k = key.split("_")
        m = build_adapter(fam).to(dev).eval()
        m.load_state_dict(sd)
        m.requires_grad_(False)
        ads[(fam, int(k))] = m
    return ads, ck


def load_kl(path):
    if not path or not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu")
    m = build_adapter("cnn").to(dev).eval()
    m.load_state_dict(ck["state_dict"]); m.requires_grad_(False)
    return {"k": int(ck["k"]), "m": m, "meta": {x: ck[x] for x in ck if x != "state_dict"}}


@torch.no_grad()
def arm_feats(pv, pos, Wp, Hp, ads, kl, ks=KS, fams=("cnn", "tr"), with_skip=True):
    """Every arm of one budget from ONE chained ViT pass -> ordered dict name -> [N, 2560] LLM features."""
    need = set(ks) | {16} | ({k - 2 for k in ks} if with_skip else set())
    hd, pad = ENC.depths(pv, pos, sorted(need))
    hs = {"stock": hd[16]}
    for k in ks: hs[f"exit{k}"] = hd[k]
    if with_skip:
        for k in ks: hs[f"skip{k}"] = ENC.run(hd[k - 2], pad, pos, [14, 15])
    for fam in fams:
        for k in ks:
            if (fam, k) in ads: hs[f"{fam}{k}"] = apply_adapter(ads[(fam, k)], hd[k], Wp, Hp)
    if kl is not None and kl["k"] in hd:
        hs[f"kl{kl['k']}"] = apply_adapter(kl["m"], hd[kl["k"]], Wp, Hp)
    return {nm: proj(pool3(h, Wp, Hp, ROOTH))[0] for nm, h in hs.items()}


# ======================================================================================= selftest
if args.mode == "selftest":
    import transformers
    from transformers.models.gemma4 import modeling_gemma4 as G
    src = open(G.__file__).read().splitlines()
    find = lambda s: [i + 1 for i, l in enumerate(src) if s in l]
    fp = {"file": G.__file__, "sha256": hashlib.sha256(open(G.__file__, "rb").read()).hexdigest(), "transformers": transformers.__version__,
          "encoder_class": find("class Gemma4VisionEncoder(nn.Module)"), "encoder_rotary": find("position_embeddings = self.rotary_emb(hidden_states, pixel_position_ids)"),
          "encoder_loop": find("for decoder_layer in self.layers[: self.config.num_hidden_layers]"),
          "returns_last_hidden_state": find("return BaseModelOutputWithPast(last_hidden_state=hidden_states)"),
          "vision_model_pooler_call": find("hidden_states, pooler_mask = self.pooler("), "strip": find("hidden_states = hidden_states[pooler_mask]"),
          "standardize": find("if self.config.standardize:"), "pooler_scale": find("hidden_states = hidden_states.float() * self.root_hidden_size"),
          "encoder_has_norm_attr": any(hasattr(vt.encoder, a) for a in ("norm", "final_norm", "post_layernorm", "layernorm")),
          "vision_model_children": [n for n, _ in vt.named_children()], "encoder_children": [n for n, _ in vt.encoder.named_children()],
          "standardize_cfg": bool(vt.config.standardize)}
    print("SOURCE " + json.dumps(fp), flush=True)
    ads = {(fam, k): build_adapter(fam).to(dev).eval() for fam in ("cnn", "tr") for k in KS}
    recs, ok = [], True
    for qi, (ds, ex) in enumerate(questions(args.n, 1)):
        img, q, golds = ex["image"].convert("RGB"), ex["question"], list(ex["answers"])
        rec = {"ds": ds, "qid": str(ex["questionId"])}
        with torch.no_grad():
            for B in (560, 1120):
                pv, pos, Wp, Hp = pixels(img, B)
                pv, pos = pv.to(dev), pos.to(dev)
                pad = torch.zeros(pos.shape[:2], dtype=torch.bool, device=dev)
                ref = vt.encoder(inputs_embeds=vt.patch_embedder(pv, pos, pad), attention_mask=~pad, pixel_position_ids=pos).last_hidden_state
                hd, pad2 = ENC.depths(pv, pos, sorted(set(KS) | {k - 2 for k in KS} | {16}))
                rec[f"chain16_eq_stock@{B}"] = bool(torch.equal(hd[16], ref))
                for k in KS:
                    rec[f"chain{k}_eq_plan@{B}"] = bool(torch.equal(hd[k], ENC.plan(pv, pos, exit_layers(k))))
                    rec[f"skip{k}_eq_plan@{B}"] = bool(torch.equal(ENC.run(hd[k - 2], pad2, pos, [14, 15]), ENC.plan(pv, pos, skip_layers(k))))
                    for fam in ("cnn", "tr"):
                        rec[f"{fam}{k}_init_eq_exit@{B}"] = bool(torch.equal(apply_adapter(ads[(fam, k)], hd[k], Wp, Hp), hd[k].float()))
                rec[f"skip16_eq_stock@{B}"] = bool(torch.equal(ENC.plan(pv, pos, skip_layers(16)), ref))
                # trimmed stock features vs the untouched HF vision path on the processor's padded input
                b = proc.image_processor(images=[img], max_soft_tokens=B, pooling_kernel_size=3, return_tensors="pt").to(dev)
                hf = core.get_image_features(b["pixel_values"], b["image_position_ids"]).pooler_output[0].float()
                mine = proj(pool3(hd[16], Wp, Hp, ROOTH))[0].float()
                rec[f"trim_vs_hf_cos_min@{B}"] = float(F.cosine_similarity(hf, mine, -1).min())
                rec[f"trim_vs_hf_cos_median@{B}"] = float(F.cosine_similarity(hf, mine, -1).median())
                # batched vs batch-1 generation of the stock row (reported, not asserted)
                fs = arm_feats(pv, pos, Wp, Hp, {}, None, ks=[KS[0]], fams=(), with_skip=False)
                one = gen_batch(q, [fs["stock"]])[0]
                bat = gen_batch(q, [fs["stock"], fs[f"exit{KS[0]}"]] * 9)
                rec[f"stock_batch1_pred@{B}"], rec[f"stock_batch18_pred@{B}"] = one, bat[0]
                rec[f"batch_eq_batch1@{B}"] = bat[0] == one
                rec[f"batch_rows_consistent@{B}"] = all(bat[j] == bat[0] for j in range(0, 18, 2))
                rec[f"exit{KS[0]}_pred@{B}"] = bat[1]
        recs.append(rec)
        print(json.dumps(rec), flush=True)
    hard = [k for k in recs[0] if "_eq_" in k and "batch" not in k]
    summ = {k: sum(bool(r[k]) for r in recs) for k in recs[0] if isinstance(recs[0][k], bool)}
    summ["n"] = len(recs)
    ok = all(summ[k] == len(recs) for k in hard)
    json.dump({"meta": meta, "source": fp, "summary": summ, "items": recs, "passed": ok}, open(os.path.join(args.out, "selftest.json"), "w"), indent=1)
    print("SELFTEST " + json.dumps(summ), flush=True)
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED", flush=True)
    os._exit(0 if ok else 3)

# ======================================================================================= train
if args.mode == "train":
    rows = [json.loads(l) for l in open(os.path.join(args.data, "manifest_train.jsonl"))][:args.n_train]
    held = [json.loads(l) for l in open(os.path.join(args.data, "manifest_held.jsonl"))][:args.held_n]
    rep = json.load(open(os.path.join(args.data, "dedup_report.json")))
    print(f"[rule 4] {len(rows)} train pages + {len(held)} held-out (train splits only), de-duplicated against "
          f"{rep['eval_hashes']} eval-image hashes; manifest sha256 {rep['manifest_train.jsonl']['sha256'][:16]}", flush=True)

    # Preprocessing in a thread pool (2026-11-17 smoke: forked DataLoader workers deadlocked after the
    # CUDA / OpenMP initialisation of the parent; the processor's torch ops release the GIL).
    from concurrent.futures import ThreadPoolExecutor

    def _load(i):
        r = rows[i % len(rows)]
        pv, pos, Wp, Hp = pixels(Image.open(os.path.join(args.data, r["image"])).convert("RGB"), r["budget"])
        return pv.pin_memory(), pos.pin_memory(), Wp, Hp, i

    total = min(len(rows) * args.epochs, args.max_steps or 10**9)

    def _prefetch():
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            q, nxt = [], 0
            while nxt < total and len(q) < 3 * args.workers:
                q.append(ex.submit(_load, nxt)); nxt += 1
            while q:
                item = q.pop(0).result()
                if nxt < total:
                    q.append(ex.submit(_load, nxt)); nxt += 1
                yield item

    dl = _prefetch()
    arms = {}
    for fam in ("cnn", "tr"):
        for k in KS:
            torch.manual_seed(0)
            m = build_adapter(fam).to(dev).train()
            arms[(fam, k)] = {"m": m, "opt": torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.98)),
                              "n_params": sum(p.numel() for p in m.parameters()), "acc": [0.0, 0.0, 0.0, 0]}
    print("[rule 1] trainable per adapter: " + ", ".join(f"{f}{k} {a['n_params']:,}" for (f, k), a in arms.items()), flush=True)
    ck_dir = os.path.join(args.out, "ckpt"); os.makedirs(ck_dir, exist_ok=True)

    def lr_at(step):
        if step < args.warmup: return args.lr * (step + 1) / args.warmup
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(step / total, 1.0))))

    def save(tag, step):
        torch.save({"state_dicts": {f"{f}_{k}": a["m"].state_dict() for (f, k), a in arms.items()}, "step": step, "ks": KS,
                    "n_params": {f"{f}_{k}": a["n_params"] for (f, k), a in arms.items()}, "git": meta["git"],
                    "manifest_sha256": rep["manifest_train.jsonl"]["sha256"]}, os.path.join(ck_dir, f"adapters_{tag}.pt"))

    log = open(os.path.join(args.out, "train_log.jsonl"), "w")
    t0 = last_ck = time.time()
    for step, (pv, pos, Wp, Hp, _) in enumerate(dl):
        if step >= total: break
        pv, pos = pv.to(dev, non_blocking=True), pos.to(dev, non_blocking=True)
        with torch.no_grad():
            hd, _pad = ENC.depths(pv, pos, KS + [16])
        y = hd[16][0]
        if step == 0:   # rule 2: every adapter equals untrained exit_k at step 0
            for (f, k), a in arms.items():
                with torch.no_grad():
                    assert torch.equal(apply_adapter(a["m"], hd[k], Wp, Hp), hd[k].float()), f"{f}{k} not identity at step 0"
            print("[rule 2] step 0: every adapter output == layer-k features bitwise (= untrained exit_k)", flush=True)
        for (f, k), a in arms.items():
            p = apply_adapter(a["m"], hd[k], Wp, Hp)[0]
            loss, mse, cos = feat_loss(p, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(a["m"].parameters(), 1.0)
            for g in a["opt"].param_groups: g["lr"] = lr_at(step)
            a["opt"].step(); a["opt"].zero_grad(set_to_none=True)
            a["acc"][0] += float(loss); a["acc"][1] += mse; a["acc"][2] += cos; a["acc"][3] += 1
        if (step + 1) % 50 == 0:
            el = time.time() - t0
            rec = {"step": step + 1, "elapsed_s": round(el), "pages_per_s": round((step + 1) / el, 3), "lr": lr_at(step),
                   "loss": {f"{f}{k}": round(a["acc"][0] / a["acc"][3], 4) for (f, k), a in arms.items()},
                   "cos": {f"{f}{k}": round(a["acc"][2] / a["acc"][3], 4) for (f, k), a in arms.items()},
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
            for a in arms.values(): a["acc"] = [0.0, 0.0, 0.0, 0]
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
        if time.time() - last_ck > args.ckpt_every_min * 60:
            save("last", step + 1); last_ck = time.time()
    save("final", total)
    el = time.time() - t0
    print(f"training done: {total} steps in {el:.0f}s", flush=True)

    # ---- held-out feature cosine, before (exit_k, skip_k) and after (adapters), both budgets
    for a in arms.values(): a["m"].eval()
    ads = {fk: a["m"] for fk, a in arms.items()}
    cs = {}
    with torch.no_grad():
        for r in held:
            img = Image.open(os.path.join(args.data, r["image"])).convert("RGB")
            for B in (560, 1120):
                pv, pos, Wp, Hp = pixels(img, B)
                pv, pos = pv.to(dev), pos.to(dev)
                hd, pad = ENC.depths(pv, pos, sorted(set(KS) | {k - 2 for k in KS} | {16}))
                y = hd[16][0]
                for k in KS:
                    cand = {f"exit{k}": hd[k][0], f"skip{k}": ENC.run(hd[k - 2], pad, pos, [14, 15])[0]}
                    for f in ("cnn", "tr"): cand[f"{f}{k}"] = apply_adapter(ads[(f, k)], hd[k], Wp, Hp)[0]
                    for nm, p in cand.items():
                        _, mse, cpatch = feat_loss(p, y)
                        e = cs.setdefault(f"{nm}@{B}", {"patch_cos": [], "pooled_cos": [], "mse": []})
                        e["patch_cos"].append(cpatch); e["pooled_cos"].append(pooled_cos(p, y, Wp, Hp)); e["mse"].append(mse)
    cos_sum = {nm: {m_: float(sum(v) / len(v)) for m_, v in e.items()} for nm, e in cs.items()}
    summary = {"steps": total, "epochs": args.epochs, "pages": len(rows), "held": len(held), "elapsed_s": round(el), "lr": args.lr,
               "warmup": args.warmup, "n_params": {f"{f}{k}": a["n_params"] for (f, k), a in arms.items()},
               "budgets_train": {str(b): sum(r["budget"] == b for r in rows) for b in (560, 1120)},
               "manifest_sha256": rep["manifest_train.jsonl"]["sha256"], "held_sha256": rep["manifest_held.jsonl"]["sha256"],
               "dedup": rep, "cosine_held": cos_sum, "git": meta["git"], "gpu": meta["gpu"],
               "loss": "per patch: mean(((p - y) / rms(y))^2) + (1 - cos(p, y)), y = layer-16 output (no final norm exists)"}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    for B in (560, 1120):
        print(f"held-out cosine @ {B}: " + "; ".join(f"{nm.split('@')[0]} patch {v['patch_cos']:.4f} pooled {v['pooled_cos']:.4f}"
                                                   for nm, v in cos_sum.items() if nm.endswith(f"@{B}")), flush=True)
    print("DONE", flush=True)
    os._exit(0)

# ======================================================================================= adapters for the remaining modes
ADS, CK = load_adapters(args.ckpt)
KL = load_kl(args.kl_ckpt)
print(f"adapters loaded from {args.ckpt} (step {CK['step']}): " + ", ".join(f"{f}{k}" for f, k in ADS) +
      (f"; KL adapter at k = {KL['k']}" if KL else "; no KL adapter"), flush=True)


# ------------------------------------------------------------------ strict timing of one arm (scripts/52 t_stock + arm plumbing)
@torch.no_grad()
def t_arm(it, B, layers, adapter):
    t0 = sync(); b = stock_inputs(it["img"], it["q"], B)
    t1 = sync()
    w, h = token_grid(b["image_position_ids"][0], 3)
    n, Wp, Hp = 9 * w * h, 3 * w, 3 * h
    hs = ENC.plan(b["pixel_values"][:, :n], b["image_position_ids"][:, :n], layers)
    ta = sync()
    if adapter is not None:
        hs = apply_adapter(adapter, hs, Wp, Hp)
    tb_ = sync()
    T = pool3(hs, Wp, Hp, ROOTH)
    t2 = sync()
    kw = {k: b[k] for k in TEXT if k in b}
    inj.feats = [proj(T).reshape(-1, 2560)]
    try:
        with fast(None):
            tok = int(model(**kw, pixel_values=b["pixel_values"], image_position_ids=b["image_position_ids"]).logits[0, -1].argmax())
    finally:
        inj.feats = None
    t3 = sync()
    return {"pre": t1 - t0, "vision": t2 - t1, "layers": ta - t1, "adapter": tb_ - ta, "llm": t3 - t2, "total": t3 - t0}, tok, {"tokens": w * h}


def settings_for(B, ks, with_skip=True, fams=("cnn", "tr"), with_kl=True):
    S = [(f"stock@{B}", lambda it, B=B: t_arm(it, B, list(range(16)), None))]
    for k in ks:
        S.append((f"exit{k}@{B}", lambda it, B=B, k=k: t_arm(it, B, exit_layers(k), None)))
    if with_skip:
        for k in ks:
            S.append((f"skip{k}@{B}", lambda it, B=B, k=k: t_arm(it, B, skip_layers(k), None)))
    for fam in fams:
        for k in ks:
            if (fam, k) in ADS:
                S.append((f"{fam}{k}@{B}", lambda it, B=B, k=k, fam=fam: t_arm(it, B, exit_layers(k), ADS[(fam, k)])))
    if with_kl and KL is not None:
        S.append((f"kl{KL['k']}@{B}", lambda it, B=B: t_arm(it, B, exit_layers(KL["k"]), KL["m"])))
    return S


def run_timing(items, SETTINGS, path, warm):
    for it in items[:warm]:
        for _, fn in SETTINGS: fn(it)
    fout = open(path, "w")
    fout.write(json.dumps({"meta": meta, "settings": [n for n, _ in SETTINGS], "pages": len(items)}) + "\n")
    agg, t_start = {}, time.time()
    for i, it in enumerate(items):
        for name, fn in SETTINGS:
            runs = [fn(it) for _ in range(args.reps)]
            ms = {k_: statistics.median(r[0][k_] for r in runs) * 1000 for k_ in runs[0][0]}
            fout.write(json.dumps({"ds": it["ds"], "qid": it["qid"], "setting": name, "size": it["size"], "ms": ms,
                                   "first_token": runs[0][1], "first_tokens_reps": [r[1] for r in runs], **runs[0][2]}) + "\n")
            agg.setdefault((it["ds"], name), []).append(ms)
        fout.flush()
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(items)} pages, {time.time() - t_start:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    fout.close()
    return agg


# ======================================================================================= calib (best k for the KL arm)
if args.mode == "calib":
    res = {"anls": {}, "n": {}}
    path = os.path.join(args.out, "preds.jsonl")
    fout = open(path, "w"); fout.write(json.dumps({"meta": meta}) + "\n")
    for ds, ex in questions(args.n, 1):
        img, q, golds = ex["image"].convert("RGB"), ex["question"], list(ex["answers"])
        pv, pos, Wp, Hp = pixels(img, 1120)
        fs = arm_feats(pv.to(dev), pos.to(dev), Wp, Hp, {fk: m for fk, m in ADS.items() if fk[0] == "cnn"}, None, with_skip=False)
        names = ["stock"] + [f"cnn{k}" for k in KS]
        preds = gen_batch(q, [fs[nm] for nm in names])
        rec = {"ds": ds, "qid": str(ex["questionId"]), "rows": {f"{nm}@1120": {"pred": p, "anls": anls(p, golds)} for nm, p in zip(names, preds)}}
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        for nm, v in rec["rows"].items(): res["anls"].setdefault(ds, {}).setdefault(nm, []).append(v["anls"])
    fout.close()
    items = timing_items(args.calib_timing_n, 1)
    S = settings_for(1120, KS, with_skip=False, fams=("cnn",), with_kl=False)
    agg = run_timing(items, S, os.path.join(args.out, "timing_raw.jsonl"), min(3, len(items)))
    tot = {}
    for (d, nm), v in agg.items():
        tot.setdefault(nm, []).extend(x["total"] for x in v)
    tot = {nm: sum(v) / len(v) for nm, v in tot.items()}   # mean over all timed pages of both sets
    ratio = {k: tot[f"cnn{k}@1120"] / tot["stock@1120"] for k in KS}
    mean_anls = {k: sum(sum(res["anls"][d][f"cnn{k}@1120"]) / len(res["anls"][d][f"cnn{k}@1120"]) for d in SETS) / len(SETS) for k in KS}
    feas = [k for k in KS if ratio[k] <= 0.90]
    best = max(feas, key=lambda k: (round(mean_anls[k], 4), -k)) if feas else min(KS, key=lambda k: ratio[k])
    out = {"best_k": best, "feasible": feas, "time_ratio_vs_stock1120": ratio, "mean_total_ms": tot, "calib_mean_anls_cnn": mean_anls,
           "calib_anls": {d: {nm: sum(v) / len(v) for nm, v in dd.items()} for d, dd in res["anls"].items()},
           "n": {d: len(res["anls"][d]["stock@1120"]) for d in res["anls"]}, "timing_pages": len(items), "git": meta["git"]}
    json.dump(out, open(os.path.join(args.out, "best_k.json"), "w"), indent=1)
    print("BEST_K " + json.dumps(out), flush=True)
    print("DONE", flush=True)
    os._exit(0)

# ======================================================================================= kl
if args.mode == "kl":
    SUFFIX = "\nAnswer the question using a single word or phrase."
    k = json.load(open(args.best_k))["best_k"]
    m = build_adapter("cnn").to(dev)
    m.load_state_dict(ADS[("cnn", k)].state_dict()); m.train()
    for p in m.parameters(): p.requires_grad_(True)
    opt = torch.optim.AdamW(m.parameters(), lr=args.kl_lr, weight_decay=0.0, betas=(0.9, 0.98))
    n_params = sum(p.numel() for p in m.parameters())
    print(f"[rule 1] KL arm: CNN adapter at k = {k}, {n_params:,} trainable parameters (Gemma frozen)", flush=True)
    rows = [json.loads(l) for l in open(os.path.join(args.data, "manifest_train.jsonl"))][:args.kl_n]
    tok = proc.tokenizer
    planned = len(rows) // args.kl_accum
    log = open(os.path.join(args.out, "kl_log.jsonl"), "w")

    def lr_at(s):
        if s < 5: return args.kl_lr * (s + 1) / 5
        return args.kl_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s / max(planned, 1), 1.0))))

    t0, n_used, step, acc, acc_n, skipped, first_kl = time.time(), 0, 0, 0.0, 0, 0, None
    for r in rows:
        if time.time() - t0 > args.kl_minutes * 60:
            print(f"time box reached after {n_used} rows", flush=True); break
        a_ids = tok(r["answer"] + "<turn|>", add_special_tokens=False)["input_ids"]
        if len(a_ids) > 24: skipped += 1; continue
        L = len(a_ids)
        img = Image.open(os.path.join(args.data, r["image"])).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["question"] + SUFFIX}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        b = proc(text=[prompt], images=[[img]], max_soft_tokens=1120, pooling_kernel_size=3, return_tensors="pt")
        a = torch.tensor([a_ids])
        b["input_ids"] = torch.cat([b["input_ids"], a], 1)
        b["attention_mask"] = torch.cat([b["attention_mask"], torch.ones_like(a)], 1)
        if "mm_token_type_ids" in b: b["mm_token_type_ids"] = torch.cat([b["mm_token_type_ids"], torch.zeros_like(a)], 1)
        b = b.to(dev)
        w, h = token_grid(b["image_position_ids"][0], 3)
        n, Wp, Hp = 9 * w * h, 3 * w, 3 * h
        kw = {kk: b[kk] for kk in TEXT if kk in b}
        with torch.no_grad():
            hd, _ = ENC.depths(b["pixel_values"][:, :n], b["image_position_ids"][:, :n], [k, 16])
            inj.feats = [proj(pool3(hd[16], Wp, Hp, ROOTH)).reshape(-1, 2560)]
            try:
                t_logp = F.log_softmax(model(**kw, pixel_values=TRIGGER[0], image_position_ids=TRIGGER[1], logits_to_keep=L + 1).logits[:, :-1].float(), -1)
            finally:
                inj.feats = None
        inj.feats = [proj(pool3(apply_adapter(m, hd[k], Wp, Hp), Wp, Hp, ROOTH)).reshape(-1, 2560)]
        try:
            s_logits = model(**kw, pixel_values=TRIGGER[0], image_position_ids=TRIGGER[1], logits_to_keep=L + 1).logits[:, :-1].float()
        finally:
            inj.feats = None
        kl = F.kl_div(F.log_softmax(s_logits, -1), t_logp, log_target=True, reduction="none").sum(-1).mean()
        (kl / args.kl_accum).backward()
        if first_kl is None: first_kl = float(kl)
        acc += float(kl); acc_n += 1; n_used += 1
        if n_used % args.kl_accum == 0:
            for g in opt.param_groups: g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 5 == 0:
                rec = {"rows": n_used, "step": step, "kl": round(acc / acc_n, 4), "elapsed_s": round(time.time() - t0),
                       "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
                log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
                acc, acc_n = 0.0, 0
    os.makedirs(os.path.join(args.out, "ckpt"), exist_ok=True)
    meta_kl = {"k": k, "rows": n_used, "steps": step, "skipped_long": skipped, "first_kl": first_kl, "n_params": n_params,
               "lr": args.kl_lr, "accum": args.kl_accum, "elapsed_s": round(time.time() - t0), "git": meta["git"],
               "teacher": "stock 1120 (all 16 layers, trimmed path)", "student": f"exit_{k} + CNN adapter (feature-trained init)"}
    torch.save({"state_dict": m.state_dict(), **meta_kl}, os.path.join(args.out, "ckpt", "kl_adapter.pt"))
    json.dump(meta_kl, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print("DONE " + json.dumps(meta_kl), flush=True)
    os._exit(0)

# ======================================================================================= eval
if args.mode == "eval":
    path = os.path.join(args.out, "preds.jsonl")
    done = {(r["ds"], r["qid"]) for r in map(json.loads, open(path)) if "qid" in r} if os.path.exists(path) else set()
    fout = open(path, "a")
    if not done: fout.write(json.dumps({"meta": meta, "kl": KL["meta"] if KL else None}) + "\n")
    t0, n_q, agg = time.time(), 0, {}
    for ds, ex in questions(args.n, 0):
        qid = str(ex["questionId"])
        if (ds, qid) in done: continue
        img, q, golds = ex["image"].convert("RGB"), ex["question"], list(ex["answers"])
        rec = {"ds": ds, "qid": qid, "answers": golds, "rows": {}}
        for B in (1120, 560):
            pv, pos, Wp, Hp = pixels(img, B)
            fs = arm_feats(pv.to(dev), pos.to(dev), Wp, Hp, ADS, KL)
            names = list(fs)
            preds = gen_batch(q, [fs[nm] for nm in names])
            for nm, p in zip(names, preds):
                rec["rows"][f"{nm}@{B}"] = {"pred": p, "anls": anls(p, golds), "tokens": int(fs[nm].shape[0])}
        pv, pos, Wp, Hp = pixels(img, 280)
        with torch.no_grad():
            f280 = proj(pool3(ENC.plan(pv.to(dev), pos.to(dev), list(range(16))), Wp, Hp, ROOTH))[0]
        p = gen_batch(q, [f280])[0]
        rec["rows"]["stock@280"] = {"pred": p, "anls": anls(p, golds), "tokens": int(f280.shape[0])}
        fout.write(json.dumps(rec) + "\n"); fout.flush(); n_q += 1
        for nm, v in rec["rows"].items(): agg.setdefault((ds, nm), []).append(v["anls"])
        if n_q % 25 == 0:
            line = "; ".join(f"{l} {sum(v) / len(v):.3f}" for (d, l), v in agg.items() if d == ds)
            print(f"[{n_q}] {ds} {time.time() - t0:.0f}s ({(time.time() - t0) / n_q:.2f} s/question, peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB) | {line}", flush=True)
    fout.close()
    print("FINAL " + "; ".join(f"{d}/{l} {sum(v) / len(v):.3f} (n={len(v)})" for (d, l), v in agg.items()), flush=True)
    print("DONE", flush=True)
    os._exit(0)

# ======================================================================================= timing
items = timing_items(args.timing_n, 0)
SETTINGS = [("stock@280", lambda it: t_arm(it, 280, list(range(16)), None))] + settings_for(1120, KS) + settings_for(560, KS)
print(f"{len(items)} pages; settings: " + ", ".join(n for n, _ in SETTINGS) + f"; order {SETS}", flush=True)
agg = run_timing(items, SETTINGS, os.path.join(args.out, "raw.jsonl"), args.warmup_pages)
for (ds, name), v in agg.items():
    print(f"{ds} {name}: total {sum(x['total'] for x in v) / len(v):.1f} ms, vision {sum(x['vision'] for x in v) / len(v):.1f}, "
          f"adapter {sum(x['adapter'] for x in v) / len(v):.2f} (n={len(v)})", flush=True)
print("DONE", flush=True)
os._exit(0)
