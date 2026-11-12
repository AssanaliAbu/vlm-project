"""Locate gold answers on the page with OCR (CPU only, runs on the laptop).

Purpose: an ORACLE region selector for the mixed-token test (scripts/18_mixed_token_oracle.py),
and later weak labels for a trained selector. For each validation question we OCR the page
(RapidOCR, line-level boxes), look for a gold answer string inside the recognised lines, and
keep the question if the answer is found in 1 to 5 places. Output boxes are normalised to
[0, 1] of the page, so they map to any token grid.

Selection bias, by construction: only extractive answers that OCR can read are kept. Report
every result on this subset as "located subset", never as the full validation set.

Usage (from the repo root, in an env with rapidocr-onnxruntime, datasets, pillow):
    python scripts/17_ocr_answer_locations.py --n_scan 400 --n_keep 250 \
        --out outputs/answer_locs/val_locs.jsonl
"""
import argparse, hashlib, json, os, re, tempfile, time
import numpy as np
import rapidocr_onnxruntime
from datasets import load_dataset
from rapidocr_onnxruntime import RapidOCR

ap = argparse.ArgumentParser()
ap.add_argument("--n_scan", type=int, default=400, help="max questions to scan per dataset")
ap.add_argument("--n_keep", type=int, default=250, help="stop after this many located questions per dataset")
ap.add_argument("--max_side", type=int, default=3000, help="downscale the page for OCR if its longest side exceeds this")
ap.add_argument("--out", default="outputs/answer_locs/val_locs.jsonl")
ap.add_argument("--threads", type=int, default=8,
                help="onnxruntime threads. The library default (-1 = all visible cores) is far too many "
                     "in a container whose CPU quota is smaller than the host (128 cores seen, 15 allowed "
                     "on the RunPod L40S pod: about 60 s per page instead of 3-5 s)")
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)

# RapidOCR reads its thread counts from config.yaml anchors; write a copy with fixed counts
_cfg = open(os.path.join(os.path.dirname(rapidocr_onnxruntime.__file__), "config.yaml")).read()
assert "&intra_nums -1" in _cfg and "&inter_nums -1" in _cfg, "unexpected RapidOCR config layout"
_cfg = _cfg.replace("&intra_nums -1", f"&intra_nums {args.threads}").replace("&inter_nums -1", "&inter_nums 1")
_tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); _tmp.write(_cfg); _tmp.close()
ocr = RapidOCR(config_path=_tmp.name)
tight = lambda s: re.sub(r"[^0-9a-z]", "", s.lower())


def lev(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def find(ans, text):
    """Return (start, end, score) of the best match of tight(ans) inside tight(text), or None."""
    a, t = tight(ans), tight(text)
    if len(a) < 2 or len(t) < len(a):
        return None
    i = t.find(a)
    if i >= 0:
        return i, i + len(a), 1.0
    if len(a) < 5:
        return None
    best = None
    for i in range(len(t) - len(a) + 1):
        s = 1 - lev(a, t[i:i + len(a)]) / len(a)
        if s >= 0.85 and (best is None or s > best[2]):
            best = (i, i + len(a), s)
    return best


def ocr_lines(img):
    W, H = img.size
    scale = min(1.0, args.max_side / max(W, H))
    im = img if scale == 1.0 else img.resize((round(W * scale), round(H * scale)))
    res, _ = ocr(np.array(im))
    lines = []
    for quad, text, conf in res or []:
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        lines.append({"box": [min(xs) / im.size[0], min(ys) / im.size[1], max(xs) / im.size[0], max(ys) / im.size[1]],
                      "text": text, "conf": float(conf)})
    lines.sort(key=lambda l: (round(l["box"][1] * 200), l["box"][0]))  # reading order: rows, then x
    return lines


def spans_for(answers, lines):
    out = []
    for ans in answers:
        for k, l in enumerate(lines):
            m = find(ans, l["text"])
            if m:  # sub-box: split the line's width in proportion to the character offsets
                n = max(len(tight(l["text"])), 1)
                x0, y0, x1, y1 = l["box"]
                out.append({"box": [x0 + (x1 - x0) * m[0] / n, y0, x0 + (x1 - x0) * m[1] / n, y1],
                            "text": l["text"], "score": m[2], "answer": ans})
            elif k + 1 < len(lines):  # answer split over two consecutive lines
                l2 = lines[k + 1]
                m2 = find(ans, l["text"] + " " + l2["text"])
                if m2 and not find(ans, l2["text"]):
                    b1, b2 = l["box"], l2["box"]
                    out.append({"box": [min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3])],
                                "text": l["text"] + " | " + l2["text"], "score": m2[2], "answer": ans})
    uniq = []  # one span per place on the page
    for s in sorted(out, key=lambda s: -s["score"]):
        cx, cy = (s["box"][0] + s["box"][2]) / 2, (s["box"][1] + s["box"][3]) / 2
        if not any(u["box"][0] <= cx <= u["box"][2] and u["box"][1] <= cy <= u["box"][3] for u in uniq):
            uniq.append(s)
    return uniq


done = set()
if os.path.exists(args.out):
    done = {(r["ds"], r["qid"]) for r in map(json.loads, open(args.out))}
fout = open(args.out, "a")
cache, stats = {}, {}
t0 = time.time()
for cfg in ["DocVQA", "InfographicVQA"]:
    st = stats[cfg] = {"scanned": 0, "located": sum(d == cfg for d, _ in done), "no_match": 0, "too_many": 0, "pages_ocr": 0}
    for j, ex in enumerate(load_dataset("lmms-lab/DocVQA", cfg, split="validation", streaming=True)):
        if j >= args.n_scan or st["located"] >= args.n_keep: break
        st["scanned"] += 1
        qid = str(ex["questionId"])
        if (cfg, qid) in done: continue
        img = ex["image"].convert("RGB")
        key = hashlib.md5(img.resize((64, 64)).tobytes()).hexdigest() + f"_{img.size[0]}x{img.size[1]}"
        if key not in cache:
            cache[key] = ocr_lines(img); st["pages_ocr"] += 1
        spans = spans_for(list(ex["answers"]), cache[key])
        if not spans:
            st["no_match"] += 1; continue
        if len(spans) > 5:
            st["too_many"] += 1; continue
        fout.write(json.dumps({"ds": cfg, "qid": qid, "idx": j, "question": ex["question"],
                               "answers": list(ex["answers"]), "image_size": list(img.size),
                               "boxes": [[round(v, 5) for v in s["box"]] for s in spans],
                               "matched": [s["text"] for s in spans],
                               "scores": [round(s["score"], 3) for s in spans]}) + "\n")
        fout.flush(); st["located"] += 1
        if st["scanned"] % 25 == 0:
            print(f"{cfg}: {st} {time.time() - t0:.0f}s", flush=True)
    print(f"DONE {cfg}: {st}", flush=True)
fout.close()
json.dump(stats, open(os.path.splitext(args.out)[0] + "_stats.json", "w"), indent=1)
