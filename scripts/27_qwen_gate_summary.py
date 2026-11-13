"""Summary of the Qwen gate's lmms-eval runs (scripts/run_qwen_gate.sh). CPU only; run on the pod.

For every run directory under --dir (full, low, attn_band, ...): the main lmms-eval metric of
each task, the retained-token ratio (visual tokens of our inputs / tokens of the full-resolution
image, from the plugin's token log), and the share of the low -> full gap recovered.

Usage: python scripts/27_qwen_gate_summary.py --dir /workspace/results/qwen_gate
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="/workspace/results/qwen_gate")
args = ap.parse_args()
MAIN = {"docvqa_val": "anls", "chartqa": "relaxed_overall", "vstar_bench": "vstar_overall_acc",
        "ocrbench": "ocrbench_accuracy", "pope": "pope_accuracy", "realworldqa": "exact_match"}

PERCENT = {"vstar_bench"}  # tasks whose lmms-eval metric is reported in percent
runs = {}
for d in sorted(glob.glob(os.path.join(args.dir, "*"))):
    name = os.path.basename(d)
    files = sorted(glob.glob(os.path.join(d, "**", "*results*.json"), recursive=True), key=os.path.getmtime)
    if not os.path.isdir(d) or not files: continue
    res = json.load(open(files[-1])).get("results", {})
    scores = {}
    for task, metrics in res.items():
        key = MAIN.get(task)
        for k, v in metrics.items():
            if key and k.split(",")[0] == key and isinstance(v, (int, float)):
                scores[task] = float(v) / 100 if task in PERCENT else float(v)  # all scores on 0-1
    ratio = {}
    tok = os.path.join(args.dir, f"tokens_{name}.jsonl")
    if os.path.exists(tok):
        by = {}
        for r in map(json.loads, open(tok)):
            if r.get("fallback") or not r.get("full_tokens"): continue
            by.setdefault(r["task"], []).append((r["low_tokens"] + r["crop_tokens"]) / r["full_tokens"])
        ratio = {t: sum(v) / len(v) for t, v in by.items()}
    runs[name] = (scores, ratio)

tasks = [t for t in MAIN if any(t in s for s, _ in runs.values())]
lines = ["Qwen2.5-VL-7B gate (lmms-eval, first questions of each task). Score = the task's main lmms-eval metric; "
         "ratio = visual tokens / full-resolution tokens.", "",
         "| Run | " + " | ".join(f"{t} score | {t} ratio" for t in tasks) + " | Mean score | Mean ratio |",
         "|---|" + "---|" * (2 * len(tasks) + 2)]
for name, (scores, ratio) in runs.items():
    cells, ss, rr = [], [], []
    for t in tasks:
        s = scores.get(t); r = 1.0 if name == "full" else ratio.get(t)
        cells += ["" if s is None else f"{s:.4f}", "" if r is None else f"{r:.2f}"]
        if s is not None: ss.append(s)
        if r is not None: rr.append(r)
    lines.append(f"| {name} | " + " | ".join(cells) + f" | {sum(ss) / max(len(ss), 1):.4f} | {sum(rr) / max(len(rr), 1):.2f} |")
if "full" in runs and "low" in runs:
    lines += ["", "Share of the low -> full gap recovered (per task; mean of the tasks' scores):"]
    for name, (scores, _) in runs.items():
        if name in ("full", "low"): continue
        parts, num, den = [], 0.0, 0.0
        for t in tasks:
            lo, fu, s = runs["low"][0].get(t), runs["full"][0].get(t), scores.get(t)
            if None in (lo, fu, s): continue
            parts.append(f"{t} {(s - lo) / (fu - lo):+.0%}" if abs(fu - lo) > 1e-9 else f"{t} n/a")
            num += s - lo; den += fu - lo
        lines.append(f"- {name}: " + ", ".join(parts) + (f"; overall {num / den:+.0%}" if abs(den) > 1e-9 else ""))
out = "\n".join(lines)
open(os.path.join(args.dir, "summary.md"), "w").write(out + "\n")
print(out)
