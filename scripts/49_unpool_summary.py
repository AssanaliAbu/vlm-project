"""Summary and rule for the un-pooling experiment (rule in notes/decisions.md, "Un-pooling", fixed
before results). CPU only. Reads DIR/eval/preds.jsonl and DIR/timing/raw.jsonl (scripts/48);
writes DIR/summary.md and DIR/summary.json.
Usage: python scripts/49_unpool_summary.py --dir outputs/results/fovea_gates/unpool
"""
import argparse, json, os, random

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
SETS, BUD, NEXT = ["InfographicVQA", "DocVQA"], [280, 560, 1120], {280: 560, 560: 1120}
rows = [r for r in map(json.loads, open(os.path.join(args.dir, "eval", "preds.jsonl"))) if "qid" in r]
tp = os.path.join(args.dir, "timing", "raw.jsonl")
trows = [r for r in map(json.loads, open(tp)) if "setting" in r] if os.path.exists(tp) else []


def boot_diff(a, b, seed=0):
    rng, n = random.Random(seed), len(a)
    d = [x - y for x, y in zip(a, b)]
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(args.boot))
    return sum(d) / n, ms[int(0.025 * args.boot)], ms[int(0.975 * args.boot) - 1]


def boot_ratio(num, den, seed=0):
    rng, n, rs = random.Random(seed), len(num), []
    for _ in range(args.boot):
        idx = [rng.randrange(n) for _ in range(n)]
        rs.append(sum(num[i] for i in idx) / sum(den[i] for i in idx))
    rs.sort()
    return sum(num) / sum(den), rs[int(0.025 * args.boot)], rs[int(0.975 * args.boot) - 1]


res = {}
for ds in SETS:
    R_ = [r for r in rows if r["ds"] == ds]
    names = []
    for R in BUD:
        names += [n for n in (f"stock{R}", f"R{R}_k3", f"R{R}_k2", f"R{R}_k1") if all(n in r["rows"] for r in R_)]
    T = {}
    for t in trows:
        if t["ds"] == ds: T.setdefault(t["setting"], {})[t["qid"]] = t["ms"]
    out = {}
    for n in names:
        sc = [r["rows"][n]["anls"] for r in R_]
        e = {"n": len(sc), "anls": sum(sc) / len(sc), "tokens": sum(r["rows"][n]["tokens"] for r in R_) / len(R_)}
        R = int(n[5:]) if n.startswith("stock") else int(n[1:].split("_")[0])
        ref = f"R{R}_k3"
        if not n.startswith("stock") and n != ref:
            e["d_k3"] = boot_diff(sc, [r["rows"][ref]["anls"] for r in R_])
        if not n.startswith("stock"):
            e["d_stock_same"] = boot_diff(sc, [r["rows"][f"stock{R}"]["anls"] for r in R_])
            if R in NEXT:
                e["d_stock_next"] = boot_diff(sc, [r["rows"][f"stock{NEXT[R]}"]["anls"] for r in R_])
        if n in T:
            q = list(T[n])
            for st in ("pre", "vision", "llm", "total"):
                e[f"ms_{st}"] = sum(T[n][k][st] for k in q) / len(q)
            e["t_n"] = len(q)
            if ref in T and n != ref:
                qq = [k for k in q if k in T[ref]]
                e["t_ratio_k3"] = boot_ratio([T[n][k]["total"] for k in qq], [T[ref][k]["total"] for k in qq])
        out[n] = e
    res[ds] = out

win = {}
for R in BUD:
    n = f"R{R}_k2"
    win[R] = all(n in res[d] and res[d][n]["d_k3"][0] >= 0.02 and res[d][n]["d_k3"][1] > 0
                 and "t_ratio_k3" in res[d][n] and res[d][n]["t_ratio_k3"][0] <= 1.10 for d in SETS)
big = [n for n in ("R1120_k2", "R1120_k1") if all(n in res[d] and res[d][n]["d_stock_same"][1] > 0 for d in SETS)]
verdict = "BIG WIN" if big else ("WIN at " + ", ".join(str(R) for R in BUD if win[R]) if any(win.values()) else "dead (training-free)")
f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
L = ["# Un-pooling: summary", "", f"Eval {len(rows)} questions, timing {len(trows)} rows; paired bootstrap ({args.boot} resamples, 95% CI) over "
     "questions (time ratios: over pages). Time = PIL image -> first token, batch 1, mean over pages of the median of 3.", ""]
for ds in SETS:
    L += [f"## {ds}", "", "| Setting | n | ANLS | image tokens | − k=3 same R [CI] | − Stock same R [CI] | − Stock next budget [CI] | total ms | LLM ms | time / k=3 [CI] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n, e in res[ds].items():
        tr = e.get("t_ratio_k3")
        L.append(f"| {n} | {e['n']} | {e['anls']:.3f} | {e['tokens']:.0f} | {f(e['d_k3']) if 'd_k3' in e else '–'} | "
                 f"{f(e['d_stock_same']) if 'd_stock_same' in e else '–'} | {f(e['d_stock_next']) if 'd_stock_next' in e else '–'} | "
                 f"{e.get('ms_total', float('nan')):.1f} | {e.get('ms_llm', float('nan')):.1f} | "
                 f"{f'{tr[0]:.3f} [{tr[1]:.3f}, {tr[2]:.3f}]' if tr else '–'} |")
    L.append("")
L += ["## Rule", "", f"**Verdict: {verdict}**", "", f"- WIN per budget (k=2 − k=3 ≥ +0.02 on both sets, CI > 0, time ≤ 110% of k=3): {win}",
      f"- BIG WIN candidates beating Stock-1120 on both sets with CI > 0: {big or 'none'}"]
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(L) + "\n")
json.dump({"results": res, "rule": {"verdict": verdict, "win": win, "big": big}}, open(os.path.join(args.dir, "summary.json"), "w"), indent=1)
print("\n".join(L))
