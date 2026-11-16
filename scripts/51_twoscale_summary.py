"""Summary and rule for the two-scale control (rule in notes/decisions.md, "Two-scale control",
fixed before results). CPU only. Reads DIR/eval/preds.jsonl and DIR/timing/raw.jsonl (scripts/50).
Usage: python scripts/51_twoscale_summary.py --dir outputs/results/fovea_gates/twoscale
"""
import argparse, json, os, random

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
SETS, REF = ["InfographicVQA", "DocVQA"], "stock1120"
rows = [r for r in map(json.loads, open(os.path.join(args.dir, "eval", "preds.jsonl"))) if "qid" in r]
tp = os.path.join(args.dir, "timing", "raw.jsonl")
trows = [r for r in map(json.loads, open(tp)) if "setting" in r] if os.path.exists(tp) else []
ORDER = ["stock280", "stock560", "stock1120", "u_L16"] + sorted({n for r in rows for n in r["rows"] if n.startswith("ts_")})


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
    R = [r for r in rows if r["ds"] == ds and all(n in r["rows"] for n in ORDER)]
    T = {}
    for t in trows:
        if t["ds"] == ds: T.setdefault(t["setting"], {})[t["qid"]] = t["ms"]
    out = {}
    for n in ORDER:
        sc = [r["rows"][n]["anls"] for r in R]
        e = {"n": len(sc), "anls": sum(sc) / len(sc), "tokens": sum(r["rows"][n]["tokens"] for r in R) / len(R)}
        if n != REF: e["d_ref"] = boot_diff(sc, [r["rows"][REF]["anls"] for r in R])
        if n.endswith("_o"): e["d_random"] = boot_diff(sc, [r["rows"][n[:-2] + "_r"]["anls"] for r in R])
        if n.startswith("ts_p"):
            B = n.split("_p")[1].split("_")[0]
            e["d_page_stock"] = boot_diff(sc, [r["rows"][f"stock{B}"]["anls"] for r in R])
        if n == "u_L16":
            e["d_stock280"] = boot_diff(sc, [r["rows"]["stock280"]["anls"] for r in R])
        if n in T and REF in T:
            q = [k for k in T[n] if k in T[REF]]
            for st in ("pre", "vision", "llm", "total"):
                e[f"ms_{st}"] = sum(T[n][k][st] for k in q) / len(q)
            e["t_n"] = len(q)
            e["t_ratio"] = boot_ratio([T[n][k]["total"] for k in q], [T[REF][k]["total"] for k in q])
        out[n] = e
    res[ds] = out

cands = [n for n in ORDER if n.startswith("ts_")]
passing = [n for n in cands if all(res[d][n]["d_ref"][0] >= -0.015 and res[d][n]["d_ref"][1] > -0.03
                                   and "t_ratio" in res[d][n] and res[d][n]["t_ratio"][0] <= 0.85 for d in SETS)]
accurate = [n for n in cands if all(res[d][n]["d_ref"][0] >= -0.03 for d in SETS)]
saving = {n: 1 - max(res[d][n]["t_ratio"][0] for d in SETS) for n in accurate if all("t_ratio" in res[d][n] for d in SETS)}
best = max(saving, key=saving.get) if saving else None
verdict = "PASS" if passing else ("KILL" if not accurate or (best is not None and saving[best] < 0.10) else "IN BETWEEN")
f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
L = ["# Two-scale control: summary", "", f"Eval {len(rows)} questions (stock rows from gate 1), timing {len(trows)} rows. Paired bootstrap "
     f"({args.boot} resamples, 95% CI) over questions (time ratios: over pages). Time = PIL image -> first token, batch 1, mean over pages of "
     "the median of 3; the oracle's own Stock-1120 pass is not included; both encoder passes and both preprocessings are.", ""]
for ds in SETS:
    L += [f"## {ds}", "", "| Setting | n | ANLS | − Stock-1120 [CI] | oracle − random [CI] | − Stock at the page budget [CI] | image tokens | vision ms | total ms | % of Stock-1120 time [CI] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n, e in res[ds].items():
        tr = e.get("t_ratio")
        L.append(f"| {n} | {e['n']} | {e['anls']:.3f} | {f(e['d_ref']) if 'd_ref' in e else '–'} | {f(e['d_random']) if 'd_random' in e else '–'} | "
                 f"{f(e['d_page_stock']) if 'd_page_stock' in e else (('vs Stock-280 ' + f(e['d_stock280'])) if 'd_stock280' in e else '–')} | "
                 f"{e['tokens']:.0f} | {e.get('ms_vision', float('nan')):.1f} | {e.get('ms_total', float('nan')):.1f} | "
                 f"{f'{100 * tr[0]:.1f}% [{100 * tr[1]:.1f}, {100 * tr[2]:.1f}]' if tr else '–'} |")
    L.append("")
L += ["## Rule", "", f"**Verdict: {verdict}**", "", f"- passing: {passing or 'none'}", f"- within 0.03 of Stock-1120 on both sets: {accurate or 'none'}",
      (f"- best accurate setting by time saving (worse set): {best} ({100 * saving[best]:.1f}% saved)" if best else "- best accurate setting: none")]
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(L) + "\n")
json.dump({"results": res, "rule": {"verdict": verdict, "passing": passing, "accurate": accurate, "best": best, "savings": saving}},
          open(os.path.join(args.dir, "summary.json"), "w"), indent=1)
print("\n".join(L))
