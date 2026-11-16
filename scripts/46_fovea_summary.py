"""Summary and rule for the fovea oracle gate (gate 1; rule in notes/decisions.md, "Fovea gate 1",
fixed before results). CPU only, standard library.

Reads DIR/eval/preds.jsonl (scripts/45 --mode eval) and DIR/timing/raw.jsonl (--mode timing);
writes DIR/summary.md and DIR/summary.json.
Usage: python scripts/46_fovea_summary.py --dir outputs/results/fovea_gates/gate1
"""
import argparse, json, os, random

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()

SETS = ["InfographicVQA", "DocVQA"]
REF = "stock1120"
MATCH = {"o_L4_f10": "r_L4_f10", "o_L4_f25": "r_L4_f25", "o_L4_f50": "r_L4_f50", "ob_L4_f25": "rb_L4_f25"}
CANDIDATES = ["o_L2_f25", "o_L4_f25", "o_L4_f10", "ob_L4_f25", "o_L0_f25"]   # attention oracle, L <= 4, f <= 0.30
ORDER = ["stock280", "stock560", "stock1120", "stock1120a", "u_L2", "u_L4", "u_L8", "o_L2_f25", "o_L4_f25", "o_L8_f25",
         "o_L4_f10", "o_L4_f50", "r_L4_f10", "r_L4_f25", "r_L4_f50", "ob_L4_f25", "rb_L4_f25", "o_L0_f25"]

rows = [r for r in map(json.loads, open(os.path.join(args.dir, "eval", "preds.jsonl"))) if "qid" in r]
tpath = os.path.join(args.dir, "timing", "raw.jsonl")
trows = [r for r in map(json.loads, open(tpath)) if "setting" in r] if os.path.exists(tpath) else []


def boot_diff(a, b, seed=0):
    rng, n = random.Random(seed), len(a)
    d = [x - y for x, y in zip(a, b)]
    ms = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(args.boot))
    return sum(d) / n, ms[int(0.025 * args.boot)], ms[int(0.975 * args.boot) - 1]


def boot_ratio(num, den, seed=0):
    rng, n = random.Random(seed), len(num)
    rs = []
    for _ in range(args.boot):
        idx = [rng.randrange(n) for _ in range(n)]
        rs.append(sum(num[i] for i in idx) / sum(den[i] for i in idx))
    rs.sort()
    return sum(num) / sum(den), rs[int(0.025 * args.boot)], rs[int(0.975 * args.boot) - 1]


res = {}
for ds in SETS:
    R = [r for r in rows if r["ds"] == ds]
    names = [n for n in ORDER if R and n in R[0]["rows"]]
    sc = {n: [r["rows"][n]["anls"] for r in R] for n in names}
    tok = {n: sum(r["rows"][n]["tokens"] for r in R) / len(R) for n in names}
    T = [t for t in trows if t["ds"] == ds]
    tm = {}
    for n in names:
        v = {t["qid"]: t["ms"] for t in T if t["setting"] == n}
        tm[n] = v
    out = {}
    for n in names:
        e = {"n": len(sc[n]), "anls": sum(sc[n]) / len(sc[n]), "tokens": tok[n]}
        if n != REF:
            e["d_ref"] = boot_diff(sc[n], sc[REF])
        if n in MATCH and MATCH[n] in sc:
            e["d_random"] = boot_diff(sc[n], sc[MATCH[n]])
        if n.startswith("u_"):
            e["d_stock280"] = boot_diff(sc[n], sc["stock280"])
            e["d_stock560"] = boot_diff(sc[n], sc["stock560"])
        if tm.get(n) and tm.get(REF):
            q = [k for k in tm[n] if k in tm[REF]]
            e["t_n"] = len(q)
            for st in ("pre", "vision", "llm", "total"):
                e[f"ms_{st}"] = sum(tm[n][k][st] for k in q) / len(q)
            e["t_ratio"] = boot_ratio([tm[n][k]["total"] for k in q], [tm[REF][k]["total"] for k in q])
            e["v_ratio"] = sum(tm[n][k]["vision"] for k in q) / sum(tm[REF][k]["vision"] for k in q)
        out[n] = e
    res[ds] = out

# ---- rule
def ok_pass(n):
    return all(n in res[d] and res[d][n]["d_ref"][0] >= -0.015 and res[d][n]["d_ref"][1] > -0.03
               and "t_ratio" in res[d][n] and res[d][n]["t_ratio"][0] <= 0.85 for d in SETS)


passing = [n for n in CANDIDATES if ok_pass(n)]
fovea = [n for n in ORDER if not n.startswith("stock") and all(n in res[d] for d in SETS)]
accurate = [n for n in fovea if all(res[d][n]["d_ref"][0] >= -0.03 for d in SETS)]
saving = {n: 1 - max(res[d][n]["t_ratio"][0] for d in SETS) for n in accurate if all("t_ratio" in res[d][n] for d in SETS)}
best = max(saving, key=saving.get) if saving else None
if passing:
    verdict = "PASS"
elif not accurate or (best is not None and saving[best] < 0.10):
    verdict = "KILL"
else:
    verdict = "IN BETWEEN"
rule = {"verdict": verdict, "passing": passing, "accurate_within_0.03": accurate,
        "best_accurate": best, "best_accurate_saving": saving.get(best) if best else None, "savings": saving}

f = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
lines = ["# Fovea gate 1 (oracle gate): summary", "",
         f"Eval: {len(rows)} questions; timing: {len(trows)} rows. Reference = {REF} (trimmed stock path). "
         "Paired bootstrap over questions (times: over pages), "
         f"{args.boot} resamples, 95% CI. Time = PIL image -> first token, batch 1, mean over pages of the median of the repetitions; "
         "the oracle's own Stock-1120 pass is NOT included.", ""]
for ds in SETS:
    lines += [f"## {ds}", "", "| Setting | n | ANLS | − Stock-1120 [CI] | − matching random [CI] | LLM image tokens | vision ms | total ms | % of Stock-1120 time [CI] |",
              "|---|---|---|---|---|---|---|---|---|"]
    for n, e in res[ds].items():
        tr = e.get("t_ratio")
        lines.append(f"| {n} | {e['n']} | {e['anls']:.3f} | {f(e['d_ref']) if 'd_ref' in e else '–'} | "
                     f"{f(e['d_random']) if 'd_random' in e else '–'} | {e['tokens']:.0f} | "
                     f"{e.get('ms_vision', float('nan')):.1f} | {e.get('ms_total', float('nan')):.1f} | "
                     f"{f'{100 * tr[0]:.1f}% [{100 * tr[1]:.1f}, {100 * tr[2]:.1f}]' if tr else '–'} |")
    lines += ["", "Uniform merge (f = 0) against Stock-280 / Stock-560:", ""]
    for n, e in res[ds].items():
        if n.startswith("u_"):
            lines.append(f"- {n}: − Stock-280 {f(e['d_stock280'])}; − Stock-560 {f(e['d_stock560'])}")
    lines.append("")
lines += ["## Rule", "", f"**Verdict: {verdict}**", "",
          f"- PASS candidates (attention oracle, L ≤ 4, f ≤ 0.30): {', '.join(CANDIDATES)}; passing: {passing or 'none'}",
          f"- settings within 0.03 of Stock-1120 on both sets: {accurate or 'none'}",
          f"- best accurate setting by time saving (worse of the two sets): {best} "
          f"({100 * saving[best]:.1f}% saved)" if best else "- best accurate setting: none with timing"]
open(os.path.join(args.dir, "summary.md"), "w").write("\n".join(lines) + "\n")
json.dump({"results": res, "rule": rule}, open(os.path.join(args.dir, "summary.json"), "w"), indent=1)
print("\n".join(lines))
