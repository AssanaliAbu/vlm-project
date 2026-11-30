"""P6: paired statistics on the hidden test sets from the RRC server's per-sample score files.
Input: outputs/results/paper_p6_test/results/{docvqa,infovqa}/submit_<id>17_task_<t>_file_1.csv (downloaded by the user
from the method page; per-question ANLS as scored by the server), ids/test_ids.json (image key per question), and the
stock-line weights fixed in summary.md before any score was known. CPU only. Writes server_stats.md / .json."""
import glob, json, os, re, sys
import numpy as np
D = "outputs/results/paper_p6_test"
FILES = {  # submission id -> row; fixed by the upload order recorded in server_scores.md, checked against the means below
    "DocVQA": {"139856": "g50_p560", "139857": "stock1120_skip", "139858": "stock560_skip",
               "140031": "g100_p560", "140032": "g25_p560", "140033": "g75_p560", "140034": "stock280_skip"},  # 2026-12-01
    "InfographicVQA": {"139859": "stock1120_skip", "139860": "g50_p560", "139861": "stock560_skip",
                       # uploaded 2026-12-01 (file names carry the row as a suffix)
                       "140027": "g100_p560", "140028": "g25_p560", "140029": "g75_p560", "140030": "stock280_skip"},
}
SERVER = {"DocVQA": {"g50_p560": 0.8867, "stock1120_skip": 0.8915, "stock560_skip": 0.8694,
                     "g100_p560": 0.8914, "g25_p560": 0.8801, "g75_p560": 0.8905, "stock280_skip": 0.8059},
          "InfographicVQA": {"g50_p560": 0.6574, "stock1120_skip": 0.6365, "stock560_skip": 0.5847,
                             "g100_p560": 0.6629, "g25_p560": 0.6376, "g75_p560": 0.6628, "stock280_skip": 0.4939}}
W = {"DocVQA": {"g50_p560": 0.255, "g25_p560": 0.110, "g75_p560": 0.422, "g100_p560": 0.600},
     "InfographicVQA": {"g50_p560": 0.430, "g25_p560": 0.257, "g75_p560": 0.571, "g100_p560": 0.634}}  # weight on Stock-1120, from summary.md
SUB = {"DocVQA": "docvqa", "InfographicVQA": "infovqa"}

def load(p):
    out = {}
    for l in open(p, encoding="utf-8", newline="").read().split("\r\n")[1:]:
        if l.strip():
            f = l.split(";", 3); out[str(int(f[1]))] = float(f[2])
    return out

def boot(d, keys, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    uk, inv = np.unique(keys, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(uk)); c = np.bincount(inv, minlength=len(uk)).astype(float)
    idx = rng.integers(0, len(uk), size=(n, len(uk)))
    cl = s[idx].sum(1) / c[idx].sum(1)
    q = rng.integers(0, len(d), size=(n, len(d))); ql = d[q].mean(1)
    return (float(np.percentile(cl, 2.5)), float(np.percentile(cl, 97.5))), (float(np.percentile(ql, 2.5)), float(np.percentile(ql, 97.5)))

ids = json.load(open(f"{D}/ids/test_ids.json"))["sets"]
out, md = {}, ["# P6: paired statistics on the hidden test sets (from the server's per-sample score files)", "",
    "Per-question ANLS as scored by the RRC server (downloaded CSVs). Paired bootstrap, 2,000 resamples; binding CI = clusters over images; question-level in brackets after it. Stock line = (1 − w) × Stock-560 + w × Stock-1120 per question, w fixed from the measured test timing before any score was known.", ""]
for ds in ("DocVQA", "InfographicVQA"):
    qids = [r["qid"] for r in ids[ds]]; keys = np.array([r["img_md5"] for r in ids[ds]])
    sc = {}
    for sid, row in FILES[ds].items():
        (p,) = glob.glob(f"{D}/results/{SUB[ds]}/submit_{sid}17_task_*_file_1*.csv")
        d = load(p); assert set(d) == set(qids), (ds, sid, len(d))
        sc[row] = np.array([d[q] for q in qids])
    md += [f"## {ds} test (n = {len(qids)}, {len(set(keys))} images)", "", "| Row | mean of per-sample scores | server overall score | difference |", "|---|---|---|---|"]
    out[ds] = {"n": len(qids), "images": len(set(keys)), "rows": {}, "cmp": {}}
    for row, v in sc.items():
        m = float(v.mean()); out[ds]["rows"][row] = {"csv_mean": m, "server": SERVER[ds][row]}
        assert abs(m - SERVER[ds][row]) < 0.006, (ds, row, m)  # the file is the row it is mapped to
        md.append(f"| {row} | {m:.4f} | {SERVER[ds][row]:.4f} | {m - SERVER[ds][row]:+.4f} |")
    w = W[ds]["g50_p560"]; line = (1 - w) * sc["stock560_skip"] + w * sc["stock1120_skip"]
    md += ["", "| Comparison | difference | 95% CI, image clusters | 95% CI, questions | wins / losses (per question) |", "|---|---|---|---|---|"]
    cmps = [("g50_p560 − stock line (equal time)", sc["g50_p560"], line), ("g50_p560 − Stock-1120", sc["g50_p560"], sc["stock1120_skip"]),
            ("g50_p560 − Stock-560", sc["g50_p560"], sc["stock560_skip"]), ("Stock-1120 − Stock-560", sc["stock1120_skip"], sc["stock560_skip"])]
    for g in ("g25_p560", "g75_p560", "g100_p560"):  # rows added after the first statistics; same weights rule, same bootstrap
        if g in sc:
            wg = W[ds][g]
            cmps += [(f"{g} − stock line (equal time)", sc[g], (1 - wg) * sc["stock560_skip"] + wg * sc["stock1120_skip"]),
                     (f"{g} − Stock-1120", sc[g], sc["stock1120_skip"])]
    if "g100_p560" in sc:
        cmps += [("g50_p560 − g100_p560", sc["g50_p560"], sc["g100_p560"])]
    if "stock280_skip" in sc:
        cmps += [("Stock-560 − Stock-280", sc["stock560_skip"], sc["stock280_skip"])]
    for name, a, b in cmps:
        d = a - b; (cl, ql) = boot(d, keys)
        wl = f"{int((d > 0).sum())} / {int((d < 0).sum())}"
        out[ds]["cmp"][name] = {"diff": float(d.mean()), "ci_cluster": cl, "ci_question": ql, "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}
        md.append(f"| {name} | {d.mean():+.4f} | [{cl[0]:+.4f}, {cl[1]:+.4f}] | [{ql[0]:+.4f}, {ql[1]:+.4f}] | {wl} |")
    md.append("")
json.dump(out, open(f"{D}/server_stats.json", "w"), indent=1)
open(f"{D}/server_stats.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
