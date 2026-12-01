"""Build the top-level ``results/`` folder from the tracked run outputs (CPU only, no model, no download).

Every number written here is read from a tracked result file under ``outputs/results/`` (``summary.json``,
``server_stats.json``, run summaries) or recomputed from tracked per-question prediction files with the formula
of the script that wrote the original summary (refiner: ``scripts/96_refiner4_summary.py``: seed mean, gain over
the stock row of the same batch, paired bootstrap over questions with 2,000 resamples drawn by
``numpy.random.default_rng(0)``). No report number is typed in.

Outputs (paths relative to ``--out``, default ``results``):

* ``metrics_refiner.csv`` / ``.md``          Table 1 of the report plus gains, gap closed, CNN minus Transformer.
* ``metrics_zoom_validation.csv`` / ``.md``  the points of Fig. 2 (validation, both GPUs; the figure uses the main GPU).
* ``metrics_zoom_test.csv`` / ``.md``        Table 2 of the report (hidden test sets, server scores).
* ``metrics_ablations.md``                   the ablation runs behind the report's Ablations section, with sources.
* ``figures/tradeoff_validation.png`` / ``.pdf`` and ``figures/refiner_gap.png``.
* ``logs/README.md``                         pointers to the tracked training and evaluation logs.
* ``README.md``                              index: report item -> file here -> raw source.

The hidden-test ground truth (``outputs/results/paper_p6_test/results/``) is never opened.

Usage, from the repository root::

    python3 scripts/make_results.py [--out results]

On machines where a user-site numpy breaks the system matplotlib, the script re-executes itself once with
``PYTHONNOUSERSITE=1`` (equivalent to ``PYTHONNOUSERSITE=1 python3 scripts/make_results.py``).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Sequence

if TYPE_CHECKING:  # numpy is imported lazily (after ensure_plot_env); annotations only
    import numpy as np
    from numpy.typing import ArrayLike

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "outputs" / "results"
DATASETS = ("InfographicVQA", "DocVQA")
SHORT = {"InfographicVQA": "InfoVQA", "DocVQA": "DocVQA"}
FORBIDDEN = SRC / "paper_p6_test" / "results"
REPS = 2000  # bootstrap resamples (scripts/96)
SEEDS = (0, 1, 2)
ARCH_NAME = {"conv": "CNN", "attn": "Transformer"}
NEXT_BUDGET = {140: 280, 280: 560}
ZOOM_POINTS = ("g25", "g50", "g75", "g100")
ZOOM_LABEL = {"g25": "25%", "g50": "median (50%)", "g75": "75%", "g100": "always"}
# Okabe-Ito colour-blind-safe palette
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "grey": "#999999",
}


# ----------------------------------------------------------------------------------------------------------------
# environment and generic helpers
# ----------------------------------------------------------------------------------------------------------------
def ensure_plot_env() -> None:
    """Re-execute this script with ``PYTHONNOUSERSITE=1`` if numpy / matplotlib cannot be imported together.

    On the development machine a user-site numpy 2.x shadows the system numpy 1.x that the system matplotlib
    was built against; disabling the user site fixes the import. Done at most once.
    """
    import contextlib
    import io

    try:
        with contextlib.redirect_stderr(io.StringIO()):  # numpy prints a long ABI warning before failing
            import matplotlib
            import numpy  # noqa: F401

            matplotlib.use("Agg")
            import matplotlib.pyplot  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment specific
        if os.environ.get("PYTHONNOUSERSITE"):
            raise SystemExit(f"numpy/matplotlib not importable even with PYTHONNOUSERSITE=1: {exc}")
        env = dict(os.environ, PYTHONNOUSERSITE="1")
        print(
            f"[make_results] numpy/matplotlib import failed ({type(exc).__name__}); re-running with PYTHONNOUSERSITE=1",
            file=sys.stderr,
        )
        os.execve(sys.executable, [sys.executable, *sys.argv], env)


def rel(path: Path | str) -> str:
    """Path relative to the repository root, with forward slashes."""
    p = Path(path)
    try:
        return p.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return p.as_posix()


def guard(path: Path) -> Path:
    """Refuse to touch the hidden-test ground-truth folder."""
    rp = path.resolve()
    if rp == FORBIDDEN.resolve() or FORBIDDEN.resolve() in rp.parents:
        raise RuntimeError(f"refusing to read {rel(path)} (hidden test ground truth)")
    return path


def load_json(path: Path) -> Any:
    """Read a JSON file (after the forbidden-path guard)."""
    with open(guard(path), encoding="utf-8") as fh:
        return json.load(fh)


def read_text(path: Path) -> str:
    """Read a text file (after the forbidden-path guard)."""
    return guard(path).read_text(encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    """Read a JSON-lines file."""
    with open(guard(path), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pts(x: float) -> float:
    """ANLS difference in points (x 100)."""
    return 100.0 * x


def f4(x: float | None) -> str:
    """A value with 4 decimals, or an empty string for a missing value (CSV / table cells)."""
    return "" if x is None else f"{x:.4f}"


def sgn(x: float, nd: int = 4) -> str:
    """A value with an explicit sign and `nd` decimals ('+0.0348')."""
    return f"{x:+.{nd}f}"


def ci_txt(m: float, lo: float, hi: float, nd: int = 4, scale: float = 1.0) -> str:
    """'+0.0348 [+0.0230, +0.0471]' style text."""
    return f"{m * scale:+.{nd}f} [{lo * scale:+.{nd}f}, {hi * scale:+.{nd}f}]"


def sig(lo: float, hi: float) -> bool:
    """A difference is significant when its 95% interval excludes zero (report's convention)."""
    return lo > 0 or hi < 0


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    """Write rows to CSV with a fixed column order; floats get up to 6 decimals."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: (f"{r[k]:.6f}" if isinstance(r.get(k), float) else ("" if r.get(k) is None else r[k]))
                    for k in fields
                }
            )


def md_table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    """A GitHub markdown table as a list of lines."""
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


# ----------------------------------------------------------------------------------------------------------------
# paired bootstrap of scripts/96 (copied: same resample matrix, same percentiles)
# ----------------------------------------------------------------------------------------------------------------
class Bootstrap:
    """Paired bootstrap over questions, 2,000 resamples, ``numpy.random.default_rng(0)`` per sample size."""

    def __init__(self, reps: int = REPS) -> None:
        """Set the number of resamples; numpy is imported here, after ensure_plot_env."""
        import numpy as np

        self.np = np
        self.reps = reps
        self._idx: dict[int, Any] = {}

    def idx(self, n: int) -> np.ndarray:
        """Resample matrix [reps, n] of question indices for sample size `n` (cached; same draws as scripts/96)."""
        if n not in self._idx:
            self._idx[n] = self.np.random.default_rng(0).integers(0, n, size=(self.reps, n))
        return self._idx[n]

    def ci(self, d: ArrayLike) -> tuple[float, float, float]:
        """Mean and 95% percentile interval of a per-question difference."""
        np = self.np
        d = np.asarray(d, float)
        m = d[self.idx(len(d))].mean(1)
        return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

    def ratio_ci(self, num: ArrayLike, den: ArrayLike) -> tuple[float, float, float]:
        """Ratio of means and its 95% interval (gap closed)."""
        np = self.np
        num, den = np.asarray(num, float), np.asarray(den, float)
        resample = self.idx(len(num))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = num[resample].mean(1) / den[resample].mean(1)
        return float(num.mean() / den.mean()), float(np.nanpercentile(r, 2.5)), float(np.nanpercentile(r, 97.5))


# ----------------------------------------------------------------------------------------------------------------
# refiner (Table 1, Sections "Refiner Accuracy" and "Refiner on Unseen Datasets")
# ----------------------------------------------------------------------------------------------------------------
REF4 = SRC / "refiner_run4"
REF3 = SRC / "refiner_run3"
REF2 = SRC / "refiner_run2"


def load_scores(path: Path) -> tuple[list[str], dict[str, Any], dict[str, str]]:
    """Per-question scores of every row of a scripts/40 prediction file -> (qids, {row: array}, {qid: content})."""
    import numpy as np

    recs = read_jsonl(path)
    names = list(recs[0]["rows"])
    scores = {n: np.array([r["rows"][n]["score"] for r in recs], float) for n in names}
    content = {
        r["qid"]: json.dumps({k: r.get(k) for k in ("answers", "answer", "src_id")}, sort_keys=True, default=str)
        for r in recs
    }
    return [r["qid"] for r in recs], scores, content


def seed_mean(scores: dict[str, Any], prefix: str, arch: str) -> np.ndarray:
    """Mean over the three seeds of one family (scripts/96 ``fam``); all three seeds must be present."""
    import numpy as np

    rows = [scores[f"{prefix}/{arch}:{s}"] for s in SEEDS]
    return np.mean(rows, 0)


def assert_no_diverged() -> None:
    """scripts/96 drops diverged arms from the seed mean; check that none of the reported arms diverged."""
    for p in sorted(
        list(REF4.glob("rung*/train/28k/*/best/best.json"))
        + list(REF4.glob("rung*/train/28k/*/phase1/best.json"))
        + list(REF3.glob("train/*/best/best.json"))
    ):
        arms = load_json(p)["arms"]
        bad = [k for k, v in arms.items() if v.get("diverged")]
        assert not bad, f"{rel(p)}: diverged arms {bad}; the plain seed mean would not be scripts/96's"


def refiner_tables(bs: Bootstrap) -> tuple[list[dict], dict]:
    """Table 1 rows (one per budget x dataset) and the extra refiner numbers quoted in the text."""
    rows: list[dict] = []
    extra: dict[str, Any] = {"continuation": [], "module_ms": {}, "data": [], "unseen": []}
    for budget in (140, 280):
        for ds in DATASETS:
            p = REF4 / f"rung{budget}" / "eval" / f"rung{budget}" / f"preds_{ds}.jsonl"
            q, S, C = load_scores(p)
            st = S["stock"]
            pn = REF2 / "stock_next" / f"b{NEXT_BUDGET[budget]}" / f"preds_{ds}.jsonl"
            qn, Sn, Cn = load_scores(pn)
            # pairing guard of scripts/96: identical question set and stored content
            assert sorted(q) == sorted(qn) and len(q) == len(qn), f"{ds} {budget}: next-budget question set differs"
            assert all(C[x] == Cn[x] for x in q), f"{ds} {budget}: stored content differs from the next-budget file"
            order = [qn.index(x) for x in q] if q != qn else list(range(len(q)))
            nxt = Sn["stock"][order]
            m = {a: seed_mean(S, "28kc", a) for a in ARCH_NAME}
            m1p = {a: seed_mean(S, "28k1p", a) for a in ARCH_NAME}
            row: dict[str, Any] = {
                "budget": budget,
                "dataset": ds,
                "n_questions": len(q),
                "stock_same": float(st.mean()),
                "cnn": float(m["conv"].mean()),
                "transformer": float(m["attn"].mean()),
                "stock_next": float(nxt.mean()),
                "next_budget": NEXT_BUDGET[budget],
            }
            for a, key in (("conv", "cnn"), ("attn", "tr")):
                g, lo, hi = bs.ci(m[a] - st)
                row.update({f"{key}_gain": g, f"{key}_gain_lo": lo, f"{key}_gain_hi": hi})
                r, rlo, rhi = bs.ratio_ci(m[a] - st, nxt - st)
                row.update({f"{key}_gap_closed": r, f"{key}_gap_closed_lo": rlo, f"{key}_gap_closed_hi": rhi})
                c, clo, chi = bs.ci(m[a] - m1p[a])
                extra["continuation"].append(
                    {"budget": budget, "dataset": ds, "arch": ARCH_NAME[a], "d": c, "lo": clo, "hi": chi}
                )
            d, lo, hi = bs.ci(m["conv"] - m["attn"])
            row.update({"cnn_minus_tr": d, "cnn_minus_tr_lo": lo, "cnn_minus_tr_hi": hi})
            row["source"] = f"{rel(p)}; {rel(pn)}"
            rows.append(row)
        # refiner call time (median ms of the GPU-synchronised call), converged rows of the budget's eval batch
        mm = load_json(REF4 / f"rung{budget}" / "eval" / f"rung{budget}" / "module_ms.json")
        meta = load_json(REF4 / f"rung{budget}" / "eval" / f"rung{budget}" / "meta.json")
        extra["module_ms"][budget] = {
            "gpu": meta.get("gpu"),
            **{ARCH_NAME[a]: [mm[f"28kc/{a}:{s}"]["median_ms"] for s in SEEDS] for a in ARCH_NAME},
        }
    # run 3: one pass on 27k rows minus one pass on 4k rows, CNN, same batch (earlier evaluation batch than Table 1)
    for budget in (140, 280):
        for ds in DATASETS:
            p = REF3 / "eval" / f"rung{budget}" / f"preds_{ds}.jsonl"
            _, S, _ = load_scores(p)
            d, lo, hi = bs.ci(seed_mean(S, "28k", "conv") - seed_mean(S, "4k", "conv"))
            extra["data"].append({"budget": budget, "dataset": ds, "d": d, "lo": lo, "hi": hi, "source": rel(p)})
    # unseen sets: converged refiners at 140 (run 4), one-pass checkpoints at 280 (run 3)
    for budget, path, prefix in (
        (140, REF4 / "rung140" / "transfer" / "rung140", "28kc"),
        (280, REF3 / "transfer" / "rung280", "28k"),
    ):
        for ds in ("OCRBench", "AI2D", "MMStar", "POPE"):
            p = path / f"preds_{ds}.jsonl"
            _, S, _ = load_scores(p)
            for a in ARCH_NAME:
                g, lo, hi = bs.ci(seed_mean(S, prefix, a) - S["stock"])
                extra["unseen"].append(
                    {
                        "budget": budget,
                        "dataset": ds,
                        "arch": ARCH_NAME[a],
                        "checkpoint": "converged" if prefix == "28kc" else "one pass",
                        "stock": float(S["stock"].mean()),
                        "gain": g,
                        "lo": lo,
                        "hi": hi,
                        "source": rel(p),
                    }
                )
    return rows, extra


SUMMARY_GAIN = re.compile(
    r"^- (CNN|Transformer) 28k converged \(seeds 3.*?\): gain ([+-]\d\.\d{4}) \[([+-]\d\.\d{4}), ([+-]\d\.\d{4})\]"
)
SUMMARY_GAP = re.compile(r"^  - gap closed \(stock-\d+ (\d\.\d{4})\): (-?\d+\.\d)% \[(-?\d+\.\d)%, (-?\d+\.\d)%\]")
SUMMARY_CVT = re.compile(
    r"^- CNN minus Transformer at 28k converged \(same batch\): ([+-]\d\.\d{4}) \[([+-]\d\.\d{4}), ([+-]\d\.\d{4})\]"
)
SUMMARY_HEAD = re.compile(r"^### (InfographicVQA|DocVQA): n = (\d+), stock-\d+ (\d\.\d{4})")


def check_refiner_against_summaries(rows: list[dict]) -> list[str]:
    """Compare the recomputed Table-1 statistics with the strings stored in the run-4 summary.md files.

    Returns a list of mismatch descriptions (empty when everything agrees to the stored 4 decimals / 0.1%).
    """
    problems: list[str] = []
    for budget in (140, 280):
        text = read_text(REF4 / f"rung{budget}" / "summary.md").splitlines()
        ds, last_arch, stored = None, None, {}
        for line in text:
            if mh := SUMMARY_HEAD.match(line):
                ds = mh.group(1)
                stored[(ds, "stock")] = float(mh.group(3))
                continue
            if line.startswith("#"):
                ds = None  # any other heading (e.g. the unseen sets) ends the main block of a dataset
                continue
            if ds is None:
                continue
            if mg := SUMMARY_GAIN.match(line):
                last_arch = mg.group(1)
                stored[(ds, last_arch, "gain")] = tuple(float(x) for x in mg.group(2, 3, 4))
                continue
            if (mp := SUMMARY_GAP.match(line)) and last_arch is not None and (ds, last_arch, "gap") not in stored:
                stored[(ds, last_arch, "gap")] = tuple(float(x) for x in mp.group(2, 3, 4))
                stored[(ds, "next")] = float(mp.group(1))
                last_arch = None
                continue
            if line.startswith("- ") and not SUMMARY_GAIN.match(line):
                last_arch = None
            if mc := SUMMARY_CVT.match(line):
                stored[(ds, "cvt")] = tuple(float(x) for x in mc.group(1, 2, 3))
        for r in (x for x in rows if x["budget"] == budget):
            d = r["dataset"]

            def cmp(name: str, got: Sequence[float], want: Sequence[float] | None, tol: float) -> None:
                if want is None:
                    problems.append(f"rung {budget} {d} {name}: not found in summary.md")
                elif any(abs(g - w) > tol for g, w in zip(got, want)):
                    problems.append(f"rung {budget} {d} {name}: recomputed {got} vs summary.md {want}")

            cmp(
                "stock",
                [round(r["stock_same"], 4)],
                [stored.get((d, "stock"))] if (d, "stock") in stored else None,
                1e-9,
            )
            cmp(
                "next stock",
                [round(r["stock_next"], 4)],
                [stored.get((d, "next"))] if (d, "next") in stored else None,
                1e-9,
            )
            for arch, key in (("CNN", "cnn"), ("Transformer", "tr")):
                cmp(
                    f"{arch} gain",
                    [round(r[f"{key}_gain{s}"], 4) for s in ("", "_lo", "_hi")],
                    stored.get((d, arch, "gain")),
                    1.5e-4,
                )
                cmp(
                    f"{arch} gap closed",
                    [round(100 * r[f"{key}_gap_closed{s}"], 1) for s in ("", "_lo", "_hi")],
                    stored.get((d, arch, "gap")),
                    0.15,
                )
            cmp(
                "CNN - Transformer",
                [round(r[f"cnn_minus_tr{s}"], 4) for s in ("", "_lo", "_hi")],
                stored.get((d, "cvt")),
                1.5e-4,
            )
    return problems


# ----------------------------------------------------------------------------------------------------------------
# gated zoom, validation (Fig. 2, Section "Gated Zoom at Equal Time")
# ----------------------------------------------------------------------------------------------------------------
P1 = SRC / "paper_p1" / "summary.json"


def stock_line(t: float, stock: Sequence[tuple[float, float]]) -> tuple[float, str, float]:
    """Interpolate the stock line (report Eq. for A_stock(t)) at time t from (time, accuracy) stock points.

    Returns (accuracy on the line, bracket label 'lo-hi', weight of the upper budget).
    """
    pts_ = sorted(stock)
    for (t_lo, a_lo), (t_hi, a_hi) in zip(pts_, pts_[1:]):
        if t_lo < t <= t_hi:
            lam = (t - t_lo) / (t_hi - t_lo)
            return (1 - lam) * a_lo + lam * a_hi, f"{t_lo:.1f}-{t_hi:.1f}", lam
    raise ValueError(f"time {t} outside the stock budgets")


def zoom_validation() -> tuple[list[dict], dict]:
    """Rows of Fig. 2 for both devices (a = main GPU, b = RTX A4000) and P1's verdict block."""
    d = load_json(P1)
    rows: list[dict] = []
    for dev, tdev in d["timing"].items():
        for ds in DATASETS:
            acc = d["acc"]["c"]["full"][ds]
            tset = tdev["sets"]["c"][f"full/{ds}"]
            st, ops = tset["settings"], tset["ops"]
            t1120 = st["stock1120"]["total"]
            for b in (280, 560, 1120):
                s = st[f"stock{b}"]
                rows.append(
                    {
                        "device": dev,
                        "gpu": tdev["gpu"],
                        "dataset": ds,
                        "n_questions": acc["n"],
                        "point": f"stock{b}",
                        "kind": "stock",
                        "first_look": b,
                        "threshold": "",
                        "anls": acc["rows"][f"stock{b}_skip"],
                        "time_ms": s["total"],
                        "pct_time": 100 * s["pct1120"][0],
                        "pct_time_lo": 100 * s["pct1120"][1],
                        "pct_time_hi": 100 * s["pct1120"][2],
                        "zoom_rate": None,
                        "stock_line": None,
                        "margin": None,
                        "margin_lo": None,
                        "margin_hi": None,
                        "minus_stock1120": None,
                        "minus_stock1120_lo": None,
                        "minus_stock1120_hi": None,
                        "passes_set": None,
                        "stock1120_ms": t1120,
                    }
                )
            for fl in (560, 280):
                for g in ZOOM_POINTS:
                    k = f"{g}_p{fl}"
                    o = ops[k]
                    dm = acc["diff"][f"{k} - stock1120_skip"]
                    rows.append(
                        {
                            "device": dev,
                            "gpu": tdev["gpu"],
                            "dataset": ds,
                            "n_questions": acc["n"],
                            "point": k,
                            "kind": "zoom",
                            "first_look": fl,
                            "threshold": ZOOM_LABEL[g],
                            "anls": o["anls"],
                            "time_ms": o["time_ms"],
                            "pct_time": 100 * o["pct1120"][0],
                            "pct_time_lo": 100 * o["pct1120"][1],
                            "pct_time_hi": 100 * o["pct1120"][2],
                            "zoom_rate": o["zoom_rate_eval"],
                            "stock_line": o["stockline"],
                            "margin": o["d_stockline"][0],
                            "margin_lo": o["d_stockline"][1],
                            "margin_hi": o["d_stockline"][2],
                            "minus_stock1120": dm[0],
                            "minus_stock1120_lo": dm[1],
                            "minus_stock1120_hi": dm[2],
                            "passes_set": bool(o["pass_set"]),
                            "stock1120_ms": t1120,
                            "_acc_row": acc["rows"][k],
                            "_bracket": o["bracket"],
                        }
                    )
    verdict = {dev: v for dev, v in d["rule"]["c"]["full"]["per_device"].items()}
    verdict["overall"] = d["rule"]["c"]["full"]["overall"]
    return rows, verdict


def check_zoom_validation(rows: list[dict]) -> list[str]:
    """Internal consistency of the Fig. 2 numbers."""
    problems: list[str] = []
    for r in rows:
        tag = f"{r['device']} {r['dataset']} {r['point']}"
        if abs(r["pct_time"] - 100 * r["time_ms"] / r["stock1120_ms"]) > 1e-6:
            problems.append(f"{tag}: % time != ms / stock-1120 ms")
        if r["kind"] != "zoom":
            continue
        if abs(r["anls"] - r["_acc_row"]) > 1e-12:
            problems.append(f"{tag}: timing-op ANLS differs from the accuracy table")
        stock = [
            (x["time_ms"], x["anls"])
            for x in rows
            if x["kind"] == "stock" and x["device"] == r["device"] and x["dataset"] == r["dataset"]
        ]
        line, _, _ = stock_line(r["time_ms"], stock)
        if abs(line - r["stock_line"]) > 1e-9:
            problems.append(f"{tag}: stored stock line {r['stock_line']} != interpolated {line}")
        if abs(r["margin"] - (r["anls"] - r["stock_line"])) > 1e-9:
            problems.append(f"{tag}: stored margin != ANLS - stock line")
        if r["passes_set"] != (r["margin_lo"] > 0):
            problems.append(f"{tag}: stored pass flag disagrees with the margin interval")
    return problems


# ----------------------------------------------------------------------------------------------------------------
# gated zoom, hidden test (Table 2, Section "Gated Zoom on Hidden Test Sets", Discussion time breakdown)
# ----------------------------------------------------------------------------------------------------------------
P6 = SRC / "paper_p6_test"
TEST_ROWS = ("stock280_skip", "stock560_skip", "g25_p560", "g50_p560", "g75_p560", "g100_p560", "stock1120_skip")


def zoom_test() -> tuple[list[dict], dict]:
    """Rows of Table 2 plus margins over the stock line and differences from stock 1120 (image-cluster CIs)."""
    stats = load_json(P6 / "server_stats.json")
    summ = load_json(P6 / "summary.json")
    rows: list[dict] = []
    for ds in ("DocVQA", "InfographicVQA"):
        st, tm, zs = stats[ds], summ["timing"][ds], summ["sets"][ds]
        srv = {k: v["server"] for k, v in st["rows"].items()}
        for k in TEST_ROWS:
            r: dict[str, Any] = {
                "dataset": ds,
                "row": k,
                "n_questions": st["n"],
                "images": st["images"],
                "server_anls": srv[k],
                "per_sample_mean": st["rows"][k]["csv_mean"],
                "time_ms": tm["row_ms"][k],
                "pct_time": 100 * tm["pct1120"][k],
                "stock1120_ms": tm["row_ms"]["stock1120_skip"],
                "zoom_rate": zs["zoom_rate"].get(k),
                "weight_of_stock1120": None,
                "stock_line_server": None,
                "margin_server": None,
                "margin": None,
                "margin_lo": None,
                "margin_hi": None,
                "minus_stock1120": None,
                "minus_stock1120_lo": None,
                "minus_stock1120_hi": None,
            }
            if k.startswith("g"):
                w = tm["stock_line"][k]["weight_of_upper"]
                line = (1 - w) * srv["stock560_skip"] + w * srv["stock1120_skip"]
                c1 = st["cmp"][f"{k} − stock line (equal time)"]
                c2 = st["cmp"][f"{k} − Stock-1120"]
                r.update(
                    {
                        "weight_of_stock1120": w,
                        "stock_line_server": line,
                        "margin_server": srv[k] - line,
                        "margin": c1["diff"],
                        "margin_lo": c1["ci_cluster"][0],
                        "margin_hi": c1["ci_cluster"][1],
                        "minus_stock1120": c2["diff"],
                        "minus_stock1120_lo": c2["ci_cluster"][0],
                        "minus_stock1120_hi": c2["ci_cluster"][1],
                        "_bracket": tm["stock_line"][k]["bracket"],
                    }
                )
            rows.append(r)
    timing = {
        ds: {
            "stage_ms": summ["timing"][ds]["test_stage_ms"],
            "g50_real": summ["timing"][ds]["g50_real"],
            "test_ms": summ["timing"][ds]["test_ms"],
            "zoom_rate_timed": summ["timing"][ds]["zoom_rate_timed"],
            "row_ms_rule": summ["timing"][ds]["row_ms_rule"],
            "timed": summ["timing"][ds]["test_timed"],
        }
        for ds in ("DocVQA", "InfographicVQA")
    }
    timing["source"] = summ["timing"]["source"]
    return rows, timing


SCORE_ROW = re.compile(r"^\| `(docvqa|infovqa)_([a-z0-9_]+)\.json`[^|]*\|(.*)$")


def check_zoom_test(rows: list[dict], timing: dict) -> list[str]:
    """Internal consistency of Table 2 and agreement of the server scores with server_scores.md."""
    problems: list[str] = []
    for r in rows:
        ds, k = r["dataset"], r["row"]
        tag = f"{ds} {k}"
        if abs(r["pct_time"] - 100 * r["time_ms"] / r["stock1120_ms"]) > 1e-6:
            problems.append(f"{tag}: % time != ms / stock-1120 ms")
        tm = timing[ds]["test_ms"]
        if k in ("g25_p560", "g50_p560", "g75_p560"):
            rr = r["zoom_rate"]  # zoom rate on the full test set (summary.json row_ms_rule: "test zoom rate")
            composed = (1 - rr) * tm["stock560"] + rr * tm["mt_p560"]
            if abs(composed - r["time_ms"]) > 1e-6:
                problems.append(f"{tag}: gated time != (1-r) t560 + r t_zoom")
        if k.startswith("g"):
            t560 = next(x["time_ms"] for x in rows if x["dataset"] == ds and x["row"] == "stock560_skip")
            w = (r["time_ms"] - t560) / (r["stock1120_ms"] - t560)
            if abs(w - r["weight_of_stock1120"]) > 1e-9:
                problems.append(f"{tag}: stored stock-line weight != (t - t560) / (t1120 - t560)")
            # per-sample means are offset from the server overall score by a constant (DocVQA: 0.0041); the margin
            # over the stock line and the difference from stock 1120 must therefore agree within rounding
            if abs(r["margin_server"] - r["margin"]) > 1e-3:
                problems.append(
                    f"{tag}: server-score margin {r['margin_server']:.4f} vs per-sample margin {r['margin']:.4f}"
                )
    # server scores against the authors' record in server_scores.md
    recorded: dict[tuple[str, str], float] = {}
    for line in read_text(P6 / "server_scores.md").splitlines():
        m = SCORE_ROW.match(line)
        if not m:
            continue
        cells = [c.strip() for c in m.group(3).split("|")]
        num = [c for c in cells if re.fullmatch(r"0\.\d{4}", c)]
        if num:
            recorded[("DocVQA" if m.group(1) == "docvqa" else "InfographicVQA", m.group(2))] = float(num[0])
    for r in rows:
        want = recorded.get((r["dataset"], r["row"]))
        if want is None:
            problems.append(f"{r['dataset']} {r['row']}: no score in server_scores.md")
        elif abs(want - r["server_anls"]) > 1e-9:
            problems.append(
                f"{r['dataset']} {r['row']}: server_stats.json {r['server_anls']} vs server_scores.md {want}"
            )
    return problems


# ----------------------------------------------------------------------------------------------------------------
# ablations (Section "Ablations" and two numbers of the Discussion)
# ----------------------------------------------------------------------------------------------------------------
def _rng(vals: Iterable[float], nd: int = 1) -> str:
    """'lo to hi' text of the smallest and largest value."""
    v = sorted(vals)
    return f"{v[0]:.{nd}f} to {v[-1]:.{nd}f}"


def ablations() -> tuple[list[dict], list[str]]:
    """Ablation items with regenerated values and their sources; also the list of items not regenerated."""
    items: list[dict] = []

    def add(group: str, claim: str, value: str, sources: Sequence[Path], detail: str = "") -> None:
        items.append(
            {"group": group, "claim": claim, "value": value, "detail": detail, "sources": [rel(s) for s in sources]}
        )

    # ---- P5 (500 + 500 validation questions, second host)
    p5p = SRC / "paper_p5" / "summary.json"
    p5 = load_json(p5p)
    A, B, Cc, E = p5["acc"]["A"], p5["acc"]["B"], p5["acc"]["C"], p5["acc"]["E"]

    def deltas(group: dict, keys: Iterable[str]) -> list[tuple[str, str, list[float]]]:
        return [(k, ds, group[k][ds]["d_c"]) for k in keys for ds in DATASETS]

    rc = deltas(A, ("A_rand_p280", "A_rand_p560", "A_centre_p280", "A_centre_p560"))
    add(
        "Zoom",
        "random or centred band instead of the attention band (cost, points; all significant?)",
        f"{_rng(-pts(d[0]) for _, _, d in rc)} points lost; all significant: {all(sig(d[1], d[2]) for _, _, d in rc)}",
        [p5p],
        "; ".join(f"{k} {SHORT[ds]} {ci_txt(*d, nd=1, scale=100)}" for k, ds, d in rc),
    )
    dn = deltas(Cc, ("C_d280_p280", "C_d280_p560", "C_d560_p280", "C_d560_p560"))
    add(
        "Zoom",
        "band read at budget-280 or -560 density instead of 1120 density (cost, points)",
        f"{_rng(-pts(d[0]) for _, _, d in dn)} points lost; all significant: {all(sig(d[1], d[2]) for _, _, d in dn)}",
        [p5p],
        "; ".join(f"{k} {SHORT[ds]} {ci_txt(*d, nd=1, scale=100)}" for k, ds, d in dn),
    )
    lt = deltas(A, ("A_l23_p280", "A_l35_p280", "A_l41_p280", "A_l23_p560", "A_l35_p560", "A_l41_p560")) + deltas(
        E, ("E_ts_p280", "E_ts_p560")
    )
    add(
        "Zoom",
        "another attention layer (23, 35, 41) or a two-pass zoom: largest change in ANLS (points)",
        f"at most {max(abs(pts(d[0])) for _, _, d in lt):.1f}; any significant: {any(sig(d[1], d[2]) for _, _, d in lt)}",
        [p5p],
        "; ".join(f"{k} {SHORT[ds]} {ci_txt(*d, nd=1, scale=100)}" for k, ds, d in lt),
    )
    gd = []
    for key, by_rate in p5["gate"]["gated"].items():
        for rate, sigs in by_rate.items():
            if not isinstance(sigs, dict):
                continue  # e.g. 'g50_entropy_P1_rows', a check value, not a gated row
            for s in ("maxp", "margin"):
                gd.append((key, rate, s, sigs[s]["d_vs_entropy_c"]))
    add(
        "Zoom",
        "other confidence gates (max probability, margin) against the entropy gate: largest ANLS change (points)",
        f"at most {max(abs(pts(x[3][0])) for x in gd):.1f} (over {len(gd)} gated rows)",
        [p5p],
    )
    bf = deltas(B, ("B_f50_p280", "B_f50_p560"))
    tms = p5["timing"]["a"]["sets"]
    bf_ms = [tms[ds]["settings"][k]["d_ms_vs_ref"][0] for k in ("B_f50_p280", "B_f50_p560") for ds in DATASETS]
    worst = min(bf, key=lambda x: x[2][0])
    add(
        "Zoom",
        "band twice as large (50% of the rows): any significant gain; worst cell; extra time",
        f"significant gain in any cell: {any(d[1] > 0 for _, _, d in bf)}; worst {worst[0]} {SHORT[worst[1]]} "
        f"{ci_txt(*worst[2], nd=1, scale=100)} points (significant: {sig(worst[2][1], worst[2][2])}); "
        f"extra time {_rng(bf_ms)} ms",
        [p5p],
        "; ".join(f"{k} {SHORT[ds]} {ci_txt(*d, nd=1, scale=100)}" for k, ds, d in bf),
    )
    ts_ms = [-tms[ds]["settings"][k]["d_ms_vs_ref"][0] for k in ("E_ts_p280", "E_ts_p560") for ds in DATASETS]
    add(
        "Zoom",
        "two-pass zoom against the single-prefill method, time on the second host",
        f"two-pass {_rng(ts_ms)} ms faster",
        [p5p],
    )

    # ---- hardware: P5 second host vs P1 main GPU
    mt = {
        (k, ds): 100 * tms[ds]["settings"][k]["total"] / tms[ds]["settings"]["stock1120_skip"]["total"]
        for k in ("mt_p280", "mt_p560")
        for ds in DATASETS
    }
    for (k, ds), v in mt.items():
        stored = 100 * tms[ds]["settings"][k]["pct1120"][0]
        assert abs(v - stored) < 1e-6, f"P5 {k} {ds}: % time != ms / stock-1120 ms"
    p1 = load_json(P1)
    mt_a = [
        100 * p1["timing"]["a"]["sets"]["c"][f"full/{ds}"]["settings"][k]["pct1120"][0]
        for k in ("mt_p280", "mt_p560")
        for ds in DATASETS
    ]
    add(
        "Hardware",
        "always zooming, time as % of stock 1120: second host (P5) vs main GPU (P1)",
        f"second host {_rng(mt.values())}% (from 560: {_rng(mt[('mt_p560', ds)] for ds in DATASETS)}%); "
        f"main GPU {_rng(mt_a, 0)}%",
        [p5p, P1],
        f"second host GPU: {p5['timing']['a']['gpu']}; main GPU: {p1['timing']['a']['gpu']}",
    )

    # ---- P3: other datasets, unchanged thresholds
    p3p = SRC / "paper_p3" / "summary.json"
    p3 = load_json(p3p)
    ops3 = {dev: {ds: s["ops"] for ds, s in p3["timing"][dev]["sets"]["c"].items()} for dev in p3["timing"]}
    devs = sorted(ops3)
    for ds in ("ChartQA", "TextVQA"):
        o = ops3["a"][ds]["g50_p560"]["d_stockline"]
        above_all = [
            g for g in ZOOM_POINTS for fl in (280, 560) if all(ops3[dv][ds][f"{g}_p{fl}"]["above"] for dv in devs)
        ]
        n560 = sum(all(ops3[dv][ds][f"{g}_p560"]["above"] for dv in devs) for g in ZOOM_POINTS)
        add(
            "Other data",
            f"{ds}: median point from 560 minus the stock line (main GPU); points significantly above on both GPUs",
            f"{ci_txt(*o, nd=1, scale=100)} points (significant: {sig(o[1], o[2])}); above on both GPUs: "
            f"{len(above_all)} of 8 points, {n560} of 4 from 560",
            [p3p],
        )
    pope = ops3["a"]["POPE"]
    o = pope["g50_p560"]["d_stockline"]
    below = {k: pope[k]["d_stockline"] for k in ("g75_p560", "g100_p560")}
    add(
        "Other data",
        "POPE: median point from 560 minus the stock line; 75% threshold and always zooming from 560 (main GPU)",
        f"median {ci_txt(*o, nd=1, scale=100)} (significant: {sig(o[1], o[2])}); "
        + "; ".join(f"{k} {ci_txt(*v, nd=1, scale=100)} (below: {pope[k]['below']})" for k, v in below.items()),
        [p3p],
    )

    # ---- P4: Gemma 4 E2B
    p4p = SRC / "paper_p4" / "summary.json"
    p4 = load_json(p4p)
    ov = p4["rule"]["c"]["full"]["overall"]
    ops4 = {ds: p4["timing"]["a"]["sets"]["c"][f"full/{ds}"]["ops"] for ds in DATASETS}
    below280 = all(ops4[ds][f"{g}_p280"]["d_stockline"][0] < 0 for g in ZOOM_POINTS for ds in DATASETS)
    add(
        "Other model",
        "Gemma 4 E2B (one GPU): points from 560 passing on both sets; points from 280 below the line on both sets",
        f"passing on both sets: {ov['passing_on_all_devices']} ({len([p for p in ov['passing_on_all_devices'] if p.endswith('p560')])} of 4 from 560); "
        f"all four from 280 below the line on both sets: {below280}",
        [p4p],
        "; ".join(
            f"{g}_p280 {SHORT[ds]} {ci_txt(*ops4[ds][f'{g}_p280']['d_stockline'], nd=1, scale=100)}"
            for g in ZOOM_POINTS
            for ds in DATASETS
        ),
    )

    # ---- P7: thinking on
    p7p = SRC / "paper_p7_lookthink" / "summary.json"
    p7 = load_json(p7p)
    c = p7["cmp"]["zt_p1120 - t1120"]["c"]
    skip = p7["gen"]["zt_p1120"]["no_thought_channel"] / p7["n"]
    add(
        "Thinking",
        "thinking on, zoom from 1120 minus thinking at 1120 (InfographicVQA); share of zoomed questions without a thought channel",
        f"{ci_txt(*c, nd=1, scale=100)} points (significant: {sig(c[1], c[2])}); skipped thinking on {100 * skip:.0f}%",
        [p7p],
    )

    # ---- trained additions that lost
    sm = SRC / "smoke_armA"
    pat = re.compile(r"^(\S+) - stock-140: ([+-]\d\.\d{3})\s+paired 95% CI \[([+-]\d\.\d{3}), ([+-]\d\.\d{3})\]")
    for fname, label in (
        ("summary_armB-6x6-rerun.txt", "6x6 merger (Arm B re-run)"),
        ("summary_armP-6x6.txt", "6x6 merger with retrained projector (Arm P)"),
    ):
        vals, ds = [], None
        for line in read_text(sm / fname).splitlines():
            if line.startswith("## "):
                ds = line[3:].split(" ")[0]
            if (m := pat.match(line)) and ds:
                vals.append((ds, float(m.group(2)), float(m.group(3)), float(m.group(4))))
        add(
            "Trained additions",
            f"{label} minus stock 140, full validation (points)",
            "; ".join(f"{SHORT.get(d, d)} {pts(v):+.1f} [{pts(lo):+.1f}, {pts(hi):+.1f}]" for d, v, lo, hi in vals),
            [sm / fname],
        )
    lat = read_text(SRC / "latency" / "latency.md")
    ttft = {}
    for line in lat.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 5 and cells[0] in ("stock-140", "armA-6x6"):
            ttft[cells[0]] = float(cells[4])
    add(
        "Trained additions",
        "untrained 6x6 path vs stock 140, time to first token (A40, earlier timing protocol)",
        f"6x6 {ttft['armA-6x6']:.1f} ms vs stock 140 {ttft['stock-140']:.1f} ms",
        [SRC / "latency" / "latency.md"],
    )
    hp = SRC / "selector_tables" / "heads" / "heads.json"
    heads = load_json(hp)
    vs = [-pts(r[ds]["vs_attention"]) for r in heads["results"] if not r["shuffle"] for ds in DATASETS]
    add(
        "Trained additions",
        "trained row selectors (non-shuffled heads) below the attention band (points)",
        f"{_rng(vs)} points below",
        [hp],
    )
    ep = SRC / "encoder_exit" / "summary.json"
    ex = load_json(ep)
    trained = [k for k in ex["rows"] if k.endswith("@1120") and k.split("@")[0].rstrip("0123456789") in ("cnn", "tr")]
    best = max(trained, key=lambda k: sum(ex["sets"][ds]["arms"][k]["anls"] for ds in DATASETS))
    add(
        "Trained additions",
        f"best trained encoder early exit ({best}) minus stock 1120, and its time",
        "; ".join(
            f"{SHORT[ds]} {ci_txt(*ex['sets'][ds]['arms'][best]['d_1120'], nd=1, scale=100)} points at "
            f"{100 * ex['sets'][ds]['arms'][best]['pct_1120'][0]:.1f}% of stock-1120 time"
            for ds in DATASETS
        ),
        [ep],
    )

    # ---- Discussion: finer pooling of the same features (un-pooling)
    up = SRC / "fovea_gates" / "unpool" / "summary.json"
    un = load_json(up)["results"]
    cells = [(ds, k, v["d_k3"]) for ds in DATASETS for k, v in un[ds].items() if "d_k3" in v]
    add(
        "Discussion",
        "finer pooling (k = 2 or 1 instead of 3) of the same features, against k = 3 at the same budget",
        f"{sum(d[0] < 0 for _, _, d in cells)} of {len(cells)} settings lower; significantly lower in "
        f"{sum(d[2] < 0 for _, _, d in cells)}",
        [up],
        "; ".join(f"{SHORT[ds]} {k} {ci_txt(*d, nd=1, scale=100)}" for ds, k, d in cells),
    )

    not_regen: list[str] = []
    return items, not_regen


# ----------------------------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------------------------
def plot_tradeoff(rows: list[dict], out: Path) -> list[Path]:
    """Fig. 2: ANLS against time to first token (% of stock 1120), main GPU, two panels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(6.0, 6.4), sharex=True)
    for ax, ds in zip(axes, DATASETS):
        sel = [r for r in rows if r["device"] == "a" and r["dataset"] == ds]
        stock = sorted((r for r in sel if r["kind"] == "stock"), key=lambda r: r["pct_time"])
        ax.plot(
            [r["pct_time"] for r in stock],
            [r["anls"] for r in stock],
            color=OI["black"],
            marker="s",
            ms=5,
            lw=1.5,
            label="Stock budgets and stock line",
        )
        for r in stock:
            ax.annotate(
                str(r["first_look"]),
                (r["pct_time"], r["anls"]),
                textcoords="offset points",
                xytext=(6, -10),
                fontsize=8,
            )
        for fl, col, mk in ((560, OI["blue"], "o"), (280, OI["vermillion"], "^")):
            z = sorted((r for r in sel if r["kind"] == "zoom" and r["first_look"] == fl), key=lambda r: r["pct_time"])
            ax.plot(
                [r["pct_time"] for r in z],
                [r["anls"] for r in z],
                ls="none",
                marker=mk,
                ms=6,
                color=col,
                label=f"Zoom from first look {fl}",
            )
        ax.set_ylabel("ANLS")
        ax.set_title(f"{ds} (validation, {sel[0]['n_questions']:,} questions)", fontsize=10, loc="left")
        ax.grid(True, lw=0.4, alpha=0.5)
    axes[-1].set_xlabel("Time to first token (% of stock 1120, main GPU)")
    axes[-1].set_xlim(25, 105)
    axes[-1].legend(loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout()
    paths = [out / "tradeoff_validation.png", out / "tradeoff_validation.pdf"]
    fig.savefig(paths[0], dpi=200, metadata={"Software": None})
    fig.savefig(paths[1], metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    plt.close(fig)
    return paths


def plot_refiner(rows: list[dict], out: Path) -> Path:
    """Grouped bar chart of Table 1 (ANLS, mean of three seeds)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = (
        ("stock_same", "Stock, same budget", OI["grey"], ""),
        ("cnn", "CNN refiner", OI["blue"], ""),
        ("transformer", "Transformer refiner", OI["orange"], "//"),
        ("stock_next", "Stock, next budget", OI["black"], ""),
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6), sharey=False)
    width = 0.2
    for ax, budget in zip(axes, (140, 280)):
        sel = [next(r for r in rows if r["budget"] == budget and r["dataset"] == ds) for ds in DATASETS]
        for i, (key, label, col, hatch) in enumerate(series):
            xs = [j + (i - 1.5) * width for j in range(len(DATASETS))]
            vals = [r[key] for r in sel]
            bars = ax.bar(xs, vals, width, color=col, edgecolor="black", lw=0.5, hatch=hatch, label=label)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.005,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    rotation=90,
                )
        ax.set_xticks(range(len(DATASETS)))
        ax.set_xticklabels([SHORT[d] for d in DATASETS])
        ax.set_title(f"Budget {budget} (next budget {NEXT_BUDGET[budget]})", fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("ANLS (mean of 3 seeds)")
        ax.grid(True, axis="y", lw=0.4, alpha=0.5)
    axes[0].legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    path = out / "refiner_gap.png"
    fig.savefig(path, dpi=200, metadata={"Software": None})
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------------------------------------------
# writers
# ----------------------------------------------------------------------------------------------------------------
REFINER_FIELDS = [
    "budget",
    "dataset",
    "n_questions",
    "stock_same",
    "cnn",
    "transformer",
    "next_budget",
    "stock_next",
    "cnn_gain",
    "cnn_gain_lo",
    "cnn_gain_hi",
    "tr_gain",
    "tr_gain_lo",
    "tr_gain_hi",
    "cnn_gap_closed",
    "cnn_gap_closed_lo",
    "cnn_gap_closed_hi",
    "tr_gap_closed",
    "tr_gap_closed_lo",
    "tr_gap_closed_hi",
    "cnn_minus_tr",
    "cnn_minus_tr_lo",
    "cnn_minus_tr_hi",
    "source",
]


def write_refiner(out: Path, rows: list[dict], extra: dict) -> None:
    """Write metrics_refiner.csv and metrics_refiner.md (Table 1, gains, continuation, timing, unseen sets)."""
    write_csv(out / "metrics_refiner.csv", rows, REFINER_FIELDS)
    L = [
        '# Refiner accuracy (report Table 1 and Section "Refiner Accuracy")',
        "",
        "ANLS on the 2,000-question validation subsets (InfographicVQA first 2,000; DocVQA every second question, first "
        "2,000), mean of three seeds, converged checkpoints (lowest held-out KL over both training phases). Recomputed from "
        "the tracked per-question prediction files with the statistics of `scripts/96_refiner4_summary.py` (paired bootstrap "
        "over questions, 2,000 resamples, `numpy.random.default_rng(0)`), and checked against the stored "
        "`outputs/results/refiner_run4/rung{140,280}/summary.md`. The next-budget row comes from a separate run on the same "
        "questions (`outputs/results/refiner_run2/stock_next/`).",
        "",
        "## Table 1",
        "",
    ]
    hdr = ["Row", "Budget 140 InfoVQA", "Budget 140 DocVQA", "Budget 280 InfoVQA", "Budget 280 DocVQA"]
    get = {(r["budget"], r["dataset"]): r for r in rows}
    order = [(b, d) for b in (140, 280) for d in DATASETS]
    tab = []
    for key, label in (
        ("stock_same", "Stock, same budget"),
        ("cnn", "CNN"),
        ("transformer", "Transformer"),
        ("stock_next", "Stock, next budget"),
    ):
        tab.append([label] + [f"{get[o][key]:.3f}" for o in order])
    L += md_table(hdr, tab)
    L += ["", "## Gains, gap closed and CNN minus Transformer (points of ANLS x 100, 95% interval)", ""]
    tab = []
    for key, label in (
        ("cnn_gain", "CNN minus stock"),
        ("tr_gain", "Transformer minus stock"),
        ("cnn_minus_tr", "CNN minus Transformer"),
    ):
        tab.append(
            [label] + [ci_txt(get[o][key], get[o][f"{key}_lo"], get[o][f"{key}_hi"], nd=1, scale=100) for o in order]
        )
    for key, label in (
        ("cnn_gap_closed", "CNN share of the gap closed (%)"),
        ("tr_gap_closed", "Transformer share of the gap closed (%)"),
    ):
        tab.append(
            [label]
            + [
                f"{100 * get[o][key]:.1f} [{100 * get[o][f'{key}_lo']:.1f}, {100 * get[o][f'{key}_hi']:.1f}]"
                for o in order
            ]
        )
    L += md_table(hdr, tab)
    L += [
        "",
        "Gap closed = (A_refiner - A_R) / (A_2R - A_R) on the same questions (mean of three seeds).",
        "",
        "## Continued training (converged minus one-pass checkpoint, same batch, points)",
        "",
    ]
    cont = {(c["budget"], c["dataset"], c["arch"]): c for c in extra["continuation"]}
    tab = [
        [arch]
        + [
            ci_txt(cont[(b, d, arch)]["d"], cont[(b, d, arch)]["lo"], cont[(b, d, arch)]["hi"], nd=1, scale=100)
            for b, d in order
        ]
        for arch in ("CNN", "Transformer")
    ]
    L += md_table(hdr, tab)
    L += [
        "",
        "## Refiner call time (median ms of the GPU-synchronised call, converged checkpoints, seeds 0 / 1 / 2)",
        "",
    ]
    tab = []
    for b, v in extra["module_ms"].items():
        for arch in ("CNN", "Transformer"):
            tab.append([b, v["gpu"], arch, " / ".join(f"{x:.2f}" for x in v[arch])])
    L += md_table(["Budget", "GPU", "Refiner", "median ms"], tab)
    L += [
        "",
        "## More data: one pass on 27k rows minus one pass on 4k rows, CNN (refiner run 3, an earlier evaluation batch, points)",
        "",
    ]
    dat = {(x["budget"], x["dataset"]): x for x in extra["data"]}
    L += md_table(hdr[1:], [[ci_txt(dat[o]["d"], dat[o]["lo"], dat[o]["hi"], nd=1, scale=100) for o in order]])
    L += [
        "",
        "Source: `outputs/results/refiner_run3/eval/rung{140,280}/preds_*.jsonl` (rows `28k/conv:*` and `4k/conv:*`).",
        "",
        '## Unseen datasets (report Section "Refiner on Unseen Datasets"; gain over stock, points)',
        "",
        "Budget 140: converged checkpoints (run 4). Budget 280: one-pass checkpoints (run 3; one Transformer seed equals stock).",
        "",
    ]
    tab = []
    for u in extra["unseen"]:
        tab.append(
            [
                u["budget"],
                u["checkpoint"],
                u["dataset"],
                u["arch"],
                f"{u['stock']:.4f}",
                ci_txt(u["gain"], u["lo"], u["hi"], nd=1, scale=100),
                "yes" if sig(u["lo"], u["hi"]) else "no",
            ]
        )
    L += md_table(["Budget", "Checkpoint", "Dataset", "Refiner", "Stock", "Gain [95% CI]", "Significant"], tab)
    L += [
        "",
        "Sources: " + ", ".join(f"`{s}`" for s in sorted({u["source"].rsplit("/", 1)[0] for u in extra["unseen"]})),
        "",
    ]
    (out / "metrics_refiner.md").write_text("\n".join(L), encoding="utf-8")


ZV_FIELDS = [
    "device",
    "gpu",
    "dataset",
    "n_questions",
    "point",
    "kind",
    "first_look",
    "threshold",
    "anls",
    "time_ms",
    "pct_time",
    "pct_time_lo",
    "pct_time_hi",
    "zoom_rate",
    "stock_line",
    "margin",
    "margin_lo",
    "margin_hi",
    "minus_stock1120",
    "minus_stock1120_lo",
    "minus_stock1120_hi",
    "passes_set",
    "stock1120_ms",
]


def write_zoom_validation(out: Path, rows: list[dict], verdict: dict) -> None:
    """Write metrics_zoom_validation.csv and .md (Fig. 2 points per device, the pre-registered rule)."""
    write_csv(out / "metrics_zoom_validation.csv", rows, ZV_FIELDS)
    L = [
        '# Gated zoom on the full validation sets (report Fig. 2 and Section "Gated Zoom at Equal Time")',
        "",
        "Source: `outputs/results/paper_p1/summary.json` (scheme c: bootstrap over images, binding). Times: mean over 300 "
        "timed questions per set of the median of 3 runs, time to first token as % of stock 1120 on the same device. "
        "Margin = ANLS minus the stock line interpolated at the point's time. Zoom points: thresholds set for zoom rates "
        "of 25, 50 and 75% on training questions, then zoom on every question. Device a = main GPU (Fig. 2), "
        "device b = RTX A4000.",
        "",
    ]
    for dev in ("a", "b"):
        sel = [r for r in rows if r["device"] == dev]
        L += [f"## Device {dev}: {sel[0]['gpu']}", ""]
        for ds in DATASETS:
            s = [r for r in sel if r["dataset"] == ds]
            t = next(r["stock1120_ms"] for r in s)
            L += [f"### {ds} ({s[0]['n_questions']:,} questions; stock 1120 = {t:.1f} ms)", ""]
            tab = []
            for r in s:
                if r["kind"] == "stock":
                    tab.append(
                        [f"Stock {r['first_look']}", "", f"{r['anls']:.4f}", f"{r['pct_time']:.1f}", "", "", "", ""]
                    )
                else:
                    tab.append(
                        [
                            f"Zoom from {r['first_look']}, {r['threshold']}",
                            f"{r['zoom_rate']:.3f}",
                            f"{r['anls']:.4f}",
                            f"{r['pct_time']:.1f}",
                            f"{r['stock_line']:.4f}",
                            ci_txt(r["margin"], r["margin_lo"], r["margin_hi"], nd=1, scale=100),
                            ci_txt(
                                r["minus_stock1120"], r["minus_stock1120_lo"], r["minus_stock1120_hi"], nd=1, scale=100
                            ),
                            "yes" if r["passes_set"] else "no",
                        ]
                    )
            L += md_table(
                [
                    "Point",
                    "zoom rate",
                    "ANLS",
                    "% time",
                    "stock line",
                    "margin, points [CI]",
                    "minus stock 1120, points [CI]",
                    "significantly above line",
                ],
                tab,
            ) + [""]
    L += ["## Pre-registered rule (as stored)", ""]
    for dev in ("a", "b"):
        v = verdict[dev]
        L.append(
            f"- device {dev}: {v['verdict']}; points passing on both sets: {', '.join(v['passing_points'])} "
            f"({len(v['passing_points'])} of 8)"
        )
    L.append(
        f"- overall: {verdict['overall']['verdict']}; passing on all devices: "
        f"{', '.join(verdict['overall']['passing_on_all_devices'])}"
    )
    L.append("")
    (out / "metrics_zoom_validation.md").write_text("\n".join(L), encoding="utf-8")


ZT_FIELDS = [
    "dataset",
    "row",
    "n_questions",
    "images",
    "server_anls",
    "per_sample_mean",
    "time_ms",
    "pct_time",
    "stock1120_ms",
    "zoom_rate",
    "weight_of_stock1120",
    "stock_line_server",
    "margin_server",
    "margin",
    "margin_lo",
    "margin_hi",
    "minus_stock1120",
    "minus_stock1120_lo",
    "minus_stock1120_hi",
]


def write_zoom_test(out: Path, rows: list[dict], timing: dict) -> None:
    """Write metrics_zoom_test.csv and .md (Table 2, margins over the stock line, time breakdown)."""
    write_csv(out / "metrics_zoom_test.csv", rows, ZT_FIELDS)
    lab = {
        "stock280_skip": "Stock 280",
        "stock560_skip": "Stock 560",
        "g25_p560": "Zoom, 25%",
        "g50_p560": "Zoom, median",
        "g75_p560": "Zoom, 75%",
        "g100_p560": "Zoom, always",
        "stock1120_skip": "Stock 1120",
    }
    L = [
        '# Hidden test sets (report Table 2 and Section "Gated Zoom on Hidden Test Sets")',
        "",
        "Sources: `outputs/results/paper_p6_test/server_stats.json` (server scores, per-sample statistics with image-cluster "
        "bootstrap intervals), `outputs/results/paper_p6_test/summary.json` (test timing, zoom rates), "
        "`outputs/results/paper_p6_test/server_scores.md` (the scores as recorded from the server; cross-checked). "
        f"Timing: {timing['source']}; {timing['DocVQA']['timed']} timed questions per set. "
        "Zoom: first look at 560. A gated point's time is (1 - r) t560 + r t_zoom, with t560 and t_zoom (always zoom) "
        "measured on the timed questions and r the zoom rate on the full test set (the r column).",
        "",
        "## Table 2",
        "",
    ]
    tab = []
    for k in TEST_ROWS:
        cells = [lab[k]]
        for ds in ("DocVQA", "InfographicVQA"):
            r = next(x for x in rows if x["dataset"] == ds and x["row"] == k)
            cells += [
                f"{r['server_anls']:.4f}",
                f"{r['pct_time']:.1f}",
                "--" if r["zoom_rate"] is None else f"{r['zoom_rate']:.2f}",
            ]
        tab.append(cells)
    L += md_table(
        ["Row", "DocVQA ANLS", "DocVQA % time", "DocVQA r", "InfoVQA ANLS", "InfoVQA % time", "InfoVQA r"], tab
    )
    L += [""]
    for ds in ("DocVQA", "InfographicVQA"):
        t = next(x for x in rows if x["dataset"] == ds)
        L.append(
            f"- {ds}: {t['n_questions']:,} test questions, {t['images']:,} images; stock 1120 = {t['stock1120_ms']:.1f} ms."
        )
    L += [
        "",
        "## Margins over the stock line and differences from stock 1120 (points, 95% image-cluster interval)",
        "",
        "Server-score margin: server ANLS minus (1 - w) x stock 560 + w x stock 1120, w fixed from the measured test time "
        "before any score. Interval columns: per-sample scores of the server (their mean differs from the server's overall "
        "score by a constant on DocVQA, so the differences agree).",
        "",
    ]
    tab = []
    for ds in ("DocVQA", "InfographicVQA"):
        for r in (x for x in rows if x["dataset"] == ds and x["row"].startswith("g")):
            tab.append(
                [
                    ds,
                    lab[r["row"]],
                    f"{r['weight_of_stock1120']:.3f}",
                    f"{r['stock_line_server']:.4f}",
                    f"{pts(r['margin_server']):+.1f}",
                    ci_txt(r["margin"], r["margin_lo"], r["margin_hi"], nd=1, scale=100),
                    "yes" if sig(r["margin_lo"], r["margin_hi"]) else "no",
                    ci_txt(r["minus_stock1120"], r["minus_stock1120_lo"], r["minus_stock1120_hi"], nd=1, scale=100),
                    "yes" if sig(r["minus_stock1120_lo"], r["minus_stock1120_hi"]) else "no",
                ]
            )
    L += md_table(
        [
            "Set",
            "Point",
            "w (stock 1120)",
            "stock line (server)",
            "margin (server scores)",
            "margin [CI] (per-sample)",
            "significant",
            "minus stock 1120 [CI]",
            "significant",
        ],
        tab,
    )
    L += ["", "## Time breakdown on the test timing sample (report Discussion; ms, main GPU)", ""]
    tab = []
    for ds in ("InfographicVQA", "DocVQA"):
        sg = timing[ds]["stage_ms"]
        z = sg["mt_p560"]
        tab.append(
            [
                ds,
                f"{sg['stock560']['total']:.1f}",
                f"{sg['stock1120']['total']:.1f}",
                f"{z['total']:.1f}",
                f"{z['pre'] + z['vision'] + z['llm'] - sg['stock560']['total']:+.1f}",
                f"{z['band_pre']:.1f}",
                f"{z['band_vision']:.1f}",
                f"{z['llm2']:.1f}",
                f"{z['total'] - (z['pre'] + z['vision'] + z['llm'] + z['band_pre'] + z['band_vision'] + z['llm2']):.1f}",
                f"{timing[ds]['g50_real']['real_ms']:.1f}",
            ]
        )
    L += md_table(
        [
            "Set",
            "stock 560",
            "stock 1120",
            "zoomed question",
            "first look minus stock 560",
            "band preprocessing",
            "band encoding",
            "LLM on appended turn",
            "elsewhere",
            "real gated run, median point",
        ],
        tab,
    )
    L += ["", f"Gated-time rule (as stored): {timing['DocVQA']['row_ms_rule']}.", ""]
    (out / "metrics_zoom_test.md").write_text("\n".join(L), encoding="utf-8")


def write_ablations(out: Path, items: list[dict], not_regen: list[str]) -> None:
    """Write metrics_ablations.md: one line per ablation item with its source files, then the items not regenerated."""
    L = [
        "# Ablations (the runs behind the report's Ablations section and Discussion)",
        "",
        "This table lists more than the report quotes: for space the report gives only part of these numbers. "
        "Each value is read from the listed tracked file (points = ANLS x 100; intervals are 95% bootstrap intervals as "
        "stored; significant = interval excludes 0). Zoom ablations: 500 + 500 validation questions, times on 100 + 100 "
        "questions on the second host.",
        "",
    ]
    group = None
    for it in items:
        if it["group"] != group:
            group = it["group"]
            L += ["", f"## {group}", ""] if L[-1] != "" else [f"## {group}", ""]
        L.append(f"- **{it['claim']}**: {it['value']}")
        if it["detail"]:
            L.append(f"  - details: {it['detail']}")
        L.append("  - source: " + ", ".join(f"`{s}`" for s in it["sources"]))
    L += ["", "## Not regenerated", ""]
    L += (
        [f"- {x}" for x in not_regen]
        if not_regen
        else ["- none: every ablation number of the section has a tracked source above."]
    )
    L.append("")
    (out / "metrics_ablations.md").write_text("\n".join(L), encoding="utf-8")


LOG_RUNS = [
    (
        "Table 1, refiner run 4, budget 140 (training and evaluation)",
        "refiner_run4/rung140",
        [
            "logs/train_28k.log",
            "logs/eval.log",
            "logs/transfer.log",
            "logs/summary.log",
            "logs/pipeline.log",
            "train/28k/rung140_t560/phase1/train_log.jsonl",
            "train/28k/rung140_t560/phase1/val_log.jsonl",
            "train/28k/rung140_t560/train_log.jsonl",
            "train/28k/rung140_t560/val_log.jsonl",
        ],
    ),
    (
        "Table 1, refiner run 4, budget 280 (training and evaluation)",
        "refiner_run4/rung280",
        [
            "logs/train_28k.log",
            "logs/eval.log",
            "logs/summary.log",
            "logs/pipeline.log",
            "train/28k/rung280_t1120/phase1/train_log.jsonl",
            "train/28k/rung280_t1120/phase1/val_log.jsonl",
            "train/28k/rung280_t1120/train_log.jsonl",
            "train/28k/rung280_t1120/val_log.jsonl",
        ],
    ),
    (
        "Table 1, next-budget stock rows (refiner run 2)",
        "refiner_run2",
        ["logs/eval_stock_next_b280.log", "logs/eval_stock_next_b560.log"],
    ),
    ("Refiner run 3 (one pass, 27k vs 4k rows; unseen sets at 280)", "refiner_run3", ["logs"]),
    (
        "Fig. 2, gated zoom validation, main GPU (device a)",
        "paper_p1",
        ["logs_a/calib.log", "logs_a/thresholds.log", "logs_a/eval.log", "logs_a/timing.log", "logs_a/selftest.log"],
    ),
    ("Fig. 2, gated zoom validation, RTX A4000 (device b)", "paper_p1", ["logs_b/timing.log", "logs_b/selftest.log"]),
    (
        "Table 2, hidden test sets",
        "paper_p6_test",
        ["logs/eval.log", "logs/timing.log", "logs/ids.log", "logs/summary.log", "logs/smoke.log"],
    ),
    ("Ablations, zoom (P5)", "paper_p5", ["logs/eval.log", "logs/timing.log", "logs/summary.log"]),
    (
        "Ablations, other datasets (P3)",
        "paper_p3",
        [
            "logs_a/eval_chartqa.log",
            "logs_a/eval_textvqa_r2.log",
            "logs_a/eval_pope_r2.log",
            "logs_a/timing_r2.log",
            "logs_b/timing.log",
        ],
    ),
    ("Ablations, Gemma 4 E2B (P4)", "paper_p4", ["logs_a/eval.log", "logs_a/timing.log", "logs_a/calib.log"]),
    ("Ablations, thinking on (P7)", "paper_p7_lookthink", ["logs/eval.log"]),
    ("Ablations, encoder early exit", "encoder_exit", ["logs/train.log", "logs/eval.log", "logs/timing.log"]),
]


def human(n: float) -> str:
    """A byte count as text with a binary unit ('512 B', '1.5 KB', '2.0 MB', '1.1 GB')."""
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def write_logs_readme(out: Path) -> list[str]:
    """Table of tracked log files of the reported runs (pointers only; nothing is copied)."""
    missing: list[str] = []
    L = [
        "# Logs of the reported runs",
        "",
        "Pointers to the tracked training and evaluation logs (nothing is copied here). Paths are relative to the "
        "repository root. Every run folder also holds `pipeline.log` (job order) and, except refiner run 2 "
        "(`outputs/results/refiner_run2/logs/`), `env.log` (software versions).",
        "",
    ]
    tab = []
    for label, folder, files in LOG_RUNS:
        for f in files:
            p = SRC / folder / f
            if not p.exists():
                missing.append(rel(p))
                continue
            size = sum(x.stat().st_size for x in p.rglob("*") if x.is_file()) if p.is_dir() else p.stat().st_size
            tab.append([label, f"`{rel(p)}" + ("/`" if p.is_dir() else "`"), human(size)])
    L += md_table(["Run", "Log", "Size"], tab)
    L.append("")
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text("\n".join(L), encoding="utf-8")
    return missing


def write_index(out: Path) -> None:
    """Write README.md of the results folder: how to regenerate it and the index report item -> file -> raw source."""
    L = [
        "# Results",
        "",
        "Saved outputs of the experiments in the final report: metrics tables, plots and pointers to logs. "
        "Every number here is regenerated from the tracked run outputs under `outputs/results/` by one CPU-only command "
        "(no GPU, no model, no download; about ten seconds):",
        "",
        "```bash",
        "python3 scripts/make_results.py          # or: make results",
        "```",
        "",
        "If a user-site numpy breaks the system matplotlib, the script re-runs itself with `PYTHONNOUSERSITE=1` "
        "(same as `PYTHONNOUSERSITE=1 python3 scripts/make_results.py`). It ends with a self-check that recomputes "
        "derived quantities (time shares, stock-line interpolation, refiner statistics against the stored summaries, "
        "server scores against their record) and stops on any disagreement. `notebooks/results_overview.ipynb` "
        "displays the tables and the trade-off plot.",
        "",
        "The report's Fig. 2 plots the same values; `figures/tradeoff_validation.png` and "
        "`figures/tradeoff_validation.pdf` are the regenerated figure.",
        "",
        "## Index",
        "",
    ]
    rows = [
        [
            "Table 1 (refiner accuracy)",
            "`metrics_refiner.csv`, `metrics_refiner.md`, `figures/refiner_gap.png`",
            "`outputs/results/refiner_run4/rung{140,280}/eval/rung*/preds_*.jsonl`, `outputs/results/refiner_run2/stock_next/b{280,560}/preds_*.jsonl`; stored statistics in `outputs/results/refiner_run4/rung{140,280}/summary.md`",
        ],
        [
            'Results, "Refiner Accuracy" text (gains, gap closed, CNN minus Transformer, continued training, call time, more data)',
            "`metrics_refiner.md`",
            "as Table 1, plus `.../eval/rung*/module_ms.json` and `outputs/results/refiner_run3/eval/`",
        ],
        [
            'Results, "Refiner on Unseen Datasets"',
            "`metrics_refiner.md` (last table)",
            "`outputs/results/refiner_run4/rung140/transfer/`, `outputs/results/refiner_run3/transfer/rung280/`",
        ],
        ["Fig. 1 (method diagram)", "none (a method diagram, no data)", "--"],
        [
            "Fig. 2 (accuracy against time, validation)",
            "`figures/tradeoff_validation.png`, `figures/tradeoff_validation.pdf`, `metrics_zoom_validation.csv`, `metrics_zoom_validation.md`",
            "`outputs/results/paper_p1/summary.json`",
        ],
        [
            'Results, "Gated Zoom at Equal Time" text (validation rule, margins)',
            "`metrics_zoom_validation.md`",
            "`outputs/results/paper_p1/summary.json`",
        ],
        [
            'Table 2 (hidden test sets) and the "Gated Zoom on Hidden Test Sets" text',
            "`metrics_zoom_test.csv`, `metrics_zoom_test.md`",
            "`outputs/results/paper_p6_test/server_stats.json`, `summary.json`, `server_scores.md`",
        ],
        [
            'Results, "Ablations", and the un-pooling number of the Discussion',
            "`metrics_ablations.md`",
            "`outputs/results/paper_p5/`, `paper_p3/`, `paper_p4/`, `paper_p7_lookthink/`, `smoke_armA/`, `latency/`, `selector_tables/heads/`, `encoder_exit/`, `fovea_gates/unpool/` (each item names its file)",
        ],
        [
            "Discussion, time breakdown of a zoomed question",
            "`metrics_zoom_test.md` (last table)",
            "`outputs/results/paper_p6_test/summary.json`",
        ],
        [
            "Training and evaluation logs",
            "`logs/README.md`",
            "`outputs/results/*/logs*/`, `outputs/results/refiner_run4/*/train/`",
        ],
    ]
    L += md_table(["Report item", "File in results/", "Raw source"], rows)
    L += [
        "",
        "Every run folder under `outputs/results/` is described in `outputs/README.md` (experiment, and whether and "
        "where it feeds the report); the pass rules, each written before the run it governs, are in "
        "`notes/pass_rules.md`.",
        "",
    ]
    (out / "README.md").write_text("\n".join(L), encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------
# self-check and main
# ----------------------------------------------------------------------------------------------------------------
def self_check(ref_rows: list[dict], zv_rows: list[dict], zt_rows: list[dict], timing: dict, out: Path) -> list[str]:
    """Collect every internal-consistency problem; an empty list means all checks passed."""
    problems = check_refiner_against_summaries(ref_rows)
    for r in ref_rows:
        tag = f"refiner {r['budget']} {r['dataset']}"
        if (
            abs(r["cnn"] - r["stock_same"] - r["cnn_gain"]) > 1e-12
            or abs(r["transformer"] - r["stock_same"] - r["tr_gain"]) > 1e-12
        ):
            problems.append(f"{tag}: refiner ANLS != stock + gain")
        if abs(r["cnn_gap_closed"] - r["cnn_gain"] / (r["stock_next"] - r["stock_same"])) > 1e-9:
            problems.append(f"{tag}: gap closed != gain / (next - stock)")
        if abs(r["cnn_minus_tr"] - (r["cnn"] - r["transformer"])) > 1e-12:
            problems.append(f"{tag}: CNN - Transformer inconsistent")
        if not r["stock_same"] < r["stock_next"]:
            problems.append(f"{tag}: next budget not above the same budget")
    problems += check_zoom_validation(zv_rows)
    problems += check_zoom_test(zt_rows, timing)
    # the CSV files must reproduce the in-memory numbers after a round trip
    for name, rows, key in (
        ("metrics_refiner.csv", ref_rows, "cnn"),
        ("metrics_zoom_validation.csv", zv_rows, "anls"),
        ("metrics_zoom_test.csv", zt_rows, "server_anls"),
    ):
        with open(out / name, encoding="utf-8") as fh:
            back = list(csv.DictReader(fh))
        if len(back) != len(rows) or any(abs(float(b[key]) - r[key]) > 1e-6 for b, r in zip(back, rows)):
            problems.append(f"{name}: CSV round trip differs")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Build ``results/``; returns 0 on success, 1 if a self-check fails."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--out", default="results", help="output folder (relative paths are taken from the repository root)"
    )
    args = ap.parse_args(argv)
    ensure_plot_env()
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    (out / "figures").mkdir(parents=True, exist_ok=True)

    assert_no_diverged()
    bs = Bootstrap()
    ref_rows, ref_extra = refiner_tables(bs)
    write_refiner(out, ref_rows, ref_extra)
    zv_rows, verdict = zoom_validation()
    write_zoom_validation(out, zv_rows, verdict)
    zt_rows, timing = zoom_test()
    write_zoom_test(out, zt_rows, timing)
    items, not_regen = ablations()
    write_ablations(out, items, not_regen)
    figs = plot_tradeoff(zv_rows, out / "figures") + [plot_refiner(ref_rows, out / "figures")]
    missing_logs = write_logs_readme(out / "logs")
    write_index(out)

    problems = self_check(ref_rows, zv_rows, zt_rows, timing, out)
    problems += [f"log file listed but missing: {m}" for m in missing_logs]
    written = sorted(p for p in out.rglob("*") if p.is_file())
    print(
        f"[make_results] wrote {len(written)} files to {rel(out)}/ ({human(sum(p.stat().st_size for p in written))}):"
    )
    for p in written:
        print(f"  {rel(p)}")
    print(f"[make_results] figures: {', '.join(rel(f) for f in figs)}")
    if problems:
        print(f"[make_results] SELF-CHECK FAILED ({len(problems)} problem(s)):", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    n_checks = len(ref_rows) * 10 + len(zv_rows) + len(zt_rows)
    print(
        f"[make_results] self-check passed ({n_checks}+ consistency checks; refiner statistics equal the stored summaries)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
