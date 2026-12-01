# Results

Saved outputs of the experiments in the final report (`report/`): metrics tables, plots and pointers to logs. Every number here is regenerated from the tracked run outputs under `outputs/results/` by one CPU-only command (no GPU, no model, no download; about ten seconds):

```bash
python3 scripts/make_results.py          # or: make results
```

If a user-site numpy breaks the system matplotlib, the script re-runs itself with `PYTHONNOUSERSITE=1` (same as `PYTHONNOUSERSITE=1 python3 scripts/make_results.py`). It ends with a self-check that recomputes derived quantities (time shares, stock-line interpolation, refiner statistics against the stored summaries, server scores against their record) and stops on any disagreement. `notebooks/results_overview.ipynb` displays the tables and the trade-off plot.

The report's Fig. 2 is drawn in LaTeX from the same values (pgfplots coordinates in `report/sections/results.tex`); `figures/tradeoff_validation.png` and `figures/tradeoff_validation.pdf` are the regenerated equivalent.

## Index

| Report item | File in results/ | Raw source |
|---|---|---|
| Table 1 (refiner accuracy) | `metrics_refiner.csv`, `metrics_refiner.md`, `figures/refiner_gap.png` | `outputs/results/refiner_run4/rung{140,280}/eval/rung*/preds_*.jsonl`, `outputs/results/refiner_run2/stock_next/b{280,560}/preds_*.jsonl`; stored statistics in `outputs/results/refiner_run4/rung{140,280}/summary.md` |
| Results, "Refiner Accuracy" text (gains, gap closed, CNN minus Transformer, continued training, call time, more data) | `metrics_refiner.md` | as Table 1, plus `.../eval/rung*/module_ms.json` and `outputs/results/refiner_run3/eval/` |
| Results, "Unseen Datasets" | `metrics_refiner.md` (last table) | `outputs/results/refiner_run4/rung140/transfer/`, `outputs/results/refiner_run3/transfer/rung280/` |
| Fig. 1 (method diagram) | none (no data; drawn in TikZ in `report/sections/methods.tex`) | -- |
| Fig. 2 (accuracy against time, validation) | `figures/tradeoff_validation.png`, `figures/tradeoff_validation.pdf`, `metrics_zoom_validation.csv`, `metrics_zoom_validation.md` | `outputs/results/paper_p1/summary.json` |
| Results, "Gated Zoom at Equal Time" text (validation rule, margins) | `metrics_zoom_validation.md` | `outputs/results/paper_p1/summary.json` |
| Table 2 (hidden test sets) and the "Hidden Test Sets" text | `metrics_zoom_test.csv`, `metrics_zoom_test.md` | `outputs/results/paper_p6_test/server_stats.json`, `summary.json`, `server_scores.md` |
| Results, "Ablations", and the un-pooling number of the Discussion | `metrics_ablations.md` | `outputs/results/paper_p5/`, `paper_p3/`, `paper_p4/`, `paper_p7_lookthink/`, `smoke_armA/`, `latency/`, `selector_tables/heads/`, `encoder_exit/`, `fovea_gates/unpool/` (each item names its file) |
| Discussion, time breakdown of a zoomed question | `metrics_zoom_test.md` (last table) | `outputs/results/paper_p6_test/summary.json` |
| Training and evaluation logs | `logs/README.md` | `outputs/results/*/logs*/`, `outputs/results/refiner_run4/*/train/` |

Run folders map to the findings in `notes/STATE.md`: refiner run 4 = F40 / F41, run 3 = F39 / F39b, P1 = F29, P6 = F35, P5 = F31, P3 = F32, P4 = F33, P7 = F36, encoder exit = F28, un-pooling = F21, selector heads = F15.
