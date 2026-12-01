# scripts/

Map from each part of the final report to the code that produced it. The numbered
scripts are the frozen record of the runs: result logs cite the commit they ran from, so they are not reformatted or
renamed. Every reported GPU run can be repeated through a config in [configs/](../configs/README.md) with
`python3 scripts/run_config.py configs/<file>.yaml [--only <step>]`. Output folders are under `outputs/results/` (index:
[outputs/README.md](../outputs/README.md)); a rerun through a config writes to `outputs/repro/` instead.

Comments inside the numbered scripts and the shell pipelines are part of the frozen record of the runs and sometimes
cite the authors' working notes (`notes/decisions.md`, `notes/STATE.md`, finding ids such as "F29",
`notes/results_log.md`, `notes/budget.md`, `CLAUDE.md`), which are not part of the repository. The pass rules that
the reported results rely on are quoted in [notes/pass_rules.md](../notes/pass_rules.md), the model facts are in
[notes/gemma4_internals.md](../notes/gemma4_internals.md), and the results in [results/](../results/README.md) and
`outputs/results/`. Where a comment cites "rule N" or "hard rule N", it means the authors' project rules: (1) Gemma's weights stay frozen; (2) a trained module must equal the stock model at initialisation; (3) compared arms differ only in the module under test; (4) no test leakage, training images de-duplicated against the evaluation sets; (5) thinking mode off everywhere; (6) `max_soft_tokens` set explicitly on every processor call; (7) a spending cap with a dry run and a cost estimate before each paid run; (8) frequent checkpoints saved off the pod; (9) no model fact stated as verified unless checked in code or config.

## Report item to code

| Report section / table / figure | Config and step | Script(s) | Output folder (`outputs/results/`) |
|---|---|---|---|
| Methods "Approach 1: Training by Self-Distillation": training mix, held-out split, one pass on 27k rows (Table 1 text: one-pass checkpoints, 27k against 4k rows) | `refiner_train.yaml`: `mix_quick`, `mix_32k`, `split`, `preflight`, `evalmap`, `train_140` / `train_280`, `select_140` / `select_280` | `06_build_train_mix.py`, `43_build_mix_large.py`, `88_refiner3_split.py`, `93_refiner3_preflight.py`, `89_train_refiners3.py`, `90_refiner3_tools.py`; summary `91_refiner3_summary.py`, figure `92_refiner3_figures.py` | `refiner_run3/` |
| Methods, continuation to convergence (Table 1 CNN and Transformer rows) | `refiner_continue.yaml`: `train_140` / `train_280`, `select_140` / `select_280`, `evalmap_140` / `evalmap_280` | `89_train_refiners3.py` (`--schedule plateau`, schedule in `src/merger/plateau.py`), `95_refiner4_tools.py`, `93_refiner3_preflight.py`; summary `96_refiner4_summary.py`, figure `97_refiner4_figures.py` | `refiner_run4/rung140/`, `refiner_run4/rung280/` |
| Table 1 and Results "Refiner Accuracy" (evaluation, call time), Results "Refiner on Unseen Datasets" | `refiner_eval.yaml`: `run3_eval_140` / `run3_eval_280`, `run3_transfer_140` / `run3_transfer_280`, `run4_eval_140`, `run4_transfer_140`, `run4_eval_280`, `summary_run3`, `summary_run4_140` / `summary_run4_280` | `40_eval_transfer.py` (evaluation sets, unseen datasets, refiner call time), `91_refiner3_summary.py`, `96_refiner4_summary.py` | `refiner_run4/rung{140,280}/eval/`, `refiner_run4/rung140/transfer/`, `refiner_run3/eval/`, `refiner_run3/transfer/` |
| Table 1 "Stock, next budget" row (refiner run 2) | `refiner_eval.yaml`: `stock_next_280`, `stock_next_560` | `40_eval_transfer.py` (pipeline `run_run2.sh`) | `refiner_run2/stock_next/b280/`, `b560/` |
| Methods "Approach 2: Training-Free Gated Zoom", Fig. 2 and Results "Gated Zoom at Equal Time" (validation, two GPUs) | `zoom_validation.yaml`: `timing_sample`, `image_keys`, `selftest`, `calib`, `thresholds`, `eval`, `timing_a`, `timing_b`, `summary` | `58_paper_p1.py` (GPU), `59_paper_p1_summary.py` (thresholds, gated points, stock line, intervals), `60_image_keys.py` (image keys for the image-level bootstrap) | `paper_p1/` |
| Table 2 and Results "Gated Zoom on Hidden Test Sets"; Discussion time breakdown | `zoom_test.yaml`: `ids`, `timing_sample`, `smoke`, `eval`, `timing`, `submit_files`, `server_stats` | `76_paper_p6_test.py` (GPU), `77_paper_p6_summary.py` (submission files, gated rows, test timing), `78_paper_p6_server_stats.py` (statistics from the server's per-sample scores) | `paper_p6_test/` |
| Ablations, zoom (random or centred band, band density, layer, two-pass, gates, band size, second host) | no config (pipeline `run_paper_p5.sh`) | `74_paper_p5.py`, `75_paper_p5_summary.py` | `paper_p5/` |
| Ablations, other data (ChartQA, TextVQA, POPE) | no config (pipeline `run_paper_p3.sh`) | `70_paper_p3.py`, `70_lmms_metrics.py` (lmms-eval scoring code), `71_paper_p3_summary.py` | `paper_p3/` |
| Ablations, other model (Gemma 4 E2B) | no config (pipelines `run_paper_p4.sh`, `run_paper_p4_tail.sh`) | `72_paper_p4.py`, `73_paper_p4_summary.py` | `paper_p4/` |
| Ablations, thinking on (zoom from 1120 with thinking) | no config (pipelines `run_paper_p7.sh`; thinking-on stock rows from `run_p0_thinking.sh`) | `82_paper_p7.py`, `83_paper_p7_summary.py`; stock thinking rows `60_thinking_check.py`, `61_thinking_check_summary.py` | `paper_p7_lookthink/`, `paper_p0_thinking/` |
| Ablations, trained additions: 6×6 merger (and retrained projector) against stock 140 | no config (pipeline `run_armP_eval_then_armB_rerun.sh`) | `08_train.py` (training), `09_eval_quick.py` (evaluation), `05_eval_stock_vs_armA.py` (stock rows), `06_eval_hashes.py` (de-duplication hashes) | `smoke_armA/` (`summary_armB-6x6-rerun.txt`, `summary_armP-6x6.txt`) |
| Ablations, trained additions: time of the untrained 6×6 path (A40) | no config (pipeline `run_hybrid_pilot.sh`) | `13_latency.py` | `latency/` |
| Ablations, trained additions: trained row selectors | no config (action tables from `run_tables.sh`; heads trained on the pod's CPU) | `30_action_tables.py`, `34_train_heads.py` | `selector_tables/heads/` (tables in `selector_tables/full/`) |
| Ablations, trained additions: encoder early exit | no config (pipeline `run_encoder_exit.sh`) | `56_encoder_exit.py` (code in `src/merger/encoder_exit.py`), `57_encoder_exit_summary.py` | `encoder_exit/` |
| Discussion: finer pooling (k = 2 or 1) of the same features | no config (pipeline `run_unpool.sh`) | `48_unpool.py`, `49_unpool_summary.py` | `fovea_gates/unpool/` |
| Discussion: per-token network and larger or patch-reading refiners on 4,000 rows | no config (pipelines `run_refiner.sh`, `run_run2.sh`) | `36_train_refiners.py`, `37_eval_refiners.py`, `39_summarize_refiner_timing.py`; `42_train_refiners2.py`, `40_eval_transfer.py`, `41_summarize_run2.py` | `refiner_run/summary.md`, `refiner_run2/summary.md` |
| All tables and figures in `results/`, with a self-check | `make results` | `make_results.py` (CPU, reads `outputs/results/` only) | writes `results/` |
| Training-curve figures (not in the report) | `refiner_eval.yaml`: `figure_run3`, `figure_run4_140` / `figure_run4_280` | `92_refiner3_figures.py`, `97_refiner4_figures.py`; slide figures `98_refiner_slide_figure.py`, `80_refiner_figures.py` | `refiner_run3/refiner3_curves.png`, `refiner_run4/rung*/refiner4_curves_rung*.png`; `outputs/figures/` |

The report's Fig. 1 is a method diagram with no data; `make_results.py` regenerates Fig. 2 as
`results/figures/tradeoff_validation.*`.

## Where the gated zoom lives

The method is implemented in `58_paper_p1.py`:

- `step1` prefills the stock prompt at the first-look budget with the key-value cache kept and returns the first-answer
  logits and the band; `signals` computes the entropy of the first answer token (the gate signal).
- `att_rows` reads the layer-29 attention of the last prompt position over the image tokens, `cell_row_scores` maps it
  onto rows of the budget-1120 grid, and `one_band` picks the quarter-height band with the largest summed score.
- `Q.band` with `band_crop` crops the band from the original image and encodes it at budget-1120 density
  (`encode_pool3`, `proj`).
- `cont_inputs` builds the second turn (empty model turn, band, question) and `zoom_logits` / `chunk` run it on the
  same cache; `t_mt` is the timed path with the gate executed for real.
- The gate thresholds come from the training-question calibration (`--mode calib`) and are set in
  `59_paper_p1_summary.py` (`thresholds.json`), which also derives the gated points offline.

Helpers: `band_cells` in `src/merger/fovea.py` (the band window with the largest row score); `FastPrefill` (layers 24
to 41 on the last position only) and `Readout` (attention of the last position at one shared full-attention layer) in
`src/merger/prefill.py`; `Injector`, `image_runs` and `anls` in `src/merger/mixed.py`. `76_paper_p6_test.py` repeats
the same functions verbatim for the hidden test sets (only the data source, rows and drivers differ). The refiner modules
are `ConvRefiner` and `AttnRefiner` in `src/merger/refiner.py`.

## The rest of this folder

`run_*.sh` are the shell pipelines that produced the runs on RunPod pods (each was shipped from a commit with
`git archive`, logged its commit and stopped its pod); `pod_setup_*.sh` (and `pod_setup.sh`) install a pod, and
`watch_*.sh`, `pull_pilot_results.sh`, `sync_refiner4.sh` copy results off a pod; `stop_after_runA.sh` and
`resume_p0_thinking_stage2.sh` are one-off controls of a running pipeline. `run_config.py` runs the configs,
`download_data.py` fetches the public datasets. Five numbers are used twice: `06_build_train_mix.py` /
`06_eval_hashes.py`, `56_encoder_exit.py` / `56_prefill_zoom_v2.py`, `57_encoder_exit_summary.py` /
`57_prefill_zoom_v2_summary.py`, `60_image_keys.py` / `60_thinking_check.py`, `70_lmms_metrics.py` / `70_paper_p3.py`.
The remaining numbered scripts belong to earlier phases ("How the project got here" in the [README](../README.md)):

- Learned token merger, 6×6 pooling: `01` step-0 equivalence of the mergers, `10`–`12` hybrid pilot (step-0
  check, training, evaluation), `14` resolution-sensitive subset, `15` latency with vision timed inside the time to first
  token, `16` per-question budget-router headroom.
- Sharp rows chosen by attention: `17` OCR answer locations, `18`–`19` mixed-token oracle, `20`–`21`
  attention selector, `22`–`23` attention rows on the full validation sets, `24`–`25` placement before the question,
  `26`–`27` Qwen2.5-VL-7B port, `28`–`29` two-pass latency, `31` ceilings from the action tables, `33` placebo and recall
  probes, `35` training-free selectors from stored features.
- Encoder-side levers: `32`.
- Refiner runs 1 and 2 on 4,000 rows: `38` strict timing, `44` choice of the run-B arm.
- Foveation and two-scale input: `45`–`47` in-encoder foveation and diagnostics, `50`–`51` two-scale
  control.
- Two-pass and early single-prefill zoom: `52`–`53` confidence-gated zoom, `54`–`55` single-prefill zoom,
  `56_prefill_zoom_v2.py`, `57_prefill_zoom_v2_summary.py` multi-turn zoom.
- Cascade with thinking mode, not in the report: `84`–`87`.
- Slide figure of the accuracy-time story: `81`.
