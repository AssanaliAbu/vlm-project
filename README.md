# More detail from a frozen edge VLM at the same response time (Gemma 4 E4B)

PhD course project by Assanali Abu and Yerassyl Kadirzhanov (School of Computing and Artificial Intelligence, Nazarbayev
University). Gemma 4 E4B lets the caller choose an image token budget (70, 140, 280, 560 or 1120 tokens); a larger
budget raises accuracy and lengthens the response. With every weight of the model frozen, we ask whether it can do
better than its own budgets at equal measured time, on document question answering. We report two separate studies,
evaluated separately and never combined: (1) a trained refiner, a 1.4M-parameter module that corrects the pooled image
tokens at budgets 140 and 280 and is self-distilled from the same model at four times the budget; (2) a training-free
gated zoom that answers at budget 560 and, only when its first answer token is uncertain, re-reads the quarter-height
band of the page that it attends to at the density of budget 1120. The final report is submitted to the course separately; its
tables and figures are reproduced in [results/](results/README.md).

Code map: [scripts/README.md](scripts/README.md) (report section to script). Saved outputs:
[outputs/README.md](outputs/README.md). Run settings: [configs/README.md](configs/README.md). Tables and figures:
[results/README.md](results/README.md).

## Headliner Approach: Gated Zoom

![Gated zoom in four steps: a quick look at the whole page at budget 560; a check of whether the first answer token is certain; the layer-29 attention map that selects a quarter-height band; the band re-read at budget-1120 detail. Below: time and ANLS of budget 560, gated zoom and budget 1120 on the validation and hidden test sets of DocVQA and InfographicVQA.](docs/gated_zoom_diagram.png)

The example is one DocVQA validation page: the page, the attention map, the band and both answers are the model's own
outputs, and the blur in the "first look" box is exaggerated for illustration. The bars give the time to the first
answer token as a percentage of budget 1120 for the median threshold on the main GPU; all values are in
[results/metrics_zoom_validation.md](results/metrics_zoom_validation.md) and
[results/metrics_zoom_test.md](results/metrics_zoom_test.md).

## Results in brief

Report Table 1, refiner ANLS on the 2,000-question validation subsets, mean of three seeds, converged checkpoints ([results/metrics_refiner.md](results/metrics_refiner.md)):

| Row | Budget 140 InfoVQA | Budget 140 DocVQA | Budget 280 InfoVQA | Budget 280 DocVQA |
|---|---|---|---|---|
| Stock, same budget | 0.342 | 0.640 | 0.458 | 0.776 |
| CNN | 0.377 | 0.699 | 0.480 | 0.805 |
| Transformer | 0.357 | 0.679 | 0.475 | 0.791 |
| Stock, next budget | 0.457 | 0.777 | 0.551 | 0.845 |

Report Table 2, gated zoom (first look at 560) on the hidden test sets: server ANLS, time to first token as % of stock 1120 (221.0 and 216.7 ms; 300 timed questions per set), zoom rate r; rows name the training-question zoom rate that set each threshold ([results/metrics_zoom_test.md](results/metrics_zoom_test.md)):

| Row | DocVQA ANLS | DocVQA % time | DocVQA r | InfoVQA ANLS | InfoVQA % time | InfoVQA r |
|---|---|---|---|---|---|---|
| Stock 280 | 0.8059 | 29.9 | -- | 0.4939 | 30.5 | -- |
| Stock 560 | 0.8694 | 47.6 | -- | 0.5847 | 49.5 | -- |
| Zoom, 25% | 0.8801 | 53.4 | 0.18 | 0.6376 | 62.5 | 0.40 |
| Zoom, median | 0.8867 | 61.0 | 0.43 | 0.6574 | 71.2 | 0.68 |
| Zoom, 75% | 0.8905 | 69.7 | 0.70 | 0.6628 | 78.3 | 0.90 |
| Zoom, always | 0.8914 | 79.1 | 1.00 | 0.6629 | 81.5 | 1.00 |
| Stock 1120 | 0.8915 | 100.0 | -- | 0.6365 | 100.0 | -- |

The CNN refiner gains 3.5 and 5.9 points over stock at budget 140 and 2.2 and 2.8 at 280 (InfographicVQA, DocVQA; all significant) for under half a millisecond, closing 30 and 43% (140) and 24 and 41% (280) of the gap to the next budget; it leads the equal-size Transformer by 2.0 and 2.0 points at 140 and by 0.5 (not significant) and 1.3 at 280.

On both hidden test sets all four zoom points lie significantly above the stock line (0.8 to 1.2 points on DocVQA, 4.0 to 5.0 on InfographicVQA). Against budget 1120 the median threshold is 2.1 points higher on InfographicVQA at 71% of the time and 0.5 lower on DocVQA (not significant) at 61%, so the verdict of the test rule fixed beforehand is "partly".

Scope: text-dense images, one model family, test timing on one GPU type.

## Quick start: reproduce the report

The trained refiner and the training-free gated zoom are two separate studies; they were never combined.

| Path | Content |
|---|---|
| `src/merger/` | Reusable code: refiner, zoom band selection, stopping rule, scoring, model patching. The gated zoom itself is in `scripts/58_paper_p1.py` (validation) and `scripts/76_paper_p6_test.py` (test) |
| `configs/` | Settings of every reported run as YAML ([configs/README.md](configs/README.md)) |
| `scripts/` | Numbered experiment scripts and `run_*.sh` pipelines (the frozen record of the runs), plus `run_config.py`, `download_data.py`, `make_results.py` |
| `tests/` | Unit tests for the key utilities (`make test`) |
| `results/` | Metrics tables, plots and a log index, regenerated by `make results` ([results/README.md](results/README.md)) |
| `notebooks/` | `results_overview.ipynb`: the tables and the accuracy-against-time plot |
| `outputs/results/` | Raw saved outputs of every run: per-question predictions, summaries, logs |
| `notes/` | The pass rules, each written before the run it governs (`pass_rules.md`), verified model facts (`gemma4_internals.md`), the empty submission template read by the test run (`samples/`) |

### Setup
Python 3.11 or 3.12 for the GPU runs (the pods ran 3.12); the CPU targets also run on 3.10. A CUDA 12.8 GPU for
training and evaluation.
```bash
python3 -m venv .venv && source .venv/bin/activate
make setup            # pip install -r requirements.txt -r requirements-dev.txt
make help             # every target and the hardware it needs
```
The model `google/gemma-4-E4B-it` (kept frozen) is downloaded by `transformers` on first use. Our pods
downloaded it without a token; if Hugging Face asks you to accept the Gemma terms, accept them on the model
page and run `hf auth login`.

### Data
All data are public Hugging Face datasets; nothing large is committed.
```bash
python3 scripts/download_data.py --list   # ids, configs, splits, revisions (no network)
make sample-data                          # small sample: first 32 rows of every set -> data/hf/sample/<set>/
make data                                 # optional: full copies into the datasets cache under data/hf/
```
Training: The Cauldron (`HuggingFaceM4/the_cauldron`) subsets `infographic_vqa`, `docvqa`, `chartqa`, `textvqa`
(train split), de-duplicated by image hash against the validation and unseen evaluation sets (not against the hidden
test sets). Evaluation: `lmms-lab/DocVQA` (DocVQA and InfographicVQA, validation and test), OCRBench, AI2D, MMStar,
POPE, ChartQA test, TextVQA validation. The
experiment scripts stream every dataset from the Hub at run time, so a run needs network access; `make data` is
for checking access and for offline copies.

### Checkpoints
Release `v1.0` carries `refiner_checkpoints_v1.0.tar.gz` (about 250 MB: 48 checkpoints and 4 selection records) and `SHA256SUMS.txt`. Download both
(or take them from the Releases page of the repository) and extract the archive at the repository root; the files land
where the configs expect them. `SHA256SUMS.txt` lists the 48 extracted `.pt` files with repository-relative paths:
```bash
gh release download v1.0 --repo AssanaliAbu/vlm-project
tar -xzf refiner_checkpoints_v1.0.tar.gz && sha256sum -c SHA256SUMS.txt
```
- `outputs/ckpt_refiner4/rung{140,280}/28k/.../best/*_best.pt`: the converged CNN (`conv`) and Transformer
  (`attn`) refiners of Table 1 of the report, seeds 0 to 2.
- `outputs/ckpt_refiner3/full/.../best/*_best.pt` and `*_final.pt`: the one-pass checkpoints.
- `outputs/ckpt_refiner/` and `outputs/ckpt_refiner2/runA/`: the reference checkpoints trained on the first
  4,000 rows, which the training and evaluation configs read.

The gated zoom has no trained part and therefore no checkpoint; its thresholds are in
`outputs/results/paper_p1/thresholds.json`.

### Train
```bash
make train DRY=1      # check and print every command (no GPU)
make train            # configs/refiner_train.yaml (one pass), then configs/refiner_continue.yaml (to convergence)
```
Builds the 28k training mix and the held-out split under `data/refiner/`, trains the CNN and Transformer refiners
at budgets 140 (teacher 560) and 280 (teacher 1120) with seeds 0, 1, 2, and writes checkpoints and logs to
`outputs/repro/` (git-ignored, so the rerun steps do not write into the reported `outputs/results/`). It reads the
4,000-row reference checkpoints from the release. One step at a time:
`python3 scripts/run_config.py configs/refiner_train.yaml --only train_140`.

### Evaluate
```bash
make eval DRY=1
make eval             # configs/zoom_validation.yaml (no checkpoint needed), then configs/refiner_eval.yaml (needs make train)
make eval-release     # refiner evaluation of the released checkpoints (archive unpacked at the repository root)
make eval-test        # configs/zoom_test.yaml: hidden-test answers -> outputs/repro/paper_p6_test/submit/*.json
```
The hidden test sets have no public answers: each file in `submit/` is uploaded to the Robust Reading
Competition server (DocVQA Task 1, InfographicVQA Task 3), which returns ANLS. `make eval` evaluates the refiner
checkpoints written by `make train` (`outputs/repro/`); on a clone with only the released checkpoints use
`make eval-release` (Table 1 rows at budgets 140 and 280, unseen sets at 140), which runs:
```bash
python3 scripts/run_config.py configs/refiner_eval.yaml --set CK3=outputs/ckpt_refiner3 \
  CK4_140=outputs/ckpt_refiner4/rung140 CK4_280=outputs/ckpt_refiner4/rung280 \
  --only run4_eval_140 run4_transfer_140 run4_eval_280
```

### Reproduce the tables and figures
```bash
make results          # CPU, about 10 s: results/ tables and figures from the saved outputs in outputs/results/
```
`make results` recomputes the refiner statistics from the per-question predictions and checks itself against the
stored summaries. Every table and figure of the report is mapped to its file in [results/README.md](results/README.md).

The reported numbers come from the saved outputs of the original runs. The configs transcribe those runs'
settings and were checked by dry run (every option against the script it is passed to). After the packaging, a
reduced check was run on one RTX 5090 from a source archive of the repository plus the release checkpoints
(2026-12-01): `make setup`, `make test`, `make lint` and `make results` in a clean environment; the downloader's
sample of all 14 sets; a 60-question-per-set evaluation of the released checkpoints (95 to 96% of the answers
identical to the reported run, which used another GPU type; the stock model alone differs on 3 of 60, so the
differences come from bfloat16 kernels); the zoom self-test and a 40-question-per-set zoom evaluation (gated ANLS
identical for all six gate settings on both sets); and a 40-row training run (frozen-weights check, 1,414,528 and
1,424,064 trainable parameters, step-0 output equal to stock, checkpoints written). The full-length jobs
(`make train`, the 2,000-question evaluations, `make eval-test`) were not re-run. `src/` has received docstrings,
type hints and formatting only since the reported runs (the executable code is unchanged: the syntax trees are equal
once docstrings and annotations are removed).

`make results` reproduces the CSV and Markdown tables byte for byte; the figure files can differ in their bytes
between matplotlib versions while showing the same plot. Runs started from a source archive without `.git` record
their commit as "unknown" unless `GIT_COMMIT` is set in the environment.

### Tests and code style
```bash
make test             # 99 unit tests, CPU, a few seconds, no model or network
make lint             # ruff check + ruff format --check (settings in pyproject.toml)
python3 tests/refiner4/test_refiner4.py   # longer end-to-end check of the continuation tools on a fake model (about 5 min)
```
The numbered files in `scripts/` are excluded from the formatter on purpose: result logs cite the commit they
were run from.

### Seeds
- Refiner initialisation: seeds 0, 1, 2 (one arm per seed: `--arms conv:0 conv:1 conv:2 attn:0 attn:1 attn:2`).
- Training data: `scripts/06` uses seed 0 (`--seed 0`) for the stream shuffle, the per-image question choice and the
  row shuffle of the 4,000-row base mix; `scripts/43` streams with the same seed-0 shuffle (`--seed 0`) but uses a fixed
  `random.Random(1)` for the per-image question choice and the shuffle of the new rows; `scripts/88` uses seed 0 for the
  held-out split by image; continuation pass p reads the rows in `random.Random(p)` order.
- Zoom calibration questions: The Cauldron stream shuffled with seed 0. Timing samples: 20261117 (validation),
  20261118 (test). Bootstrap intervals: `numpy.random.default_rng(0)`, 2,000 resamples (`scripts/59` also uses seed 2
  for the timing-subset intervals and `default_rng(1)` for its 200 random-gate draws).
- Decoding is greedy (non-thinking mode). Gemma runs in bfloat16, whose GPU kernels are not bit-identical across
  devices, so single answers can differ on another GPU.

### Hardware
- Training and evaluation: one CUDA GPU with at least 24 GB. The reported runs used an NVIDIA RTX PRO 4500
  Blackwell Server Edition (32 GB; peak 20.2 GB during training); the budget-280 continuation and its evaluation
  used a GeForce RTX 5090 (32 GB); the second timing device of the zoom validation was an RTX A4000 (16 GB).
- `make results`, `make test`, `make lint` and every `DRY=1` target run on a CPU.

## Limitations

From the Limitations subsection of the report:

- Scope: one model family, text-dense images, batch size 1, thinking mode off. The refiner and the zoom were never
  combined.
- We compare only with the model's own budgets; no published method was re-run on our benchmarks.
- The time saving depends on the machine: on a second host (workstation RTX PRO 4500) always zooming took 99.5 to
  112.3% of the time of stock 1120, and gated points were not timed there.
- Hidden test sets: the intervals were computed after the scores were known, and test time rests on 300 questions per
  set on one GPU type.
- Refiner: evaluated on validation subsets only; its intervals resample questions, not images; learning rates were set
  without a search; the converged budget-280 refiners were not run on the unseen datasets.
- Neither training nor calibration images were de-duplicated against the hidden test images.

## How the project got here

The two final studies are the last two rows. The phases overlap in time (the refiner work started on 2026-11-14,
before the zoom). The last column names the folders under `outputs/results/` that hold the evidence (index:
[outputs/README.md](outputs/README.md)).

| Phase | Idea | Outcome | Evidence (`outputs/results/`) |
|---|---|---|---|
| 1. Learned token merger (original plan) | Pool a 560-budget image 6×6 into about 128 tokens and train a small merger | Lost to the stock budgets: 3.8 and 18.0 points below stock 140 (InfographicVQA, DocVQA) | `smoke_armA/`, `latency/` |
| 2. Row selectors, encoder changes, encoder early exit | Sharp rows chosen by the model's attention; trained row selectors; merging or un-pooling inside the encoder; early exit of the vision encoder with a trained adapter | The model's own attention finds the answer rows; trained selectors, encoder changes and early exit lost to their baselines | `mixed_oracle/`, `attn_selector/`, `attn_placement/`, `attn_full/`, `qwen_gate/`, `selector_tables/`, `encoder_levers/`, `fovea_gates/`, `encoder_exit/` |
| 3. Two-pass zoom | Stock page plus a band at full detail, chosen by attention in a separate language-model pass, optionally gated by confidence | Accurate, but the extra pass removed the time gain | `latency_two_pass/`, `fovea_gates/twoscale/`, `gated_zoom/` |
| 4. Single-prefill gated zoom (study 2) | Append the band as a second turn to the same key-value cache, only when the first answer token is uncertain | Above the stock line on the validation sets and the hidden test sets; ablations, other datasets, Gemma 4 E2B, thinking-mode checks | `prefill_zoom/`, `prefill_zoom_v2/`, `paper_p1/`, `paper_p6_test/`, `paper_p3/`, `paper_p4/`, `paper_p5/`, `paper_p7_lookthink/`, `paper_p0_thinking/`, `paper_p10/` |
| 5. Refiner trained to convergence (study 1) | Self-distilled refiner on the pooled tokens: 4,000 rows, then one pass on 27k rows, then continued to convergence | CNN gains 2.2 to 5.9 points and closes 24 to 43% of the gap to the next budget; CNN ahead of the Transformer | `refiner_run/`, `refiner_run2/`, `refiner_run3/`, `refiner_run4/` |

## Project records

The report and `results/` are the reference for every number. Two records kept during the project are part of the
repository:

- [notes/pass_rules.md](notes/pass_rules.md): the pass rules by which the reported results were judged, each quoted
  from the project's decision log with its date and the commit in which it first appeared; this is what the report
  means by "fixed beforehand".
- [notes/gemma4_internals.md](notes/gemma4_internals.md): verified facts about the model, with source file and line
  numbers.

## AI assistance

The Claude Code agentic AI was used to aid the authors during this project. The report carries the same statement in
its Acknowledgment.
