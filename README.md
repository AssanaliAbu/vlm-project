# More detail from a frozen edge VLM at the same response time (Gemma 4 E4B)

One-semester PhD course project. This README is the starting point for someone new to the
project. It was rewritten on 2026-11-17; the original plan (a learned token merger) is in the git
history of this file and is summarised in section 3.

- **Day-to-day state, every finding with its evidence:** [notes/STATE.md](notes/STATE.md) (findings F1–F25)
- **Working rules for this repo:** [CLAUDE.md](CLAUDE.md)
- **Raw numbers:** [notes/results_log.md](notes/results_log.md). **Decisions and the rules fixed before each run:** [notes/decisions.md](notes/decisions.md)
- **Literature:** [notes/related_work.md](notes/related_work.md). **Spend:** [notes/budget.md](notes/budget.md)

## 1. The project in short

**Model.** `google/gemma-4-E4B-it`, a small vision-language model built for edge devices. It lets
the user choose how many image tokens to spend per image: 70, 140, 280, 560 or 1120 (the "stock
budgets"). A higher budget means a larger input image, better reading of small text, and more
time.

**Question.** Can we get more accuracy out of the frozen model than its own stock budgets give
at the same measured response time, on text-heavy images (documents, infographics)?

**Scope.**
- Gemma's weights stay frozen. Only small added modules may train (about 0.5–5M parameters).
- Total compute budget $50 on RunPod. About $42.5 is spent.
- Main test sets: InfographicVQA and DocVQA validation, scored with ANLS (0–1, higher is better).
  In this file a pair such as "0.467 / 0.783" always means InfographicVQA / DocVQA.
- Time means measured wall-clock time from the input image to the first answer token, one
  request at a time, on one GPU. Token counts alone do not count as a result.

**Success criterion (agreed 2026-11-13).** Higher accuracy than stock E4B at the same measured
time, at two or more operating points, on two or more datasets, with a trained component. The
course grader also asks for a clear problem statement with research questions, a real data and
training process, and a CNN-versus-Transformer comparison.

## 2. Where we stand

| Question | Answer |
|---|---|
| Is the criterion met? | Yes as worded, by the trained CNN refiner (section 4). The gain is small. |
| Do we have a new method that clearly beats the stock trade-off? | Yes. Single-prefill gated zoom (section 4.4), nothing trained, confirmed on the full validation sets on two GPUs (F29). |
| What do we have instead? | A set of measured facts about what a frozen edge VLM can and cannot use (section 5). |
| Is anything running? | No. The paper set P0–P5 is complete (F29–F33). |
| What is missing? | A write-up, figures, slides, a full novelty search, and several checks (section 8). |

## 3. How the project changed direction

The original plan was a learned token merger: keep the image large, pool 6×6 instead of 3×3
(560 → 140 tokens), and train a tiny module to keep the detail. That plan failed early, and each
later direction came from what the previous one showed.

| Phase | Idea | Outcome |
|---|---|---|
| 1. Learned merger (F1–F7) | Merge more tokens of a large image, train a small merger | Failed. Simply downscaling the image (Stock-140) beats every merger at the same token count, and is faster |
| 2. Sharp rows where the question needs them (F8–F13) | Low-budget page plus full-detail rows chosen by the model's own attention | Works on tokens (beats Stock-280 at equal tokens). Not a time win for single requests |
| 3. Trained row selectors, encoder shortcuts (F14–F17) | Train a small head to choose the rows; skip blank regions; encode in bands | All failed. No trained selector beats the model's own attention |
| 4. Trained refiner (F19, F23) | A small module improves the stock tokens, taught by the same model at a higher budget | Small, significant gain at the same time. Meets the criterion as worded |
| 5. Foveation inside the encoder (F20, F21) | Merge unimportant patches inside the vision encoder; or pool less | Failed completely. The frozen model cannot read tokens it was not trained on |
| 6. Two-scale input (F22, F24) | Stock page plus one separately encoded full-detail band, one LLM pass | Passes with a perfect band choice. A real band choice needs an extra LLM pass |
| 7. Confidence-gated zoom (F25) | Zoom only when the model is unsure of its first answer | No win. The gate works, the zoom is too expensive |

## 4. Best results

### 4.1 Reference: the stock model

Accuracy on the full validation sets (2,801 InfographicVQA and 5,349 DocVQA questions), and time
for one request on an RTX PRO 4500 (F18). Stock-1120 accuracy comes from a 500 + 500 question
subset (F24), so it is not exactly comparable to the other rows.

| Budget | InfographicVQA | DocVQA | Time, ms (DocVQA / InfographicVQA pages) |
|---|---|---|---|
| Stock-140 | 0.351 | 0.653 | 113 / 114 |
| Stock-280 | 0.467 | 0.783 | 115 / 115 |
| Stock-560 | 0.561 | 0.851 | 129 / 139 |
| Stock-1120 | 0.617 | 0.874 | 191 / 209 |

Two facts in this table shape everything else:

- **The LLM pass costs about 70 ms whatever the number of image tokens** (up to about 1,000
  tokens on this GPU). Only image preprocessing and the vision encoder get slower with the
  budget.
- **So the stock budgets are almost free up to 560.** Going from 140 to 280 costs 2 ms; 280 to
  560 costs 14–24 ms. Any method that reduces tokens but keeps a large image saves almost nothing.

### 4.2 Best result for the course requirements: the trained CNN refiner (F19, F23)

A small module (1.41M parameters, one 3×3 convolution block with a zero-initialised residual)
sits on the stock image tokens. The teacher is the same frozen model at four times the budget;
the student is trained to match the teacher's answer distribution. Gemma stays frozen, and at
step 0 the output equals the stock model exactly.

Gain over the stock model at the same budget, 3 seeds, 2,000 questions per set, paired 95%
intervals:

| Budget | Module | InfographicVQA | DocVQA | Added time |
|---|---|---|---|---|
| 140 | CNN | +0.016 [+0.005, +0.028] | +0.041 [+0.029, +0.054] | 0.4 ms |
| 140 | Transformer | −0.001 [−0.013, +0.011] | +0.015 [+0.003, +0.029] | 0.8 ms |
| 280 | CNN | +0.020 [+0.009, +0.031] | +0.020 [+0.011, +0.029] | 0.4 ms |
| 280 | Transformer | −0.013 [−0.025, −0.001] | +0.002 [−0.009, +0.012] | 0.8 ms |

- **Criterion:** met for the CNN. A trained component, more accurate than stock at the same
  measured time, two operating points, two datasets.
- **CNN versus Transformer:** the CNN is better on every cell, by 0.017–0.033, with all
  intervals excluding zero.
- **Second, larger run (F23):** the gains repeat (+0.017 / +0.042 at 140, +0.019 / +0.020 at
  280). A 3.5× larger CNN and a variant that reads raw patches are no better.
- **Transfer to other test sets at 140:** ChartQA +0.045, OCRBench +0.022, TextVQA +0.017, AI2D
  0, MMStar +0.010 (not significant), POPE −0.016. At 280 the effect is neutral.

Weaknesses that must be stated in any write-up:

- **The next stock budget is better and nearly free.** Refined-140 (about 0.357 / 0.679) loses
  to plain Stock-280 (0.467 / 0.783), which costs 2 ms more. The refiner improves each budget;
  it is not a reason to choose a lower one.
- **The gain is small.** It closes 15–30% of the gap to the next budget (F23), below the bar we
  set for calling it a strong result.
- **Held-out transfer is weak.** Leave-one-dataset-out arms reached the bar on 1 of 4 cells.

### 4.3 Best accuracy-for-time result that needs no training: zoom

The model first sees the page at a low budget. Its own attention (LLM layer 29, last prompt
token) marks the rows that matter. Those rows are encoded separately at full detail and added to
the prompt.

| Setting (500 + 500 questions, F24, F25) | InfographicVQA | DocVQA | Time vs Stock-1120 |
|---|---|---|---|
| Stock-560 | 0.557 | 0.857 | 66–67% |
| Stock-1120 | 0.617 | 0.874 | 100% |
| Page 280 + band, band chosen with the answer location known (upper bound) | 0.607 | 0.888 | 72–76% |
| Page 560 + band, upper bound | 0.633 | 0.894 | 84% |
| Page 560 + band chosen by attention, two LLM passes | 0.619 | 0.890 | 116–120% |
| Page 560 + band, zoom only when unsure (threshold b) | 0.605 | 0.888 | 94% / 80% |
| Page 560 + two bands chosen by attention | 0.632 | 0.892 | slower than Stock-1120 |

- **Upper bound:** with a perfect band choice the method beats the stock trade-off on both sets.
- **Real selector:** the band choice needs a first LLM pass, which costs about 70 ms, so the time
  win disappears.
- **Gated version:** on DocVQA it reaches Stock-1120 accuracy at 70–80% of its time. On
  InfographicVQA it is no better than mixing Stock-560 and Stock-1120.
- **Most accurate setting overall:** two bands at page 560, +0.015 / +0.018 over Stock-1120
  (significant on DocVQA only), but slower than Stock-1120.

### 4.4 Single-prefill gated zoom (nothing trained; F26, F27, F29): the main result

In Gemma 4 E4B the top 18 LLM layers reuse the keys and values stored by layers 22/23. Two
things follow. The top layers need to run only on the last position during prefill. And a zoom
can be appended to the same cache, so the page is never processed twice.

The method: answer the stock prompt at a low budget. If the first answer token is uncertain
(entropy above a threshold set on train-split questions), read the band from the model's own
attention, append the band and the question as a new turn on the same cache, and answer again.
If the model is certain, the request is a plain stock request.

Full validation sets (2,801 InfographicVQA and 5,349 DocVQA questions), time on an RTX PRO 4500
Server Edition for InfographicVQA / DocVQA pages:

| Setting | InfographicVQA | DocVQA | Time vs Stock-1120 |
|---|---|---|---|
| Stock-280 | 0.470 | 0.784 | 30% / 30% |
| Stock-560 | 0.559 | 0.851 | 48% / 47% |
| Stock-1120 | 0.620 | 0.873 | 100% |
| Page 280, zoom on 50% of calibration questions | 0.586 | 0.848 | 51% / 42% |
| Page 560, zoom on 25% | 0.615 | 0.871 | 61% / 52% |
| Page 560, zoom on 50% | 0.630 | 0.880 | 68% / 58% |
| Page 560, always zoom | 0.637 | 0.885 | 79% / 77% |

Seven of eight operating points lie above the stock trade-off line on both datasets and on both
GPUs (the second is an RTX A4000), with confidence intervals that resample whole images. The
rule, thresholds and statistics were fixed before the results. Full tables and the
accuracy–time curve: `outputs/results/paper_p1/summary.md`, `sweep.csv`.

## 5. What we learned (the findings that hold)

1. **Downscaling beats merging.** At equal tokens, a smaller input image is far better than
   averaging the tokens of a larger one (0.351 / 0.653 against 0.261 / 0.326), and trained
   mergers recover only half of the gap (F1, F2).
2. **On this model, resolution is the cost lever, not token count.** The vision encoder and
   preprocessing carry most of the cost (F5, F18). On the workstation RTX PRO 4500 the LLM pass
   is flat in tokens; on the Server Edition card and on an RTX A4000 it grows with tokens
   (F26, F27).
3. **The frozen model reads only what it was trained on.** Tokens merged inside the encoder
   give 0.10 / 0.05 ANLS; pooling less than 3×3 is worse at every budget. Extra detail is
   accepted only as a separately encoded view at the stock token density (F20, F21, F24).
4. **The model knows where to look, from layer 23 onward.** Attention at the late full-attention
   layers finds the answer rows; early layers are at chance. No trained selector (CNN,
   Transformer, per-cell MLP) beats it, and more training data does not help (F15, F17).
5. **The model knows when it is wrong.** The entropy of the first answer token predicts a wrong
   first answer with AUROC 0.85 (F25).
6. **A full second LLM pass cannot pay for itself for single requests** (about 30% of the
   Stock-1120 time, F18, F25). **Appending the zoom to the same cache can** (F26, F27).
7. **The stock Hugging Face vision path wastes 9–38% of its time** by encoding padding. All our
   timings give the stock model a trimmed path, so comparisons are fair (F14, F18).
8. **A small trained CNN on the stock tokens gives a small, significant gain; a Transformer of
   the same size does not** (F19, F23).

## 6. What did not work

| Attempt | Result | Finding |
|---|---|---|
| Trained mergers (MLP on the average, retrained projector) | Below Stock-140 by about 0.04 / 0.18 | F1, F2 |
| Hybrid merger reading high-resolution patches | No better than a control that does not read them | F7 |
| Trained row selectors (CNN, Transformer, MLP) | Below the model's own attention | F15 |
| Skipping blank regions, encoding in bands | Loses accuracy, or saves no time | F14 |
| Same idea on Qwen2.5-VL-7B | Works on documents and charts, fails our rule, below published methods | F11 |
| Merging patches inside the encoder | Collapses to 0.10 / 0.05 | F20 |
| Pooling less than 3×3 | Worse at every budget | F21 |
| Two-pass gated zoom | Equal to mixing stock budgets on InfographicVQA (the single-prefill version works, section 4.4) | F25 |
| Stopping the vision encoder early, with a trained CNN or Transformer adapter | 0.02–0.14 ANLS up to layer 12; at layer 14 of 16 still 0.11–0.18 below stock for a 5% time saving | F28 |

## 7. In progress

The paper experiment set (`notes/decisions.md`, 2026-11-17): P0 thinking-mode reference check
against Google's reported numbers (done, F30: with thinking on, stock E4B scores 58.3 / 71.3 on
InfographicVQA validation at 280 / 1120 against Google's 54.8 / 70.0; with thinking off, as in
all our comparisons, 47.0 / 62.0), P3 more datasets (done, F32: helps on ChartQA and TextVQA by 1–2 points, hurts on POPE), P4 Gemma 4 E2B (done, F33: PARTIAL on one device; two page-560 points pass, page-280 zoom is
below stock), P5 one ablation
table (done, F31: the band must come from attention and be at 1120 density; layer and gate
signal do not matter; on a workstation RTX PRO 4500 the method is not faster than Stock-1120), and a test-server submission of the final method (F35: on the hidden test sets the 50% gate beats stock at
equal measured time by +0.012 on DocVQA and +0.050 on InfographicVQA, CIs exclude 0; six of fourteen
files scored). A zoom-plus-thinking test (F36) found no gain over thinking alone. P1 and P2 are done (F29).

## 8. What is still missing

- **Write-up.** No report, figures or slides exist yet.
- **Novelty search.** We read 21 related papers in full
  ([notes/related_work.md](notes/related_work.md), section 29). We have not searched the ICLR
  2027 submissions, and one cited method paper (SD-RPN) is unread.
- **Novelty itself.** Zoom by the model's own attention is published (ViCrop and later work),
  and so are entropy gates. Our contribution so far is the measurements on a frozen edge model,
  with controls and real timing, plus the refiner.
- **Timing on edge hardware.** All timings are on large GPUs (A40, L40S, RTX PRO 4500), where the
  LLM pass is flat in tokens. On slower hardware the picture may differ. The run in section 7
  gives the first such measurement.
- **Batched timing.** An early result suggested zoom is faster than stock in batches of 8
  (F12). An audit found it unreliable (preprocessing was not timed, few distinct pages). It was
  never redone.
- **A second model.** Qwen was tried once (F11). Claims of the form "Gemma does this, others do
  not" are untested.
- **Refiner checks.** Held-out transfer with the CNN, and a refiner at the 560 budget, were not
  run. Possible thread oversubscription in the timings of F18 and F22 was not checked.
- **Housekeeping.** No git remote; `CLAUDE.md` still describes the original merger plan in its
  "Project in one paragraph" and milestones.

## 9. Working in this repo

- **Read first:** [notes/STATE.md](notes/STATE.md), then [CLAUDE.md](CLAUDE.md) for the hard
  rules (frozen weights, no test leakage, non-thinking mode, budget cap, commit before each run).
- **Compute:** all inference and training runs on RunPod, not on a laptop. Each run is shipped
  from a commit, logs its commit hash, copies results back and stops its own pod.
- **Rules before results:** every experiment has its pass rule written in
  [notes/decisions.md](notes/decisions.md) before the test numbers exist.
- **Environment:** Python 3.11, `torch==2.8.0`, `transformers==5.15.0` (see `requirements.txt`).

| Path | Content |
|---|---|
| `src/merger/` | Reusable code: model patching, mergers, refiner, zoom, timing |
| `scripts/` | Numbered experiment scripts (`36`/`37` refiner, `38` strict timing, `45`–`51` foveation and two-scale, `52`/`53` gated zoom) and `run_*.sh` pipelines |
| `outputs/results/` | Result folders with a `summary.md` each and per-question predictions |
| `notes/gemma4_internals.md` | Verified facts about the model, with source file and line numbers |
| `notes/related_works/` | Paper PDFs (not in git) |
