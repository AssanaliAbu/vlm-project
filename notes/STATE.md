# Project state: read this first

Single entry point for anyone (human or AI) picking the project up with no memory of earlier
sessions. Update it whenever a result lands, a decision is made, or the plan changes.
Details live in the files linked from each section; this file must stay true on its own.

**Last updated:** 2026-12-01 (deliverables status below; before that, 2026-11-24: slide deck rebuilt at the user's request into eight sections: introduction, motivation and research question, related work, methodology, results, discussion, conclusion, references; 19 slides plus 2 backup slides (token compression, cascade with thinking). Research questions as stated in the deck: main = "can a frozen Gemma 4 beat its own budgets at the same measured time?"; RQ1 how much a small trained refiner recovers, RQ2 CNN or Transformer at matched size, RQ3 whether a training-free second look (gated zoom) does better, including on hidden test sets. User decisions of 2026-11-23/24: the course success criterion is not treated as a gate, the presentation is the priority; Gemma 4 E2B zoom result (F33) is presented as "wins from page 560, loses from page 280", no retraining on E2B. Open and not approved: LoRA control run (needs an amendment of hard rule 1 and a spend approval), refiner + zoom combined, worked example slide. Reference details on the references slide (authors, venues) still need checking before the report. Earlier entry, 2026-11-22: all experiments finished; the four stopped pods `aavaikxhj6o42o`, `pnpo1axo52znbr`, `e5fwp6up8sx9o1`, `e4ksca8vtt0z30` were terminated at the user's request, the account lists no pods and nothing bills; slide deck updated with F38-F40: refiner slides rewritten, new slides "datasets never trained on" and "cascade with thinking" (negative result), slide figure `outputs/figures/refiner_convergence_140.png` from `scripts/98_refiner_slide_figure.py`; still open: cover placeholders (authors, course, date), the supervisor question on the trained-component requirement, the report, the pre-submission clean-up. Earlier entry, 2026-11-21 23:10 UTC: F39b refiner run 3 rung 280 = "more data does not help at this rung" (CNN +0.022 / +0.027 at 28k vs +0.019 / +0.020 at 4k; Transformer ≈ 0); F40 refiner run 4 rung 140 = all six arms converged, continuation does not improve the CNN, improves the Transformer, CNN > Transformer by +0.020 at convergence; both pods finishing their transfer evaluations; rung-280 continuation not launched (user decision). Earlier entry, 16:50 UTC: F38 cascade with thinking = NO by the strict rule, no hidden-test phase; F39 refiner run 3 rung 140 = DATA HELPS (more data and more steps), CNN > Transformer, gap closed 28% / 39%; run 3 rung 280 training on pod `e5fwp6up8sx9o1`; run 4 (continuation to convergence) rung 140 launching on a fresh pod, rung 280 approved for later; P10 pod a stopped, pod b finishing reported-only rows. Earlier entry, 06:20 UTC: 2026-11-21: the two old stopped pods `8lzprww4d7kdwg` (P6) and `m5v2pf5b400lz7` (P7) no longer exist on the account (pod reads return 404; not deleted by the assistant, presumably removed by RunPod while the balance was empty); all their results are in the repo. The user topped up; P10 phase 1 is RUNNING on `aavaikxhj6o42o` (a) and `pnpo1axo52znbr` (b). A first slide deck draft exists (private artifact; story figure `outputs/figures/story_accuracy_time.png`). Earlier entry: P10 phase 1 RUNNING on pods `aavaikxhj6o42o` (a, timing / fitting / gates) and `pnpo1axo52znbr` (b, evaluation thinking rows), both RTX PRO 4500 Blackwell Server Edition $0.72/hr, from commit `9976a1f`; amendment of 2026-11-20 and launch entry of 2026-11-21 in `notes/decisions.md`. Earlier entry, 2026-11-18 13:45 UTC: P10 phase 1 "think longer or look closer": code, evaluation lists and implementation details committed (`9d6a1e5`; rule and implementation entries in `notes/decisions.md`); NOT launched: `create-pod` refused with HTTP 402 (balance too low). No P10 pod exists, no P10 row computed. Earlier entry, 12:15 UTC: F35 hidden test: equal-time claim holds on both test sets with CIs (DocVQA +0.012, InfographicVQA +0.050); six of fourteen files scored, the user uploads the rest one at a time. F36 look-and-think = NO. **The RunPod account balance is exhausted** (pod stopped by RunPod at 11:40 UTC, HTTP 402 on restart): no pod can start until the user adds funds; spend by uptime estimates ≈ $66.4. Stopped, disks billing, termination awaits the user: `8lzprww4d7kdwg`, `m5v2pf5b400lz7`. Nothing is running. Earlier entry, 09:25 UTC: P6 hidden-test files done: 14 RRC submission files in `outputs/results/paper_p6_test/submit/`, test timing measured, rule in `notes/decisions.md`; the user uploads them and the server scores are still to be filled into `paper_p6_test/summary.md` and judged by the rule. Pod `8lzprww4d7kdwg` EXITED, ≈ $2.16, not terminated. P7 "look and think" (zoom + thinking on InfographicVQA validation; rule in decisions.md; prior-art check in related_work.md section 31) is RUNNING on pod `m5v2pf5b400lz7`. Budget rule changed by the user: novelty tests are not capped (CLAUDE.md rule 7). F34 = exploratory overlap of zoom and thinking. Spend ≈ $63.9 plus P7. Earlier entry: all eight stopped pods of the paper set (`wpoy04hgswkjap`, `x6e2pgrxqmy8j0`, `f328rige9jpauz`, `1hkqgisqoocc65`, `e5225njs6r563u`, `wqksifxy5v022s`, `fz6l9uookcd760`, `z60a6ye7gz2n9v`) were terminated at the user's request; nothing bills now, the pod lists below are history; any new run needs a new pod. User decisions: E2B second device = not now; test-server submission = being researched. Earlier entry, 2026-11-17 23:50 UTC: Paper set P0–P5 complete. F33 Gemma 4 E2B P4 = PARTIAL on one device: two B = 560 points pass, B = 280 zoom is below the stock line. Nothing is running. Spend ≈ $61.7 of about $65. Stopped, disks billing, termination awaits the user: `wpoy04hgswkjap`, `x6e2pgrxqmy8j0`, `f328rige9jpauz`, `1hkqgisqoocc65`, `e5225njs6r563u`, `wqksifxy5v022s`, `fz6l9uookcd760`, `z60a6ye7gz2n9v`. Open for the user: terminate these pods; hidden-test submission (≈ $2–3); second device for E2B (≈ $0.3–0.8); Qwen (≈ $5–6, over the cap). Next work: write-up and figures. Earlier entry, 23:10 UTC: F32 more datasets P3: ChartQA HELPS, TextVQA HELPS (B = 560 only, 1–2 points), POPE HURTS; thresholds do not transfer to photo yes/no questions. Still running: P4 (Gemma 4 E2B). Spend ≈ $58.8 plus P4. Stopped, disks billing: `wpoy04hgswkjap`, `x6e2pgrxqmy8j0`, `f328rige9jpauz`, `1hkqgisqoocc65`, `e5225njs6r563u`, `wqksifxy5v022s`, `fz6l9uookcd760`. Earlier entry, 22:20 UTC: F31 ablations P5 done: attention band and 1120 density are needed; layer, gate signal and single-prefill mechanism do not matter; on the workstation RTX PRO 4500 the method is not faster than Stock-1120 (device limit for the paper). Still running: P3, P4. Spend ≈ $55.1 plus P3 / P4. Stopped, disks billing: `wpoy04hgswkjap`, `x6e2pgrxqmy8j0`, `f328rige9jpauz`, `1hkqgisqoocc65`, `e5225njs6r563u`, `wqksifxy5v022s`. Earlier entry, 21:25 UTC: F30 thinking-mode check P0: full-set REPRODUCED at the edge (58.3 vs 54.8 at 280, 71.3 vs 70.0 at 1120); pod `f328rige9jpauz` EXITED, ≈ $3.35. Still running: P3 more datasets (device b done), P4 Gemma 4 E2B, P5 ablations; their rules are in `notes/decisions.md`, their pod rows in section 6. Spend ≈ $52.7 plus P3 / P4 / P5. Earlier entry, 17:45 UTC: F29 paper run P1 + P2 = CONFIRMED on both devices: single-prefill gated zoom beats the stock trade-off line at 7 of 8 operating points on the full validation sets. Plan from here: paper experiment set P0–P5 in `notes/decisions.md`; budget cap about $65 by user decision. P0 thinking-mode reference check running on pod `f328rige9jpauz`. Stopped, disks billing: `wpoy04hgswkjap`, `x6e2pgrxqmy8j0`. Spend ≈ $49.3 plus P0. Earlier entry: F27 multi-turn single-prefill zoom = WIN by the pre-written rule, thin margins; F26 single-prefill zoom = PARTIAL; both in section 2. F25's KV-reuse claim is withdrawn (bug) and "LLM time is flat in tokens" is device-specific; see the correction under F25. F28 encoder early exit with trained CNN/Transformer adapters = KILL. Pod `h90zvgoc2y8cue` finished at 12:43 UTC and stopped itself (EXITED, not terminated). All six pods of 2026-11-17 (`jwxvfa7aa1z41d`, `wxxxjcyrc08k84`, `16msp759oybhdn`, `rbfd2f0hbag5aw`, `r0hl8uh6qo4p34`, `h90zvgoc2y8cue`) were terminated at the user's request at about 13:00 UTC; nothing bills now. Any new run needs a new pod and a fresh setup. Spend ≈ $46.9 of $50. Earlier entry: F25 confidence-gated self-zoom = no WIN; PARTIAL at page 560 on DocVQA only, NO at page 280; results in `outputs/results/gated_zoom/`. Pod `jwxvfa7aa1z41d` is EXITED (stopped by its own script, not terminated; its disk bills at the stopped rate). Spend about $42.5 of $50 after this run (≈ $1.19 for it). No job running. Earlier entry, 02:30 UTC: F20 fovea gate 1 = KILL; F21 un-pooling = dead; F22/F24 two-scale control = PASS with an oracle band after the crop-first fix, selector still costs an LLM pass; F23 refiner run 2 = gain small, rule not met. All four pods (`yw16ly2lgp3lr1`, `2s7fjbi5ds1d30`, `h4531rakh9mgq0`, `o77tnqm65zpn7e`) were terminated on 2026-11-17 at the user's request; nothing bills now. Lost with them: the large refiner mix on `2s7fjbi5ds1d30` (rebuild with `scripts/43`, about 20 min CPU, expected sha256 `6fcbeda2…` in `notes/decisions.md`) and the unverified full two-scale timing file on `yw16ly2lgp3lr1` (superseded by F24). Any new run needs a new pod and a fresh setup. Spend then about $41.3 of $50. Block 0a below predates this.)

**Deliverables status, 2026-12-01 (due 23:59):**
- *Report:* `report/main.pdf`, 6 pages, IEEE format; text revised and fact-checked twice by agents (numbers against result files, methods against code, cold read for clarity). Code Availability points to `https://github.com/AssanaliAbu/vlm-project`, release `v1.0`. Open, the user's decisions: the sentence naming the presentation feedback was removed at the user's request (the guidelines ask for the feedback to be included); no acknowledgment / AI-assistance disclosure; two Gemma 4 E4B papers in `notes/related_work.md` (2608.26949, 2609.03206) are not cited.
- *Code packaging:* `configs/` (YAML of every reported run, transcribed from the pipelines), `scripts/run_config.py` (launcher with `--dry-run`), `scripts/download_data.py` (downloader with `--sample`), `Makefile` (`setup`, `data`, `sample-data`, `train`, `eval`, `eval-test`, `results`, `test`, `lint`, `report`), `pyproject.toml` (ruff, pytest), `tests/test_*.py` (80 unit tests), `scripts/make_results.py` -> `results/` (metrics tables, plots, log index; 102 values equal the report's tables and Fig. 2), `notebooks/results_overview.ipynb`, README quick-start section. `src/` got docstrings, type hints and formatting only (syntax trees unchanged). The numbered scripts are not reformatted.
- *Not done yet, and only on the user's explicit word (user, 2026-12-01: "v1.0 tag should be done when i say so explicitly. When everything will be finished"):* tag and release `v1.0` with `refiner_checkpoints_v1.0.tar.gz` (48 files, about 250 MB: converged and one-pass checkpoints of run 3 / run 4 and the 4,000-row reference checkpoints, repository-relative paths) and `SHA256SUMS.txt`; repository visibility (private on 2026-12-01) or grader access. The bundle is rebuilt from `outputs/ckpt_refiner*` on the laptop, the only copy of the weights.
- *Repository audit, 2026-12-01 evening (three agents on fresh clones, then fixes):* README rewritten (the mid-November research log moved verbatim to `notes/README_2026-11-17_research_log.md`; results in brief from `results/*.md`; limitations; phases); `scripts/README.md` (report section -> config step, script, output folder; where the gated-zoom core lives) and `outputs/README.md` (index of the 30 result folders) added; config errors fixed (continuation config created no `split/` folder; zoom timing read the reported thresholds file where the pipeline used the run's own; `server_stats` of `zoom_test.yaml` is not a rerun step and overwrites the reported statistics, now documented); launcher: repeated `--set`, `GIT_COMMIT` and allocator setting exported, WARNING for checkpoint patterns that match nothing; `make eval-release` for the released checkpoints; `scripts/make_results.py` is now linted (the exclude covers the numbered scripts only); tests 80 -> 99 (refiner normalisation / rescaling, Transformer positions, resume hash, launcher), each new test proved by mutation. Seeds documentation corrected (`scripts/43` hard-codes `random.Random(1)`).
- *Hidden-test answers (found by the audit):* the tracked per-question server scores (`outputs/results/paper_p6_test/server_per_sample/*.csv`) together with the tracked submission files reveal the correct hidden answer wherever the score is 1 (87% of DocVQA, 66% of InfographicVQA test questions). The six CSVs are untracked and git-ignored since 2026-12-01, but they remain in the git history (from commit 7257b73). **Do not make the repository public without rewriting history;** recommended: keep it private and add the grader as a collaborator. Decision is the user's.
- *Also only relevant if public:* old pod IPs / ports and pod ids in `notes/STATE.md`, `notes/budget.md` and one script comment (no credentials; the audit scanned the full history for keys and tokens and found none); no LICENSE file.
- *Nothing was run on a GPU for the packaging:* the configs were checked with dry runs only (option names against each script's argparse).

## 0b. Limitations / future work of 21 papers (read 2026-11-17, before the F25 run)

Two Sonnet readers (11 + 10 papers, text extractions in the session scratchpad) collected every
stated limitation, failure case and future-work item, with verbatim quotes and page numbers:
`notes/related_work.md` section 29. Adaptive per-question budgets and LLM-derived selection signals
were the most often named open directions; confidence-gated self-zoom was chosen from them and
tested (F25: no WIN).

## 0a. Status after the 2026-11-14 refiner + strict timing run (read this block first)

The user chose the road on 2026-11-14 ("okay go ahead"; Gemma only for now): (1) strict timing,
(2) distilled refiner, (3) sequential look-again policy on InfoVQA, (4) a second model only if
Gemma is good, (5) write-up. Steps 1 and 2 ran on pod `o77tnqm65zpn7e` (commit `7811794`,
17:39–21:36 UTC) and are complete; details in F18 and F19.

- **Refiner: the pre-registered rule PASSES at both rungs for the CNN** (F19). A 1.41M-parameter
  CNN on the stock tokens, Gemma fully frozen, costs 0.4 ms and gains, averaged over 3 seeds,
  +0.016 / +0.041 (InfoVQA / DocVQA) over Stock-140 and +0.020 / +0.020 over Stock-280, all paired
  95% CIs excluding 0, n = 2,000 per set. This is the first result that meets the agreed criterion
  as worded: a trained component, higher accuracy than stock at the same measured time, two
  operating points, two datasets.
- **CNN vs Transformer is answered:** the Transformer refiner is worse than the CNN on every
  cell (by 0.017–0.033, CIs excluding 0) and gains nothing over stock on 3 of 4 cells. The MLP is
  level with the CNN at 140 but unstable across seeds at 280 (fails the rule there).
- **Weaknesses to state openly:** (i) on this GPU the stock ladder is almost free up to 560
  (F18: Stock-140 113 ms, Stock-280 115 ms, Stock-560 129–139 ms), so refined-140 (0.357 / 0.679)
  is dominated by plain Stock-280 (0.458 / 0.777) at +2 ms; the refiner is a strict improvement
  of each budget, not a reason to pick a lower budget, unless time grows with tokens (batches,
  slower GPUs, several images). (ii) Held-out transfer is not shown: the leave-one-dataset-out
  arms reach the +0.01 bar on 1 of 4 cells. (iii) The gains are small (+0.02) next to the gap
  between budgets (+0.10).
- **Zoom (two-pass attention band) is not a time win for single requests** (F18): +100 ms over
  Stock-560 and +28–38 ms over Stock-1120. Its case rests on batches / token count only.
- **Next (needs the user's go, about $5–8):** step 3, the sequential look-again policy on
  InfoVQA. Cheaper additions that would strengthen F19 first: a refiner at the 560 rung (teacher
  1120 or 2240-equivalent) and a batch-8 timing of refined-R against Stock-2R.
- **Budget:** pod `o77tnqm65zpn7e` 16:30 → 21:38 UTC = 5.13 h × $0.72 ≈ $3.7; project ≈ **$29.6 of $50**.
  No pod is running. Stopped pods `o77tnqm65zpn7e` and `e64gin8t21l77k` (40 GB disks) still bill
  disk until deleted (user's decision). Final refiner checkpoints are copied to
  `outputs/ckpt_refiner/` (git-ignored, 119 MB) and remain on the pod's disk.

## 0. Where we are after the 2026-11-13 evening runs (read this block first)

**Hand-over completed.** The user asked for no Fable 5.2 requests after 22:00 UTC on 2026-11-13;
the chat was switched to Opus 5.5 and continues. The jobs that were queued on pod
`e64gin8t21l77k` ran by script, detached watchers copied and committed every result (commits
`e85c08a`, `aca8572`), and the pod stopped itself (status EXITED, read 2026-11-14). Nothing was lost.

**What the evening's runs decided (details in F14–F17 below):**
- *Trained selectors fail* (F15). CNN, Transformer and a per-cell control (heads of 0.17–0.22M
  parameters, 3 seeds) all score BELOW the training-free attention band on both sets (best
  0.800 / 0.452 against 0.813 / 0.488); the learning curve is flat (25% → 100% of the training
  questions changes nothing); shuffled labels fall to the random-band level. Rule: FAIL. The CNN
  vs Transformer comparison exists but shows no difference that matters.
- *Nothing derived from the first look beats the attention band* (F17): late-layer pooling,
  smoothing, head selection, a position prior, and the read-out published for Gemma 4 E4B
  (arXiv 2610.15855), which is worse than ours by 0.025 / 0.042.
- *Placebo test* (F16): the "best band" ceiling on DocVQA is luck (real headroom −0.030
  [−0.058, −0.002]); on InfographicVQA it is real (+0.091 [+0.057, +0.124]). So on documents the
  attention band is as good as single-band selection gets; on infographics there is a real gap of
  about 0.09 that no reader of the blurry first look captures, which points to information that
  is not in the blurry look.
- *Wider sharp region:* a 6-row band from the same attention lifts DocVQA by +0.029 [+0.007,
  +0.051] and matches Stock-560 on those questions (0.873 vs 0.872) at about 384 instead of about
  530 image tokens; on InfographicVQA two bands or wider bands add about +0.02, not significant.
- *Encoder-side levers* (F14): banded encoding saves no time (dead); blank-window pruning loses
  0.042 on DocVQA at the gentlest threshold (KILL by the rule); the stock Hugging Face vision path
  wastes 26–49% of vision time (encodes padding, pools by a one-hot product), which also means
  F12's stock times were inflated.
- *Rules applied:* LLM training for the pointer is NOT justified (needed real headroom ≥ +0.05 on
  both sets); the GapSight challenge's condition (a trained selector clearly beating the
  attention band on Gemma) is NOT met.

**Discussion with the user on 2026-11-13 evening (for the record):**
- *Why layer 29.* Gemma 4 E4B's LLM has 42 layers in a 5 local : 1 global pattern; the global
  (full-attention) layers are 5, 11, 17, 23, 29, 35, 41 and only they see the whole page from the
  end of the prompt. Early global layers (5, 11, 17) are near chance at finding the answer's rows;
  the late ones (23, 29, 35, 41) all work. Layer 29 had the best row AUROC on the calibration half
  (0.785) and was frozen before the full run. On the full tables the late layers are within one
  point (23: 0.806 / 0.477; 29: 0.812 / 0.488; 35: 0.812 / 0.484; 41: 0.807 / 0.475; pooled
  0.814 / 0.485). It is also the cheapest: 29, 35 and 41 reuse layer 23's keys, so reading 29
  needs 6 extra layers for one token (35: 12, 41: 18).
- *Is it novel? No.* Using the model's own attention to pick the region is ViCrop's (ICLR 2025),
  refined by HiDe and others; a training-free attention crop on Gemma 4 E4B itself is published
  (arXiv 2610.15855, Oct 2026, question tokens at layers 17 and 23, full-resolution first pass,
  photo benchmarks, no timing); sparse encoding of selected patches is PS3 / SmartRes (trained).
  Ours, narrowly: a better read-out for Gemma (+0.025 / +0.042 over the published one), the
  selection during a cheap low-resolution first look on an unmodified frozen model so that cost
  goes down, and the measurements (full sets, controls, ceilings, placebo, timing against the
  native ladder).
- *"Reading one attention layer does not feel PhD-level"* (user). Agreed for the mechanism. My
  answer: the published complexity buys little (Q-Zoom's LLM fine-tune +0.6 to +1.4, LookZoom's
  RL reader +1.1 to +1.5, LearnPruner's learned scorer +0); depth has to come from the question
  and the evidence. Proposal made then, now supported by F16: if the remaining gap is real, the
  problem is sequential (look, read some sharp content, decide where to look next, stop when
  sure), and a learned look-again policy (RL is legitimate here; LookZoom reports about 3 h on one
  consumer GPU for a 4B model) has something to learn that a single read-out cannot. F16 says the
  gap is real on infographics only.
- *Transformer / CNN selectors:* run and reported (F15); neither beats attention; a per-cell
  control with no spatial context is as good or better.

**Open decisions for the user now (my recommendation first):**
1. Where to take the trained component, since the one-shot selector failed:
   (a) *a sequential look-again policy for infographics*, the only place with real headroom
   (+0.09); costs a design and roughly $5–8; risky but the one direction with a real case for
   "something special" and for training (possibly the LLM);
   (b) *the distilled refiner (E5)*: a small module on the cheap tokens taught by the model at a
   higher budget; the only trained thing so far that beat a stock budget at its own time (+0.024
   on InfoVQA, one seed); about $3.4; safest route to the grader's "trained component beats stock
   at equal time";
   (c) both, (b) first.
2. The wider band (6 rows) matches Stock-560 on DocVQA at about 72% of its image tokens; whether
   that is a time win needs the reduced strict timing run (with the trimmed stock vision path
   for everyone), about $1–1.5.
3. GapSight challenge: not recommended now (its condition failed).

**Budget:** about $25.9 of $50 spent (pod `e64gin8t21l77k` 14:28 → about 22:43 UTC on 2026-11-13,
about $4.9). Four older stopped pods still bill disk (user to decide on deletion).

## 1. Where the project stands, in five lines

1. Goal (README): retrofit a tiny trainable merger onto a frozen Gemma 4 E4B, so 6×6 pooling
   (140 tokens) of a high-resolution image keeps the accuracy that 3×3 pooling (560 tokens) has.
2. Main finding so far: **6×6 averaging of high-res features is far worse than simply
   downscaling the image** (Gemma's own 140-token mode, "Stock-140"), and two trained arms
   (B, P) recover only about half of that gap. Stock-140 needs no training and wins.
3. So the original headline ("smarter merging beats downscaling") is currently false, on
   accuracy (F1, F2) and on latency (F5). The diagnosis is the more valuable result.
4. Direction since 2026-11-12: **question-conditioned adaptive tokenization** (blurry page +
   sharp rows only where the question needs them). A perfect selector works (F9), and so does
   a training-free one: Gemma's own attention picks the rows and the result beats Stock-280
   at equal tokens on both full validation sets (F10). On Qwen2.5-VL-7B the same idea does not
   beat AwaRes / VisionThink (F11). **The user's criterion since 2026-11-13: a token win counts
   only if it is also a time win.** Measured (F12): in batches of 8 the method is faster than
   Stock-280 and more accurate; one request at a time it is slower than the stock budgets.
   **Agreed success criterion (2026-11-13):** higher accuracy than stock E4B at the same measured
   time, at 2+ operating points, on 2+ datasets, with a trained component (a small head on the
   frozen model that decides whether and where to sharpen). Literature, read in full from the
   PDFs the same day (`notes/related_work.md` sections 11–16): the two-pass design with a
   learned "whether" gate and "where" selector is published (Q-Zoom, GapSight, LookZoom; HiDe
   and ViCrop for the training-free selector), and Q-Zoom also claims a better accuracy–speed
   curve than its stock model. Still open: a strictly frozen model with a small head or no
   training, the low-budget range on a model with native budgets, timing with intervals in both
   regimes, several regions. LookZoom's data warn that a learned gate may add little.
   2026-11-13 evening (F14–F17): a trained one-shot selector does not beat the model's own
   attention; the remaining gap is real on infographics only; encoder-side levers fail; the
   stock vision path in Hugging Face is itself wasteful. See section 0 for the open decisions.
5. Spend so far: about $25.9 of the $50 cap (2026-11-14).

## 2. Findings (all on full validation sets, non-thinking, greedy, ANLS)

InfographicVQA val n = 2,801; DocVQA val n = 5,349. Evidence: `notes/results_log.md`,
per-item predictions in `outputs/results/smoke_armA/`.

| Setting | Tokens | Trainable | InfoVQA | DocVQA | Code commit |
|---|---|---|---|---|---|
| Stock-140 (downscale, 3×3 pool) | ~126 | 0 | 0.351 | 0.653 | `smoke_armA.py` = `scripts/05` |
| Stock-280 | | 0 | 0.467 | 0.783 | same |
| Stock-560 | ~532 | 0 | 0.561 | 0.851 | same |
| Arm A: 6×6 avg at 560-budget resolution, untrained | ~126 | 0 | 0.261 | 0.326 | same |
| Arm B: 6×6 avg + MLP on the average (original run) | ~126 | 0.49M | 0.307 | 0.466 | pre-git, unrecoverable |
| **Arm B re-run (reference)** | ~126 | 0.49M | 0.313 | 0.473 | `16c43c8` |
| Arm P: 6×6 avg + retrained projector (VisionZip‡ recipe) | ~126 | 1.97M | 0.314 | 0.470 | train `7a47506`, eval `16c43c8` |

What these establish:

- **F1. Feature averaging loses to pixel downscaling at equal tokens.** Arm A − Stock-140 =
  −0.090 (InfoVQA), −0.327 (DocVQA). Errors are wrong readings (digits, names), not format.
- **F2. Trained arms that only see the averaged token plateau at the same level.**
  P − B(re-run) = +0.001 / −0.003: a 4× larger projector retune equals a 0.5M MLP. Both stay
  below Stock-140 by about 0.04 / 0.18. Suggests the 6×6 average destroys information
  (not proven: both arms may be limited by the 4K-sample pilot in the same way).
- **F3. Run-to-run noise floor ≈ 0.007 ANLS.** Two nominally identical Arm B runs differ by
  +0.006 / +0.007. The paired bootstrap resamples questions, not training runs. Differences
  between trained arms under about 0.01 are noise; real claims need ≥3 seeds.
- **F4. The high-res path carries some information the downscaled path misses** (free analysis
  of stored predictions, `scripts/14_resolution_sensitive_subset.py`; right = ANLS ≥ 0.5):
  on the questions Stock-140 gets wrong but Stock-560 gets right (708 InfoVQA, 1,063 DocVQA),
  Arm A is right on 20% / 15%, Arm B on 24% / 27%, Stock-280 on 57% / 70%. An oracle taking
  the better of Stock-140 and Arm B reaches accuracy 0.468 / 0.752, vs Stock-140 0.386 / 0.689
  and Stock-280 0.500 / 0.807. Upper bound only: any two different models inflate an oracle.
- **F5. Latency: the vision encoder is half the cost, so post-encoder token reduction saves
  little** (A40, 60 items, first measurement; `latency_v2` will confirm; `notes/results_log.md`).
  TTFT ms: Stock-140 105, Stock-280 125, Stock-560 228, Arm A 6×6 187, hybrid 219.
  Keeping the ViT at high resolution and cutting 530 → 123 tokens saves only 18% of TTFT;
  downscaling saves 45–54%. Consequences: (a) every 6×6 arm costs 1.49× Stock-280 and is far
  less accurate, so **README RQ4 is answered no**; (b) the hybrid costs the same as Stock-560,
  so it can only be justified by token count (context, memory, many images), never by TTFT;
  (c) the same 18% ceiling applies to every post-encoder reducer (FastV, VisionZip, learned
  mergers) on this model. On Gemma 4 E4B, resolution is the efficient lever, not token count.

- **F6. Scoreboard of "does anything we proposed beat anything?" (2026-11-10).** Only one
  win so far, over a training-free baseline at equal tokens and equal latency: Arm A is exactly
  the "pooling" baseline of the pruning literature (a 2×2 average of the Stock-560 tokens), and
  the trained arms beat it: B(re-run) − A = +0.052 / +0.147, P − A = +0.053 / +0.143. Everything
  else is a loss or a tie: B and P lose to Stock-140 (−0.04 / −0.18) and to Stock-280, which is
  also faster; B ties P. Never run: FastV / VisionZip / SparseVLM / uniform subsampling on
  Gemma, general-VQA sets, more than one seed. Hybrid arm H finished training at 05:24 UTC:
  mean training KL over the last 100 steps 0.52, vs 0.83 (Arm B re-run) and 0.81 (Arm P) on
  the same samples; that is a training-loss signal only, the eval decides.

- **F7. Hybrid pilot (one seed, preliminary): a small trained module on top of Stock-140 beats
  Stock-140, but mostly not because of the high-res patches.** Arm H (reads high-res patches):
  InfoVQA 0.367 (+0.016 [+0.006, +0.027] vs Stock-140), DocVQA 0.685 (+0.032 [+0.024, +0.039]).
  Control Bwide (same size, sees only the Stock-140 token): InfoVQA 0.376 (+0.024), DocVQA
  +0.017 on the first 876 items only. H − Bwide: −0.008 (InfoVQA), +0.012 (DocVQA, 876 items),
  neither CI excludes 0. The control costs Stock-140 latency; H costs Stock-560 latency. Both
  stay 0.10 below Stock-280. The training mix holds the train splits of both eval sets, so an
  out-of-domain check is needed. Details: `notes/results_log.md` (2026-11-10 hybrid pilot).

- **F8. Per-question budget selection has large headroom** (free analysis, `scripts/16_oracle_budget_router.py`).
  An oracle that picks the cheapest sufficient native budget up front reaches ANLS 0.602 at a
  mean 122 ms on InfoVQA and 0.850 at 116 ms on DocVQA, vs Stock-560's 0.561 / 0.851 at 228 ms;
  73–79% of questions need only 140 tokens. A random mixture at the same latency gets 0.380 /
  0.669 (the control a real router must beat). A try-low-then-escalate cascade is a bad design
  (InfoVQA: 284 ms, slower than always using 560), so the decision must be made up front.
  7.0% (InfoVQA) / 2.8% (DocVQA) of questions are right at a lower budget but wrong at 560.

- **F9. G1 passed: frozen Gemma can use sharp tokens for the right region** (oracle regions from
  OCR answer locations, no training; DocVQA located subset n = 250; `notes/results_log.md`
  2026-11-12). coarse 0.667 (129 tokens) → fine_all 0.824 (516). Coarse page + sharp tokens of
  the answer's row band: 0.849–0.857 at 284 tokens; from a ViT pass over only that band
  (sparse) 0.857 at an *estimated* 148 ms, vs Stock-280 0.778 at 125 ms and Stock-560 0.826 at
  228 ms. Same number of sharp tokens from a wrong place: 0.659 (no gain). Tight box: 0.794
  (appended), 0.771 (sparse). Only the row band, no coarse page: 0.817 at 156 tokens. Zoomed crop
  as a second image: 0.835–0.848. Raw (untrained) q·k finds the region no better than chance
  (AUROC 0.54). InfoVQA (final, n = 236) shows the same pattern: coarse 0.437, fine_all 0.601,
  sparse band 0.608, zoomed crop 0.646–0.662, wrong place 0.397–0.423. Upper bound only: the
  oracle knows where the answer is.

- **F10. Training-free attention-guided sharp rows beat Stock-280 at equal tokens on the full
  validation sets** (2026-11-12, `notes/results_log.md`). Blurry page + 3 rows chosen by Gemma's
  own attention (layer 29), placed before the question: DocVQA val 0.814 at 257 image tokens
  (Stock-280: 0.783 at 261; +0.031 [+0.021, +0.040]; Stock-560: 0.851 at 529), InfographicVQA
  val 0.488 at 221 tokens (Stock-280: 0.467 at 261; +0.021 [+0.005, +0.037]; Stock-560: 0.561).
  The one-pass variant (question repeated) ties Stock-280 on DocVQA (0.787) and loses on
  infographics (0.429). Latency is NOT measured: the two-pass setting needs an extra LLM pass
  over the blurry page; estimated 170–190 ms in a plain implementation (Stock-280 125 ms,
  Stock-560 228 ms), possibly much less with early exit at layer 29 and KV-cache reuse.

- **F11. Qwen2.5-VL-7B gate (2026-11-13, lmms-eval, training-free port): works on documents and
  charts, not on V*.** First 500 of docvqa_val / chartqa, all 191 of vstar_bench; low-resolution
  look + attention-chosen full-resolution crop covering 25% of the image (token ratio about 0.5).
  Full 0.940 / 0.754 / 0.696; low 0.893 / 0.620 / 0.618; attention band 0.932 / 0.698 / 0.618;
  attention box 0.929 / 0.706 / 0.654; random band 0.905 / 0.644 / 0.691; random box 0.904 /
  0.646 / 0.670. Qwen's attention localizes strongly (row AUROC 0.948, layer 23 of 28). The
  pre-registered rule is not met (below a random crop on V*; margin over random not significant
  on the located DocVQA half). The method keeps 95.8% of full accuracy at 51% of the tokens;
  AwaRes reports 99.8% at 36% and VisionThink 98.5% at 61% (fine-tuned, six sets). Loading Qwen
  with eager attention lowers its scores by 0.04–0.06 ANLS; generation must use the default
  kernel (`core.eager_llm`). Details: `notes/results_log.md`.

- **F12. Latency gate (2026-11-13, A40, `outputs/results/latency_two_pass/`): the two-pass method
  is FASTER than the stock budgets at equal accuracy when run in batches, and SLOWER one request
  at a time.** 30 DocVQA + 30 InfoVQA validation items, 3 repetitions, time from pixel tensors
  to first token per item; accuracy is F10's, not re-measured; all self-tests passed.
  *Batch 8* (8 copies of an item, DocVQA / InfoVQA ms per item, fast path for everyone):
  Stock-140 36 / 35, Stock-280 72 / 72, Stock-560 168 / 167, **ours with cache reuse 67 / 54**:
  43% / 42% faster than the stock mixture that reaches our accuracy, and 8% / 25% faster than
  Stock-280 while 0.031 / 0.021 ANLS more accurate. With plain `generate`: ours 102 / 85 against
  the mixture's 141 / 115 (28% / 26% faster). *Batch 1:* Stock-140 97 / 90, Stock-280 115 / 112,
  Stock-560 188 / 187 (fast path); ours 176 / 165: 18% / 28% SLOWER than the mixture (plain
  path: 201 / 186 against 172 / 146). Pre-registered rule: **GO** (batch 8), not a strong GO.
  Why: in batches the cost is the vision encoder, which grows faster than linearly with patches
  (117 ms per item at 4,788 patches, 45 ms at 2,394, ours 36 ms for two passes of about 1,100);
  one request at a time, each LLM call costs about 1.5 ms per layer whatever its size, so the
  second call costs 50–70 ms. Caveats: one GPU; PyTorch, not a deployed runtime; copies of one
  item are the best case for batching (no padding); the fast path changes the first token on
  2–6% of items (bf16 rounding), so accuracy with it must be re-measured end to end.
  Consequence: one request at a time, the method only wins if a gate skips the second pass on
  most questions; that is the trained head's first job.

- **F13. Action tables: ceilings and controls on the validation sets (2026-11-13,
  `outputs/results/selector_tables/`, `scripts/30` + `31`; DocVQA val first 3,000 questions,
  InfographicVQA val all 2,801; about 10 candidate bands per question; DocVQA / InfoVQA ANLS).**
  The tables reproduce F10 (attention band 0.813 / 0.488).
  - *Controls that were missing:* blurry page 0.649 / 0.353; a random band 0.706 / 0.387
    (+0.057 / +0.034); always the top band 0.726 / 0.368; attention band 0.813 / 0.488
    (+0.163 / +0.135). So placement by attention is worth about +0.10 over a random band on both
    sets; a position prior explains little.
  - *"Where" ceiling:* the best of the candidate bands scores 0.906 / 0.665, above Stock-560
    (0.850 / 0.561) by +0.056 [+0.046, +0.066] / +0.104 [+0.088, +0.117]. That is a maximum over
    about ten tries and is inflated by lucky answers: counting a band only if a neighbouring
    candidate does at least as well gives 0.853 / 0.518 (level with Stock-560 on DocVQA, only
    +0.03 above the attention band on InfoVQA; this criterion is too strict on tall pages, where
    candidates are 2–3 rows apart). The band with the highest gold log-probability scores
    0.882 / 0.609. The true headroom for a better selector lies between +0.04 and +0.09 on
    DocVQA and between +0.03 and +0.18 on InfoVQA; a placebo test (sharp rows from the wrong
    place or page) is needed to pin it down.
  - *"Whether":* the attention band helps on 27.0% / 22.5% of questions, hurts on 3.6% / 5.5%,
    changes nothing on about 70%. A perfect gate with the attention band reaches 0.834 / 0.529
    while sharpening only 25% / 22% of questions.
  - *Training-free gate signals are too weak:* first-token probability, margin and entropy
    predict "the page is wrong" with AUROC 0.77–0.81 but "sharpening helps" with only
    0.70–0.72 / 0.58–0.59. Agreement of the two answers predicts it (0.91 / 0.77) but needs the
    second pass.
  - *In time terms (F12's times, same caveats: no preprocessing, identical-copy batches):*
    one request at a time, random, confidence and entropy gates never beat the stock line
    (best margin 0); a perfect gate would give +0.062 / +0.094 at 15–20% sharpened; a perfect
    gate with the best band +0.114 / +0.191. In batches of 8, always sharpening is +0.051 /
    +0.076 above the stock line, a confidence gate +0.074 / +0.081, a perfect gate +0.154 /
    +0.165.
  - *Reliability signal is modest:* when the page answer and the band answer agree (60% / 42%
    of questions) the answer scores 0.876 / 0.616; when they differ 0.717 / 0.394.
  - *Consequences:* (1) a trained "where" selector has real room, especially on infographics,
    but how much is real is not yet known; (2) a single-request win through gating needs a
    near-perfect gate, which confidence does not give, so it is a long shot; a single-request
    win is more plausible on the encoder side (banded encoding, blank-region pruning) or with a
    much better "where"; (3) in batches the method already sits above the stock line and a
    cheap confidence gate adds a little.

- **F14. Encoder-side gate (2026-11-13, `scripts/32`, `outputs/results/encoder_levers/`; rule in
  `notes/decisions.md`, "Encoder-side gate"). Outcome: banded encoding DEAD (no time saving),
  blank-window pruning KILLED (accuracy), the stock Hugging Face vision path is wasteful.**
  - *Timing* (A40 alone, 24 items per set at batch 1; batch 8 on 15 DocVQA items only, the run
    was cut short; ms per item, fast prefill for everyone). The same vision computation on the
    valid patches only with a reshape-mean pool (`banded-N-1`) against the stock call (which also
    encodes the processor's padding and pools with a one-hot matrix product): vision at batch 1
    113.2 → 83.3 ms at 560 (−26%) and 310.6 → 178.5 at 1120 (−43%); at batch 8 117.3 → 74.4
    (−37%) and 342.2 → 175.0 (−49%). Time to first token at batch 1: 199.6 → 169.9 (560),
    446.4 → 314.9 (1120). Trimmed ladder at batch 1: 94.9 / 106.3 / 169.9 / 314.9 ms for 140 /
    280 / 560 / 1120; batch 8: 34.5 / 62.7 / 126.2 / 276.4. The trimmed path gives the same
    answers: against the stored Stock-560 run on the same 500 questions +0.001 [−0.001, +0.004]
    (DocVQA) and +0.010 [+0.001, +0.019] (InfoVQA); token cosine median 0.994 / 0.984 (minimum
    0.74 / 0.67 on a few tokens, bf16). **Consequence:** F12's stock times were inflated; every
    timing must give the stock model the trimmed path.
  - *Banded encoding:* vision at 560 is 83.3 / 78.5 / 83.8 / 89.1 ms for 1 / 2 / 4 / 8 bands
    (encoder cost about linear in patches); accuracy with 4 bands −0.000 [−0.020, +0.020]
    (DocVQA), −0.025 [−0.054, +0.004] (InfoVQA). No saving: dead.
  - *Blank-window pruning* (accuracy on 500 questions per set, every 4th validation question,
    paired against the one-band reference): threshold 0.02 keeps 61% / 93% of windows and loses
    −0.042 [−0.068, −0.018] / −0.018 [−0.041, +0.003]; threshold 0.05 keeps 57% / 88% and loses
    −0.069 / −0.046; at the 1120 budget, threshold 0.02 keeps 53% / 89% and loses −0.027
    [−0.047, −0.007] / −0.017 [−0.037, +0.003]. Timing at 560 (threshold 0.02, DocVQA): time to
    first token −8% at batch 1, −23% at batch 8. By the rule (kill if the drop exceeds 0.030 on
    either set): KILLED at 560; at 1120 it fails the pass bar. The skeptic's pitfalls (filler
    token taken from the first blank window, standard deviation over colour channels, an
    averaging test that skips faint marks) were not fixed and may explain part of the loss.
  - *Side result:* trimmed Stock-1120 scores 0.865 / 0.647 against Stock-560's 0.847 / 0.578 on
    the same questions, at 315 against 170 ms (batch 1).

- **F15. Trained one-shot row selectors fail (2026-11-13, `scripts/34`, run on the pod's CPU,
  `outputs/results/selector_tables/heads/heads.md`; rule in `notes/decisions.md`, "Selector
  heads").** Heads of 0.17–0.22M parameters trained on the 3,000-question training table (train
  splits only, de-duplicated against the evaluation images), 40 epochs, 3 seeds, scored by lookup
  on the 3,000 + 2,801 validation questions (DocVQA / InfoVQA ANLS; attention band 0.813 / 0.488;
  random band 0.706 / 0.387):
  - starting from the attention selector: CNN 0.780 ± 0.006 / 0.446 ± 0.007; Transformer
    0.779 ± 0.005 / 0.426 ± 0.001; per-cell MLP (no spatial context) 0.800 ± 0.002 / 0.434 ± 0.002;
  - from scratch: CNN 0.790 ± 0.004 / 0.448 ± 0.003; Transformer 0.785 ± 0.005 / 0.452 ± 0.001;
  - inputs (CNN, from attention): last-token attention 0.780 / 0.442; layer 29 only 0.788 /
    0.443; question-token attention 0.784 / 0.439; both 0.780 / 0.446;
  - shuffled labels: 0.702 / 0.385 and 0.701 / 0.380 (the random-band level), so the heads do
    learn something real;
  - learning curve (CNN, both inputs): 25% of the data 0.779 / 0.440; 50% 0.783 / 0.451; 100%
    0.780 / 0.446: flat;
  - the heads' "sharpening helps" output has AUROC 0.65 / 0.60, below first-token entropy's
    0.72 / 0.59 from F13;
  - a 6-epoch test had from-scratch heads level with attention (0.811 / 0.488), so longer
    training drifts away from the attention prior (overfitting).
  Outcome: FAIL (needed ≥ +0.015 over the attention band on both sets); no head beats attention,
  architecture does not matter, more data would not help. Consistent with LearnPruner's null
  result (arXiv 2604.23950) and LookZoom's fixed-window finding. `mamba-ssm` did not install on
  the pod, so there is no Mamba head.

- **F16. Placebo and recall probe (2026-11-13, `scripts/33`, 500 questions per set, every 5th
  row of the validation tables, `outputs/results/selector_tables/probe/`; rule in
  `notes/decisions.md`, "Selector ceiling").** Placebo: 8 bands of sharp rows taken from another
  page, placed exactly as real sharp rows. Real headroom = (best real band − attention band) −
  (best placebo band − mean placebo band):
  - DocVQA: +0.078 − 0.108 = **−0.030 [−0.058, −0.002]**: the "best band" ceiling is luck; the
    attention band is as good as single-band selection gets on documents.
  - InfographicVQA: +0.178 − 0.087 = **+0.091 [+0.057, +0.124]**: real headroom.
  - Placebo bands (sharp but irrelevant text) hurt against the blurry page: −0.059 / −0.028.
  - Caveats: 8 placebo against about 10 real candidates; the null uses the placebo mean, the
    real gap uses the attention band (as pre-registered); placebo text from another page may
    distract more than real off-target rows.
  - Recall (same questions; stored stock on the same questions: DocVQA 0.687 / 0.810 / 0.872,
    InfoVQA 0.363 / 0.468 / 0.562 for 140 / 280 / 560): attention band 0.844 / 0.480; two
    attention bands 0.859 (+0.015 [−0.006, +0.037], about 383 image tokens) / 0.502 (+0.022
    [−0.004, +0.051], 318); 5-row band 0.862 (+0.018 [+0.000, +0.036], 341) / 0.498 (+0.018);
    **6-row band 0.873 (+0.029 [+0.007, +0.051], about 384 tokens), level with Stock-560 (0.872,
    about 530 tokens) on DocVQA** / 0.496 (+0.016, not significant).
  - Rule outcome: the large-prize condition (≥ +0.05 on both sets) FAILS, so LLM training for
    the pointer is not justified; on InfoVQA the real headroom (+0.09) is above the small-head
    threshold, but F15's heads did not capture any of it.

- **F17. Free selectors from the stored first-look features (2026-11-13, `scripts/35`,
  `outputs/results/selector_tables/free_selectors/`; tricks from the verified literature list,
  `notes/related_work.md` section 19).** All within about 0.005 of the attention band (0.812 /
  0.488): late-layer pooling 0.814 / 0.485; row smoothing 0.813 / 0.490; position-prior
  correction 0.812 / 0.487; the top 1 / 3 / 5 / 10 heads ranked on the training table 0.809 /
  0.487 … 0.814 / 0.485 (the 32 heads score 0.60–0.64 each on the training table: nearly
  interchangeable); single layers 23 / 35 / 41: 0.806 / 0.477, 0.812 / 0.484, 0.807 / 0.475. The
  read-out published for Gemma 4 E4B (question tokens, layers 17 and 23, arXiv 2610.15855):
  0.787 / 0.446, worse than ours by 0.025 / 0.042.

- **Independent audit of all findings (2026-11-13, a sub-agent reading the notes and result files
  cold; about 40 headline numbers matched their files).** Its verdict, which stands until the
  listed checks are done:
  - *Solid:* the stock ladder; F1; F10 on DocVQA (+0.031 at equal tokens, full set); the batch-1
    loss in F12.
  - *F10 on InfoVQA is at risk:* the interval resamples questions, but there are only 1,785
    images for 8,150 questions; a page-level bootstrap may push its lower bound (0.005) to zero.
    No random-band or fixed-band control exists on the full sets (on the located subset a random
    band already gave +0.055; 28% of DocVQA questions select the top band).
  - *The batch-8 time win in F12 is NOT established:* (1) the timer excludes CPU preprocessing,
    and ours needs two processor calls where the stock model needs one (the hybrid arm, which
    made the same two calls, measured 68.5 ms against 18.0 ms for Stock-280); added in, the win
    over Stock-280 disappears and the win over the mixture shrinks or ties; (2) the 60 items come
    from about 10 distinct pages, so the intervals are far too tight; (3) the InfoVQA sample is
    cheaper than the full set (181 image tokens against 221); (4) the DocVQA win over Stock-280
    exists only with cache reuse; (5) batches were 8 copies of one item; (6) accuracy was measured
    on a different code path. Required before any time claim: end-to-end timing including
    preprocessing, on a few hundred randomly drawn pages in mixed batches, with accuracy
    re-scored on the timed path.
  - *Training:* nothing trained has beaten a stock budget that matters (B and P lose to
    Stock-140; H ties its control). The control Bwide (+0.024 on InfoVQA at Stock-140's latency)
    was dismissed as dataset adaptation without an out-of-domain check.
  - *Against the grader's list today:* "baseline beaten on 2+ datasets" holds on tokens only and
    only against Stock-280; "some training" and "CNN vs Transformer" are not met.
  - *Analyses the stored data can answer with no GPU* (to be run on a rented CPU): page-level
    bootstrap of F10; win/loss tables and how often sharpening hurts; the oracle-gate and
    random-gate frontier (at batch 8 a coin-flip mix of Stock-140 and ours may already sit above
    the stock line, so the head must beat that chord); a training-free gate from the peakedness
    of row attention; why the one-pass variant fails (read-out position or placement); the
    position prior ("always the top band"); whether region sharpening adds to budget routing
    (oracle over {140, ours, 280, 560} against the oracle over stock budgets); gain by page
    geometry and answer type; full-set time predicted from the per-stage timing fit; robustness
    of layer 29 against layers 23 / 35 / 41.
  - *Stale statements found and to be cleaned up in the write-up:* `outputs/results/attn_full/summary.md`
    still lists the estimated 131 / 141 ms (measured 165–201 ms at batch 1); the check in
    `notes/results_log.md` (2026-11-12) "passes" only with that estimate; `notes/related_work.md`
    sections 8, 10, 11 and 13 contain novelty statements superseded by sections 14–16;
    `decisions.md` announced a band-5 setting that was not run; sections 1–3, 5 and 7 of this
    file and `README.md` still describe the merger project.

- **F18. Strict timing, single requests (2026-11-14, `scripts/38`, commit `7811794`, RTX PRO 4500
  Blackwell 32 GB, `outputs/results/refiner_run/strict_timing/`).** PIL image → first token,
  batch 1, 120 distinct pages per set, median of 3 repetitions, trimmed vision path and fast
  prefill for every arm; self-tests pass (stock 0.95–1.0, two-pass vs slow reference 0.95–1.0,
  n = 20). Mean ms, DocVQA / InfoVQA:

  | Arm | image tokens (DocVQA) | DocVQA | InfoVQA |
  |---|---|---|---|
  | Stock-140 | 129 | 112.9 | 113.8 |
  | Stock-280 | 261 | 114.8 | 114.9 |
  | Stock-560 | 529 | 128.6 | 138.7 |
  | Stock-1120 | 1084 | 191.2 | 208.9 |
  | zoom, 3 sharp rows | 258 | 228.8 | 240.8 |
  | zoom, 6 sharp rows | 387 | 228.7 | 237.0 |
  | untouched HF path 140 / 280 / 560 / 1120 | – | 123.9 / 125.7 / 154.2 / 309.7 | – |

  - LLM time is flat on this GPU (66–71 ms from 129 to 1084 image tokens); only preprocessing
    and vision grow. So the stock ladder is nearly free up to 560 for single requests.
  - Zoom costs +100 ms over Stock-560 and +28–38 ms over Stock-1120 (CIs far from 0): by the
    reading fixed beforehand it is NOT a time win for single requests.
  - The trimmed stock path is 9–38% faster than the untouched Hugging Face path (confirms F14).
- **F19. Budget-ladder self-distilled refiner (2026-11-14, `scripts/36` / `scripts/37`, commit
  `7811794`, `outputs/results/refiner_run/refiner/`, summary in
  `outputs/results/refiner_run/summary.md`).** Student = stock tokens at budget R + zero-init
  residual module that sees only those tokens; teacher = the same frozen model at budget 4R;
  KL on teacher-forced answer tokens; 3,998 rows of the 4,000-row mix (sha `878b43aa…99b3`),
  lr 1e-3, accumulation 8; Gemma fully frozen (asserted), step 0 equals stock (arms vs stock
  max |Δlogit| 0). 11 arms trained in one process (1.51 samples/s at 140, 0.83 at 280). Arms of
  about 1.40–1.42M parameters: MLP, CNN (one 3×3 conv), Transformer (one layer), 3 seeds each,
  plus two leave-one-dataset-out MLPs. Evaluation: 2,000 questions per set, greedy, the stock
  row in the same batch as paired reference; paired bootstrap, 2,000 resamples.

  Seed-averaged ANLS gain over stock at the same budget [paired 95% CI] (seed spread):

  | Rung (stock InfoVQA / DocVQA) | Arm | InfoVQA | DocVQA | Module ms |
  |---|---|---|---|---|
  | 140 (0.341 / 0.638) | CNN | +0.016 [+0.005, +0.028] (0.007) | +0.041 [+0.029, +0.054] (0.003) | 0.4 |
  | | MLP | +0.015 [+0.003, +0.027] (0.002) | +0.034 [+0.021, +0.047] (0.005) | 0.2 |
  | | Transformer | −0.001 [−0.013, +0.011] (0.025) | +0.015 [+0.003, +0.029] (0.012) | 0.8 |
  | 280 (0.458 / 0.777) | CNN | +0.020 [+0.009, +0.031] (0.001) | +0.020 [+0.011, +0.029] (0.009) | 0.4 |
  | | MLP | +0.011 [−0.000, +0.023] (0.019) | +0.007 [−0.002, +0.018] (0.015) | 0.2 |
  | | Transformer | −0.013 [−0.025, −0.001] (0.007) | +0.002 [−0.009, +0.012] (0.013) | 0.8 |

  - *Rule (fixed beforehand in `decisions.md`):* best architecture ≥ +0.015 on both sets with CIs
    excluding 0. **CNN: PASS at 140 and at 280 → two operating points, two datasets.** MLP: pass
    at 140, fail at 280. Transformer: fail at both.
  - *Architecture:* CNN − Transformer +0.017 / +0.026 at 140 and +0.033 / +0.018 at 280 (all CIs
    exclude 0; larger than the seed spread on 3 of 4 cells) → CNN > Transformer holds. CNN − MLP
    +0.001 [−0.007, +0.009] / +0.007 [−0.000, +0.015] at 140 and +0.008 [+0.000, +0.016] /
    +0.012 [+0.005, +0.020] at 280: smaller than the MLP's seed spread, so "CNN > MLP" is NOT
    claimed; what holds is that the CNN is the only arm stable across seeds at 280 (MLP seed 0
    gains nothing there: +0.001 / −0.001).
  - *Held-out (leave-one-dataset-out MLP, seed 0; bar +0.01):* at 140, no-DocVQA arm on DocVQA
    +0.022 [+0.008, +0.036] (pass), no-InfoVQA arm on InfoVQA +0.008 [−0.004, +0.021] (fail); at
    280, +0.008 [−0.004, +0.019] and −0.004 [−0.017, +0.009] (both fail, but the in-domain
    seed-0 MLP is no better there). Transfer is not established; it should be re-tested with the
    CNN.
  - *Caveat on "same time":* against Stock-R the refiner adds 0.4 ms. But Stock-2R costs only
    +2 ms (140 → 280) and +14–24 ms (280 → 560) on this GPU (F18) and is far more accurate, so
    the refiner improves each budget rather than replacing a higher one. Refined-280 (0.478 /
    0.797 at about 115 ms) is a new point between Stock-280 and Stock-560 (0.561 / 0.851 on the
    full sets at 129–139 ms).

- **F20. In-encoder foveation, oracle gate 1 (2026-11-16, `scripts/45`, `src/merger/fovea.py`,
  commit `b084bb3`, pod `yw16ly2lgp3lr1`): KILL under the rule fixed before results.** Idea
  tested: all patches of the 1120-budget image through the first L ViT layers, question-relevant
  6×6-patch cells kept sharp, every other 2×2 block merged into one token, remaining layers on
  the mixed set; everything frozen; selector = oracle (Stock-1120 layer-29 last-token
  attention). 500 + 500 validation questions (InfoVQA / DocVQA), full tables in
  `outputs/results/fovea_gates/gate1/summary.md`.
  - *Self-test exact:* keeping 100% reproduces the stock 1120 tokens (max abs diff 0.0, 20/20
    answers equal), so the collapse below is not a code error.
  - *Uniform merging (nothing sharp) collapses at every layer:* 0.105 / 0.050 (L2), 0.096 /
    0.049 (L4), 0.101 / 0.051 (L8), against Stock-280 0.470 / 0.801 with the same 260 LLM
    tokens. The frozen encoder + frozen LLM do not read merged tokens.
  - *Oracle cells, 25% sharp:* 0.569 / 0.780 at L4, against Stock-560 0.556 / 0.858 with the
    same token count and Stock-1120 0.617 / 0.874. Oracle band, 25%: 0.583 / 0.859, the best
    setting, still −0.033 [−0.068, +0.002] / −0.016 [−0.040, +0.009] to Stock-1120 and only
    level with Stock-560, which costs about half the time. 50% sharp: 0.593 / 0.786.
  - *The merge layer does not matter:* L0 (merge the patch embeddings) 0.565 / 0.765, L2
    0.566 / 0.761, L4 0.569 / 0.780, L8 0.567 / 0.772. Running early layers on all patches
    buys nothing over cropping the input, which removes the reason for doing it inside the
    encoder.
  - *Oracle − random is huge* (+0.335 [+0.291, +0.380] / +0.581 [+0.538, +0.622] at 25%), but
    this mostly says the merged region carries nothing readable, so the answer has to sit in
    the sharp cells. It is not evidence that the method works.
  - *Time:* vision drops from 73 ms to 24–64 ms, but totals were 88–105% of Stock-1120 because
    the timing built the prompt through 96×96 placeholder images (about 30 ms of artefact, see
    `notes/decisions.md`). Without the "pre" stage o_L4_f25 is 81 ms against 131 ms. The
    verdict does not depend on time: no setting reaches the accuracy bar.
  - *Design flaw of this gate (the assistant's):* a merged cell's page token is a 36-patch
    average of high-resolution features, the old Arm A construction (F1), known to be
    unreadable. The two-scale control (stock low-budget page pass + separately encoded sharp
    band) separates "mid-stack merging" from "coarse tokens built by averaging"; gate 2
    (learnability) is decided on that control, not on this gate.

- **F21. Un-pooling (2026-11-16, `scripts/48`, commit `7de1e30`): dead as a training-free method.**
  Same encoder pass, smaller pooling window handed to the frozen LLM (k = 2: 2.25× the tokens;
  k = 1: 9×). 500 + 500 questions, InfoVQA / DocVQA, difference to the 3×3 reference at the same
  encoder budget: k = 2 at 280 −0.042 [−0.071, −0.014] / −0.063 [−0.090, −0.035]; at 560 −0.006 /
  −0.014 (CIs include 0); at 1120 −0.025 [−0.051, +0.001] / −0.023 [−0.046, −0.002]. k = 1:
  −0.07 to −0.15 everywhere, and 912 ms at 1120 (9,377 tokens; LLM time is no longer flat:
  58 ms at 1,081 tokens, 116 ms at 2,344, 734 ms at 9,377). The frozen LLM reads only tokens
  that look like 3×3 averages; finer tokens are out of distribution even though they carry more
  information. Tables: `outputs/results/fovea_gates/unpool/summary.md`.
- **F22. Two-scale control (2026-11-16, `scripts/50`, commit `15e73f0`): accuracy bar met,
  time bar not met as implemented; timing incomplete.** Stock page pass at 280 or 560 + a
  full-width band of the 1120-density grid encoded in its own pass (oracle = Stock-1120
  attention, or random), one LLM pass; the oracle's own pass is not counted. 500 + 500
  questions (InfoVQA / DocVQA), Stock-1120 = 0.617 / 0.874:
  - page 280 + 25% oracle band (521 tokens): 0.607 / 0.888, i.e. −0.010 [−0.041, +0.021] /
    +0.013 [−0.004, +0.033]; random band 0.515 / 0.840.
  - page 280 + 50% oracle band (780 tokens): 0.623 / 0.888, +0.006 [−0.022, +0.033] / +0.014
    [−0.001, +0.031]; random 0.560 / 0.861.
  - page 560 + 25% oracle band (791 tokens): 0.632 / 0.892, +0.015 [−0.015, +0.046] / +0.018
    [−0.000, +0.037]; random 0.594 / 0.876.
  - page 560 + 50% oracle band (1,051 tokens): 0.643 / 0.899, +0.026 [+0.001, +0.052] / +0.025
    [+0.009, +0.042]: above Stock-1120 on both sets at the same token count; random 0.588 /
    0.894 (random is also above Stock-1120 on DocVQA, +0.019 [+0.005, +0.036]).
  - *Oracle − random:* +0.091 / +0.048 (280, 25%), +0.063 / +0.027 (280, 50%), +0.037 / +0.017
    (560, 25%), +0.055 / +0.005 (560, 50%). A random band alone adds +0.03 to +0.09 over the
    stock page (the placebo effect of F16 again), so a selector can earn at most the
    oracle − random part.
  - *u_L16 (6×6 average of the final 1120 features, 260 tokens):* 0.334 / 0.458, against
    Stock-280 0.470 / 0.801 and gate 1's mid-stack merge 0.10 / 0.05. Both causes of gate 1's
    collapse are real; mid-stack merging is the larger one.
  - *Time (InfoVQA 60 pages; DocVQA only 11 pages, the pod stopped early):* totals are 93–122%
    of Stock-1120, so the rule as written says KILL on time. But vision + LLM is 71.5 ms
    (280 + 25%) against 132 ms for Stock-1120; the loss is all in preprocessing: 106 ms against
    48 ms (Stock-1120) and 16 ms (Stock-280), because the script resizes and patchifies the
    whole page at 1120 size and then cuts the band, on top of the page's own preprocessing and
    extra overhead. Cropping the band from the original image before resizing should bring
    "pre" to about 30 ms. The verdict is therefore held until the timing is re-measured with
    that path (run of 2026-11-17, rule in `notes/decisions.md`).

- **F23. Refiner run 2 (2026-11-16/17, pod `2s7fjbi5ds1d30`, pipeline commit `0434e91`): the
  refiner's gain is real but small, does not grow with capacity or with patch input, and does
  not transfer beyond text-reading tasks.** Tables: `outputs/results/refiner_run2/summary.md`.
  - *Gap-closed rule (fixed before results): neither STRONG nor MODERATE.* Share of the gap to
    the next stock budget closed, InfoVQA / DocVQA: rung 140 conv 14.5% [5.7, 23.8] / 30.4%
    [22.7, 38.4]; rung 280 conv 20.8% / 28.6%, convL 16.8% / 32.8%. No arm reaches 33% on both.
  - *Run 1 replicates:* conv gain over stock +0.017 / +0.042 at 140, +0.019 / +0.020 at 280
    (2,000 questions per set, 3 seeds, all CIs exclude 0).
  - *More capacity does not help:* convL (4.99M) − conv (1.41M): CIs include 0 on both sets at
    both rungs.
  - *Reading the unpooled patches does not help:* pconv − conv −0.001 [−0.007, +0.004] /
    −0.002 [−0.007, +0.003] at 140 and −0.002 / −0.000 at 280. pconvL: one of three seeds
    diverged at rung 140 (DocVQA 0.058).
  - *Transfer (conv, gain over stock; correction 2026-11-21: ChartQA and TextVQA are NOT unseen, their train splits are in the training mix (600 rows each), so they are trained-on family; only OCRBench, AI2D, MMStar and POPE were never trained on):* rung 140: ChartQA +0.045
    [+0.033, +0.057], TextVQA +0.017 [+0.006, +0.029], OCRBench +0.022 [+0.007, +0.038], AI2D
    −0.000, MMStar +0.010 [−0.003, +0.024], POPE accuracy −0.016 [−0.024, −0.007]. Rung 280:
    everything within ±0.01 with CIs including 0, except POPE +0.009 [+0.001, +0.017]. So at
    140 it helps text-reading sets, hurts POPE slightly; at 280 (Gemma's default) it is
    neutral off the training family.
  - *Leave-one-dataset-out (seed 0):* conv without DocVQA still gains on DocVQA +0.031 (140) /
    +0.016 (280); without InfoVQA on InfoVQA +0.014 / +0.003 [−0.007, +0.014].
  - *Run-1 Transformer arm on transfer sets:* at or below stock nearly everywhere, at 280
    OCRBench −0.032 [−0.047, −0.018], MMStar −0.028; CNN > Transformer holds.
  - *Stock sanity caveats:* MMStar stock 0.358 is low because the 32-token cap cuts off 463 of
    1,500 answers before a letter (same cap for every row); ChartQA loses 66 of 1,250 to
    number words. No published Gemma 4 E4B numbers exist for these sets.
  - Run B (5M arm on the 28,322-row mix, about 12 h ≈ $8.6) and Run C (≈ $2.2) did not run.
    Given "more capacity does not help" at 4,000 rows, the case for Run B is weak; it would
    test more data only. The mix is on the pod's host-local volume
    (`/workspace/mix_32k_store`, sha256 `6fcbeda2…`), or rebuild with `scripts/43`.

- **F24. Two-scale control, crop-first re-run (2026-11-17, `scripts/50` `--band-path crop`,
  commit `6cc9264`, pod `h4531rakh9mgq0`, RTX PRO 4500, so times are not comparable with F22):
  PASS under the rule, with an oracle band.** Tables:
  `outputs/results/fovea_gates/twoscale2/summary.md`. Timing complete (60 pages per set).
  - *Passing settings (difference to Stock-1120, InfoVQA / DocVQA; time as % of Stock-1120):*
    page 280 + 50% oracle band +0.006 [−0.023, +0.031] / +0.009 [−0.006, +0.025] at 81.6% /
    77.6%; page 560 + 25% oracle band +0.016 [−0.015, +0.047] / +0.020 [+0.003, +0.037] at
    84.2% / 83.8% (time CIs reach about 87%). Page 280 + 25%: −0.010 [−0.042, +0.021] / +0.013
    at 76.1% / 71.8%, misses only the InfoVQA CI bound.
  - *Where F22's time went:* cutting the band out of a full-page resize cost 53–66 ms; cropping
    first costs 10–13 ms (25%) or 18–26 ms (50%). Old path re-timed on this GPU: 95–112% of
    Stock-1120. Crop-first and old path give the same first token on 477 of 480 cases.
  - *Thread oversubscription found:* torch started 128 CPU threads on a 27-core quota; the
    processor then took 101 / 116 ms (budget 1120 / 280) against 55 / 10 ms with 8–32 threads.
    This run pins threads for all settings. Not checked: whether earlier timing runs (F18, F22)
    were affected.
  - *Realistic selector (band from the page pass's own layer-29 attention, accuracy only):*
    page 280 + 25%: 0.605 / 0.873, i.e. −0.002 [−0.025, +0.020] / −0.015 [−0.028, −0.003] to
    the oracle and −0.011 / −0.002 to Stock-1120; page 560 + 25%: 0.626 / 0.891, −0.007 /
    −0.003 to the oracle, +0.009 / +0.017 [+0.000, +0.035] to Stock-1120. It picks the oracle's
    band on only 40–58% of questions but scores nearly the same.
  - *Reading:* this is the zoom of F9–F17 with honest preprocessing, not a new method. The
    attention selector needs an extra LLM pass (about 65–70 ms on this GPU, flat in tokens),
    which puts page 280 + 25% at roughly 233 ms against Stock-1120's 220 ms (estimate, not
    measured in this run). The selector is the whole problem: an LLM-free one would turn the
    oracle rows into a real method, and trained one-shot selectors already failed (F15). F22's
    "early stop" was most likely the pipeline finishing normally (stop at 21:40:31 UTC = end
    of timing + 300 s grace); only the local copy was incomplete.

- **F25. Confidence-gated self-zoom (nothing trained): no WIN; PARTIAL at page 560 (DocVQA
  only); NO at page 280. 2026-11-17, RTX PRO 4500, 500 + 500 test questions, 60 + 60 timed
  pages, thresholds fixed on a separate calibration split before the test (commit d72b50b).**
  - The gate works. First-token entropy predicts a wrong first look with AUROC 0.85 pooled on test (0.83 on calibration), and beats a random gate at the same zoom rate at 7 of 8 points with the CI excluding 0 (+0.015 to +0.038 ANLS).
  - The zoom is too expensive for the gate to matter. Always zooming costs 104–108% (page 280) and 116–120% (page 560) of Stock-1120 time and only matches Stock-1120 accuracy (280: −0.012 / −0.001; 560: +0.002 / +0.016, InfoVQA / DocVQA). The second look costs about 108 ms (band preprocessing 10 + band encoder 30 + second LLM pass 70) on top of a 115–142 ms first look; Stock-1120 is 207–216 ms. LLM time is flat in tokens (66–71 ms per pass), so any two-pass method pays about 30% of Stock-1120 time for the second pass alone.
  - InfographicVQA: every operating point lies on the stock line (a mixture of Stock-560 and Stock-1120 at the same time): −0.004, −0.006, −0.004, −0.001, all CIs include 0. ANLS 0.577 / 0.591 / 0.591 / 0.605 at 80% / 89% / 88% / 94% of Stock-1120 time (Stock-1120 0.617, Stock-560 0.557 at 66%).
  - DocVQA, page 560: T_a 0.877 at 69.6% (Stock-1120 +0.003 [−0.013, +0.018]; stock line +0.019 [+0.008, +0.031]); T_b 0.888 at 80.0% (Stock-1120 +0.014 [−0.001, +0.029]; stock line +0.024 [+0.010, +0.039]). Stock-560 is 0.857 at 67%. So on DocVQA the method gives Stock-1120 accuracy or slightly more at 70–80% of its time; the gain over Stock-560 is +0.020 / +0.031.
  - DocVQA, page 280: below Stock-1120 (−0.025 / −0.013) and on the stock line.
  - Two bands (accuracy only, always zoom, slower than Stock-1120): page 560 0.632 / 0.892, Stock-1120 +0.015 [−0.014, +0.043] / +0.018 [+0.002, +0.034].
  - KV-cache reuse in the second pass: no time saved at 280 (slightly slower), impossible at 560, and the first token differs from the non-KV run on almost every zoomed page; not used.
  - Caveat: the zoom rate on the 60 timed pages differs from the rate on the 500 questions (InfoVQA 560 T_a 0.43 timed vs 0.30 eval; DocVQA 280 T_b 0.32 vs 0.44), so the reported time shares are off by several points in both directions. No verdict changes: the InfoVQA points fail on accuracy, not time.
  - Against the project criterion (above stock at the same measured time, two operating points, two datasets): met on DocVQA only. Not met.
  - **Corrections made on 2026-11-17 after F26/F27:** (1) the KV-reuse bullet above is withdrawn. That run had a bug: the attention mask covered only the suffix, and transformers pads a short mask with zeros (`masking_utils.py` L205–214), so the suffix could not see the cached page. KV reuse works (F26). (2) "LLM time is flat in tokens" holds only on the workstation RTX PRO 4500 used here. On the RTX PRO 4500 Server Edition the LLM stage is 33 / 48 / 81 ms at 296 / 565 / 1118 prompt tokens, and on an RTX A4000 71 / 121 / 203 ms (F26, F27).

- **F26. Single-prefill self-zoom (`ap`, nothing trained): PARTIAL. One operating point above
  the stock line on both sets and both devices; the low point fails. 2026-11-17, 500 + 500 test
  questions, 60 + 60 timed pages, device a = RTX PRO 4500 Server Edition, device b = RTX A4000.
  Rule in `notes/decisions.md` (commit abbee7b) before results; results in
  `outputs/results/prefill_zoom/` (commit c0e251b).**
  - Method: [page][question] is prefilled once and cached. The band is read from layer-29 attention of the last prefix token. [band][question][generation prompt] is appended on the same cache, so the page is never processed twice. `ap_skip` also runs layers 24–41 on the last position only.
  - Why this is exact on Gemma 4 E4B: layers 24–41 read the keys and values stored by layers 22/23 (`modeling_gemma4.py` L1186–1191, L1198–1212, L1388–1445; `cache_utils.py` L229–277). Runtime check: zeroing every non-last position at the outputs of layers 24–41 leaves the last-position logits bitwise identical on 120 / 120 inputs on both devices. Details in `notes/gemma4_internals.md`.
  - The stock rows already use the same skip (`FastPrefill`, in use since F12/F18), so the comparison is fair. The plain Hugging Face path is 13–17% slower end to end.
  - Accuracy (InfoVQA / DocVQA): Stock-280 0.473 / 0.802, Stock-560 0.557 / 0.857, Stock-1120 0.617 / 0.874; two-pass zoom p280 0.605 / 0.873, p560 0.619 / 0.890; `ap_p280` 0.586 / 0.869; `ap_p560` 0.629 / 0.893. Skip and no-cache variants are within ±0.002 of `ap`.
  - Time, InfoVQA / DocVQA ms. Device a: Stock-560 112 / 110, Stock-1120 220 / 219, two-pass p560 203 / 201, `ap_p560` 209 / 205, **`ap_p560_skip` 174 / 172 (79.4% / 78.5% of Stock-1120)**, `ap_p280_skip` 132 / 129. Device b: Stock-560 294 / 288, Stock-1120 562 / 559, **`ap_p560_skip` 433 / 428 (77.1% / 76.6%)**, `ap_p280_skip` 299 / 297.
  - High point: `ap_p560_skip` − Stock-1120 = +0.013 [−0.017, +0.044] / +0.018 [−0.000, +0.038] at 77–79% of its time: above the stock line, PASS on both devices. `ap_p560` − Stock-560 = +0.072 [+0.042, +0.101] on InfoVQA.
  - Low point: `ap_p280_skip` costs 102–117% of Stock-560 time and its gain over Stock-560 (+0.030 [−0.005, +0.063] / +0.014 [−0.006, +0.035]) does not clear the line. Fails.
  - Weakness found: the band read from the question-only prefix (no generation prompt) equals the validated two-pass band on only 49% / 60% of questions at 280 and 43% / 60% at 560. F27 fixes this.
  - Cost ≈ $1.06.

- **F27. Multi-turn single-prefill zoom, always (`mt`) and entropy-gated (`mtg`): WIN by the
  pre-written rule, with thin margins. Nothing trained. 2026-11-17, same split and devices as
  F26 (device b on a new, CPU-starved A4000 host). Rule and continuation-choice procedure in
  `notes/decisions.md` (commit 70b827f) before results; results in
  `outputs/results/prefill_zoom_v2/` (commit b80f457).**
  - Method: step 1 is the exact stock prompt including the generation prompt, so the first look gives the stock first token, its entropy (the F25 gate) and the validated band. If the gate fires, step 2 appends on the same cache an empty model turn and a new user turn [band][question]. If it does not fire, the request is a plain stock request with no extra cost. Layers 24–41 run on the last position only in both steps.
  - Continuation wording chosen on a 300 + 300 calibration split before any test row: c1 (empty model turn) 0.7557 mean ANLS, c2 (fixed phrase) 0.7451, c3 (first-look answer) 0.7368.
  - Band check: step 1's band equals the stored two-pass band on 1000 / 1000 questions per budget.
  - Results, InfoVQA / DocVQA ANLS; difference to the stock line (mixture of the two neighbouring stock budgets at the same measured time) on device a; time as % of Stock-1120 on device a and b:

    | Point | ANLS | − stock line (device a) | Time a | Time b | Passes on both devices |
    |---|---|---|---|---|---|
    | mt_p280 | 0.598 / 0.868 | +0.029 [−0.004, +0.058] / +0.004 | 60 / 60% | 72 / 76% | no |
    | mt_p560 | 0.639 / 0.885 | +0.049 [+0.024, +0.074] / +0.013 [−0.003, +0.031] | 79 / 79% | 93 / 96% | yes |
    | mtg_p280_Ta | 0.567 / 0.843 | +0.022 / +0.023 [+0.006, +0.041] | 46 / 36% | 55 / 46% | no (a only) |
    | mtg_p280_Tb | 0.576 / 0.858 | +0.016 / +0.025 [+0.007, +0.045] | 51 / 40% | 63 / 49% | yes (fails the re-weighted check) |
    | mtg_p560_Ta | 0.603 / 0.876 | +0.031 [+0.013, +0.051] / +0.017 [+0.007, +0.028] | 62 / 50% | 73 / 59% | yes |
    | mtg_p560_Tb | 0.627 / 0.886 | +0.051 [+0.028, +0.074] / +0.024 [+0.009, +0.040] | 66 / 55% | 78 / 68% | yes |

  - Reference rows (skip path): Stock-280 0.474 / 0.802, Stock-560 0.557 / 0.859, Stock-1120 0.613 / 0.880. DocVQA time, ms, device a / b: Stock-280 64 / 222, Stock-560 101 / 331, Stock-1120 212 / 593, `mt_p560` 167 / 566, `mtg_p560_Ta` 105 / 352.
  - Strongest points: `mtg_p560_Ta` and `mtg_p560_Tb`. Both are above the stock line with the CI excluding 0 on both datasets on device a, and they survive the check that re-weights time to the 500-question zoom rate, on both devices. `mtg_p560_Tb` reaches 0.627 / 0.886 (Stock-1120: 0.613 / 0.880) at 66% / 55% of Stock-1120 time on device a.
  - `mt_p560` − Stock-1120 = +0.026 [−0.004, +0.055] / +0.004; `mt_p560` − Stock-560 = +0.082 / +0.026, both CIs excluding 0.
  - Every gated point beats a random gate at the same zoom rate (+0.014 to +0.031 ANLS, 15 of 16 CIs exclude 0).
  - Against the two-pass zoom and against F26's `ap_skip`, accuracy is equal within the CIs. The gain of F27 over F26 is the gate at no extra cost, and the exact band.
  - Stock skip path against `generate`: differences within ±0.006 ANLS; first token identical on 491–500 of 500.
  - Limits. (1) Gains over the stock line are +0.003 to +0.054 ANLS and most passes rest on one dataset's CI. (2) On device b `mt_p560` is at 93–96% of Stock-1120 time, so the always-zoom point is close to worthless there; device b's new host has 5 vCPUs and its LLM stage is launch-bound (122 / 131 / 199 ms), so it is not comparable with F26's device b. (3) Thresholds are F25's and were set on the two-pass method. (4) Time comes from 60 + 60 pages whose zoom rates differ from the 500-question rates. (5) Two datasets, both document-style; one model. (6) Nothing is trained, so the course's "trained component" and CNN-vs-Transformer requirement still rest on the refiner (F19) and on the encoder-exit adapters (running).
  - Cost ≈ $0.74. Project ≈ $44.4 of $50 before the encoder-exit run.

- **F28. Vision-encoder early exit with trained adapters (CNN vs Transformer): KILL. 2026-11-17,
  workstation RTX PRO 4500, 500 + 500 test questions. Rule in `notes/decisions.md` (commit
  7486150) before results; results in `outputs/results/encoder_exit/`.**
  - Method: stop the ViT after layer k ∈ {8, 10, 12, 14} of 16 and feed the features to the stock pooler and projector. `exit_k` = no adapter; `skip_k` = k layers including the last two; `cnn_k` / `tr_k` = residual adapter (zero-init, 1,414,528 / 1,424,064 parameters) trained by feature regression (MSE + 1 − cosine) to the layer-16 features on 2,000 train-split pages (6,000 steps, 677 s), de-duplicated against the eval sets. Gemma has 0 trainable parameters. The encoder has no final norm (`modeling_gemma4.py` L1053–1062), so the target is the raw layer-16 output.
  - Untrained exit and skip collapse at every k: 0.07–0.11 ANLS on InfoVQA and 0.02–0.04 on DocVQA at both budgets (Stock-1120 0.616 / 0.878, Stock-560 0.557 / 0.859).
  - Trained adapters, budget 1120 (InfoVQA / DocVQA): k = 8 and 10 no better than untrained (0.04 / 0.02); k = 12 CNN 0.075 / 0.117, Transformer 0.094 / 0.138; k = 14 CNN 0.437 / 0.724, Transformer 0.465 / 0.767. At budget 560, k = 14: CNN 0.331 / 0.515, Transformer 0.391 / 0.641.
  - Best arm, `tr14@1120`: −0.151 [−0.188, −0.114] / −0.112 [−0.140, −0.086] against Stock-1120 at about 95% of its time. It is also below Stock-560 (−0.092 / −0.092), which costs 54%. No arm passes.
  - Time (60 + 60 pages): exit at 8 / 14 costs 79–80% / 95–96% of Stock-1120 (k = 10 and 12 in between; full table in `summary.md`). The adapter itself costs 0.9 ms (CNN) and 2.1 ms (Transformer). The possible saving was real; the accuracy is not there.
  - CNN − Transformer (paired): equal at k = 8; the Transformer is better from k = 12 on, e.g. k = 14 at 1120: −0.029 [−0.059, +0.003] / −0.043 [−0.066, −0.020]; k = 14 at 560: −0.060 [−0.091, −0.026] / −0.127 [−0.156, −0.099]. This is the opposite order to the refiner (F19, CNN better).
  - Feature similarity does not predict readability. Held-out pooled cosine to layer 16 at 1120: untrained exit 0.82–0.86, adapters 0.89 (k = 8) to 0.94 (k = 14). A cosine of 0.89–0.91 gives near-zero ANLS; 0.94 gives 0.44–0.47 / 0.72–0.77. This is the third result (after F20, F21) that the frozen LLM reads only the token distribution it was trained on.
  - Not tested: an adapter trained through the frozen LLM with the answer loss (the KL arm was dropped by the pre-written drop order for time), more than 2,000 pages, larger adapters. With the last two layers alone worth 0.4 ANLS and a 5% time saving at k = 14, there is little room.
  - LLM stage on this card: 64 / 67 / 88 ms at budgets 280 / 560 / 1120, close to flat, as in F18/F25.
  - Cost ≈ $2.5 (estimate from uptime).

- **F29. Paper run P1 + P2, single-prefill gated zoom at full scale: CONFIRMED on both devices
  by the rule written before the run. Nothing trained. 2026-11-17, full validation sets
  (InfographicVQA 2,801 questions / 500 images, DocVQA 5,349 / 1,286), timing on 300 + 300 random
  test questions, device a = RTX PRO 4500 Server Edition, device b = RTX A4000 (14 vCPU). Rule
  in `notes/decisions.md` (13:30 UTC entry, amended 16:35 UTC before any summary); results in
  `outputs/results/paper_p1/` (commit 325dbf9).**
  - Method unchanged from F27. Thresholds are entropy quantiles of the first look on 1,000 + 1,000 train-split questions (zoom rates 25 / 50 / 75%, no accuracy used), committed before any test row. Gated points are computed offline from the stored per-question rows; the real gated execution of g50 agrees with the composed time within 1.6%.
  - Rule: a point passes if ANLS minus the stock line (mixture of the neighbouring stock budgets at the same measured time) has a CI excluding 0 on both datasets; binding CI = paired cluster bootstrap over images. 7 of 8 points pass on both devices (g25_p280 passes on b only). Question-level CIs give the same verdict.
  - Stock (skip path), InfoVQA / DocVQA: 280 0.470 / 0.784; 560 0.559 / 0.851; 1120 0.620 / 0.873. Time on a: 64 / 101 / 209 ms (InfoVQA), 63 / 98 / 211 ms (DocVQA).
  - Points, ANLS InfoVQA / DocVQA; minus stock line on device a; time as % of Stock-1120 on a (b in `summary.md`):

    | Point | ANLS | − stock line, InfoVQA | − stock line, DocVQA | Time a |
    |---|---|---|---|---|
    | g25_p280 | 0.554 / 0.823 | +0.014 [−0.003, +0.030] | +0.021 [+0.013, +0.029] | 45 / 35% |
    | g50_p280 | 0.586 / 0.848 | +0.023 [+0.009, +0.038] | +0.017 [+0.007, +0.027] | 51 / 42% |
    | g75_p280 | 0.603 / 0.860 | +0.032 [+0.019, +0.046] | +0.008 [+0.000, +0.015] | 58 / 51% |
    | g100_p280 | 0.604 / 0.865 | +0.030 [+0.017, +0.043] | +0.008 [+0.001, +0.016] | 61 / 60% |
    | g25_p560 | 0.615 / 0.871 | +0.041 [+0.031, +0.051] | +0.018 [+0.013, +0.023] | 61 / 52% |
    | g50_p560 | 0.630 / 0.880 | +0.049 [+0.037, +0.061] | +0.024 [+0.019, +0.031] | 68 / 58% |
    | g75_p560 | 0.637 / 0.884 | +0.046 [+0.034, +0.057] | +0.024 [+0.018, +0.030] | 76 / 67% |
    | g100_p560 | 0.637 / 0.885 | +0.042 [+0.030, +0.053] | +0.022 [+0.015, +0.028] | 79 / 77% |

  - Headline: g50_p560 beats Stock-1120 accuracy (0.630 / 0.880 against 0.620 / 0.873) at 68% / 58% of its time on device a and 68% / 60% on device b. g100_p560 − Stock-1120 = +0.017 [+0.004, +0.029] / +0.012 [+0.005, +0.019]. g100_p280 − Stock-1120 = −0.016 [−0.031, −0.002] / −0.008 [−0.016, −0.001].
  - Against the stock cascade (same gate; rerun the page at Stock-1120 when it fires): at B = 560 the zoom is more accurate at g50 / g75 / g100 (+0.014 to +0.017 InfoVQA, +0.009 to +0.012 DocVQA, CIs exclude 0) and cheaper. At B = 280 the cascade is more accurate by 0.007–0.017 but costs far more time (g50: 99% / 70% of Stock-1120 against 51% / 42%).
  - Against a random gate at the same zoom rate: +0.008 to +0.029, every CI excludes 0.
  - Sub-set U (questions not used in any F25–F28 choice or test; 1,680 / 4,279 questions): CONFIRMED; all four B = 560 points pass on both devices.
  - The old 500 + 500 subset reproduces F27 exactly (500 / 500 identical predictions per row).
  - LLM stage against prompt tokens (295 / 565 / 1,118): device a 33 / 48 / 80 ms, device b 73 / 124 / 208 ms. Stage times in `summary.md`.
  - Limits. (1) The DocVQA gains are small in absolute terms (+0.008 to +0.024 over the line). (2) The test sets zoom more often than the train-split calibration set at the same threshold (e.g. g50_p560: 0.67 / 0.43 on test against 0.62 / 0.38), so a threshold does not give a fixed zoom rate on new data. (3) U is untouched only by the F25–F28 choices; the band layer (29) was chosen in F15 / F17 on the full validation sets. A test-server submission would remove this. (4) Two document-style datasets and one model so far (P3, P4 open). (5) Device a is the Server Edition card; the workstation card, where the LLM stage is nearly flat, was not available.
  - Cost ≈ $2.53.

- **F30. Thinking-mode reference check (P0), 2026-11-17: stage 2 (full InfographicVQA validation, 2,801 questions) = REPRODUCED, at the edge of the rule; stage 1 (500 subset) = PARTLY.** Rule in `notes/decisions.md` (16:00 and 16:15 UTC). Files: `outputs/results/paper_p0_thinking/` (summary.md / .json, eval/preds.jsonl 7,602 rows). Stock E4B, greedy, batch 64, ANLS × 100.

    | Set | Budget | Google report (thinking) | Ours, thinking off | Ours, thinking on | On − off [95% CI] |
    |---|---|---|---|---|---|
    | InfoVQA val, full 2,801 | 280 | 54.8 | 47.0 | 58.3 | +11.3 [+9.6, +13.0] |
    | InfoVQA val, full 2,801 | 1120 | 70.0 | 62.0 | 71.3 | +9.3 [+7.9, +10.8] |
    | InfoVQA val, 500 subset | 280 | 54.8 | 47.3 | 58.5 | +11.2 [+7.3, +15.0] |
    | InfoVQA val, 500 subset | 1120 | 70.0 | 61.5 | 69.4 | +8.0 [+3.9, +11.7] |

  - What it settles: our stock numbers sit 8–9 points under Google's because we run with thinking off. With thinking on, our harness gives 71.3 against 70.0 at 1120 and 58.3 against 54.8 at 280. The harness, prompt and scoring are therefore not the cause of the gap.
  - Critical points. (1) The 280 deviation is 3.49 against a 3.5 limit, and ours is ABOVE the report; the pass is by 0.01 and is not a clean reproduction at 280. (2) The report names neither split nor metric nor prompt, so agreement on the validation set may be partly coincidence. (3) Thinking costs about 290–360 generated tokens per question (2.0–2.6 s per question amortised over batch 64, against 0.08–0.4 s without); every time result of this project is for thinking off and says nothing about thinking on. (4) Thinking on at 280 (58.3) is still below thinking off at 1120 (62.0) and below our zoom points (0.630–0.637), at far more time.
  - Observed in the raw outputs: the model skips the thought channel on 223 (280) / 381 (1120) of 2,801 rows; 44 / 30 thinking answers are longer than 8 words (refusals or added explanations, scored 0); one row per budget hit the 2,048-token cap (counted wrong).
  - Not done: DocVQA thinking rows were dropped for cost before any result (decisions.md 16:58 UTC). Zoom with thinking on is untested.
  - How thinking is switched on (template lines, parser): `notes/gemma4_internals.md`.
  - Incident: the pod's container restarted at about 20:35 UTC after 2,548 of 2,801 stage-2 questions (cause unknown, no audit-log entry); the last 253 were resumed with the same code (`scripts/resume_p0_thinking_stage2.sh`), no row recomputed.
  - Cost ≈ $3.35 (4.654 h at $0.72/hr, from uptime; cap $4). Pod `f328rige9jpauz` EXITED, not terminated.

- **F31. Ablation table (P5), 2026-11-17: no verdict by design (rule in `notes/decisions.md`, 17:50 and 19:40 UTC). Read-out: the band must come from attention and must be at 1120 density; the layer, the gate signal and the single-prefill mechanism do not matter on this card; and on this card (workstation RTX PRO 4500) the method is NOT faster than Stock-1120.** Files: `outputs/results/paper_p5/` (summary.md / .json, eval/preds.jsonl, timing_a/raw.jsonl). S subset 500 + 500; Δ = row − method row of the same run, image-cluster bootstrap CI; time on the first 100 + 100 timing questions. Method rows equal P1's predictions on 500 / 500 per set and row. ANLS as InfoVQA / DocVQA.

    | Row | B = 280 | B = 560 | Reading |
    |---|---|---|---|
    | method (layer 29, 25% band, 1120 density) | 0.598 / 0.868 | 0.639 / 0.885 | |
    | (A) layer 23 / 35 / 41 | within −0.012…+0.003 / −0.010…−0.006 | −0.004…+0.012 on both | every CI includes 0: the layer is not a tuned choice |
    | (A) random band | −0.094 / −0.074 | −0.063 / −0.034 | CIs exclude 0 |
    | (A) centre band | −0.100 / −0.061 | −0.092 / −0.037 | CIs exclude 0 |
    | (A) band from a Stock-1120 pass | +0.019 / +0.006 | +0.015 / −0.001 | CIs include 0: the cheap first look loses nothing measurable |
    | (B) band 12.5% | −0.047 / −0.033 | −0.011 / −0.009 | hurts at 280 (CIs exclude 0); saves about 3 ms |
    | (B) band 50% | +0.007 / +0.008 | −0.026 / +0.005 | no gain; InfoVQA at 560 worse [−0.054, −0.000]; costs +13 to +15 ms |
    | (C) band at Stock-280 density | −0.107 / −0.044 | −0.084 / −0.028 | CIs exclude 0 |
    | (C) band at Stock-560 density | −0.049 / −0.026 | −0.047 / −0.015 | CIs exclude 0 |
    | (E) two-pass zoom `ts` | +0.006 / +0.005 | −0.019 / +0.005 | CIs include 0; 4.5–6.1 ms FASTER than the method |
    | (E) single prefill without the layer skip | time only: +0.0 / +0.6 ms | +1.0 / +0.2 ms | the skip saves nothing on zoom rows |

  - **Critical 1: no time win on this card.** Method time is 99.5% / 104.1% of Stock-1120 at B = 280 and 110.6% / 112.3% at B = 560 (207 / 200 ms and 230 / 216 ms against 208 / 192 ms). On P1's device a the same rows were 61 / 60% and 79 / 77%. Cause, as far as measured: this card has a high fixed cost per call (Stock-280 105 / 99 ms against 64 / 63 ms on device a, while Stock-1120 is about equal), and the method pays it twice. The paper's time claim therefore holds on the Server Edition card and the A4000 only, and fails on the workstation card. This must be stated in the paper as a device limit, not hidden; the P5 times stay a self-contained table.
  - **Critical 2: the single-prefill mechanism is not shown to be the source of the gain.** On this card the two-pass version is as accurate and about 5 ms faster, and removing the layer skip changes zoom time by ≤ 1 ms. The skip matters for stock rows only: Stock-1120 plain HF 324 / 307 ms → trimmed 242 / 226 → trimmed + skip 208 / 192; at 280 and 560 the skip saves < 1 ms. Whether cache reuse saves time on device a was not isolated in P5 (F25 two-pass against F27 single-prefill differ in more than that). Until it is, the paper should claim "gated attention zoom at Stock-1120 density", with single-prefill as an implementation detail, not as the contribution.
  - (F) Gate signal: AUROC for "first look wrong" 0.800 / 0.822 (280) and 0.820 / 0.842 (560) with entropy; max probability −0.002 to −0.012, margin −0.008 to −0.020, random 0.48–0.56. Gated ANLS with max probability or margin differs from entropy by ≤ 0.007. Any confidence signal works; entropy is not special.
  - (D) c2 / c3 not rerun (F27 calibration: c1 0.7557, c2 0.7451, c3 0.7368).
  - Checks: read-out rebuild cosine ≥ 0.99985 at the four layers; two-pass rows equal the stored F25 rows on 495–500 of 500; the stored summary header says "150 + 150" timed questions, a stale string (100 + 100 is right; fixed in script 75).
  - First run aborted (answer cache not keyed by budget; fixed in `51eccb6`; rows in `outputs/results/paper_p5_aborted_7b19240/` are invalid).
  - Cost ≈ $2.43 (re-run $2.15 + aborted run $0.28, from uptime). Pods `e5225njs6r563u` and `1hkqgisqoocc65` EXITED, not terminated.

- **F32. More datasets (P3), 2026-11-17: ChartQA test = HELPS, TextVQA val = HELPS, POPE (3 splits pooled) = HURTS, each on both devices under the image-cluster CI.** Rule in `notes/decisions.md` (17:50 UTC, POPE amended 19:20 UTC); thresholds are P1's, unchanged. Files: `outputs/results/paper_p3/` (summary.md / .json, sweep.csv, eval/preds.jsonl, timing_a/, timing_b/). Devices a = RTX PRO 4500 Server Edition, b = RTX A4000. Metrics and prompts are lmms-eval's (commit c26b6b27).

    | Dataset (metric, n) | Stock 280 / 560 / 1120 | Always zoom, B = 280 / 560 | g50_p560: score; − stock line (a) [CI]; time a / b; − Stock-1120 |
    |---|---|---|---|
    | ChartQA test (relaxed acc., 2,500) | 0.522 / 0.536 / 0.537 | 0.550 / 0.552 | 0.553; +0.017 [+0.008, +0.026]; 65 / 63%; +0.016 |
    | TextVQA val (VQA acc., 5,000) | 0.680 / 0.714 / 0.720 | 0.710 / 0.727 | 0.727; +0.011 [+0.005, +0.018]; 71 / 66%; +0.008 |
    | POPE, 3 splits (acc., 9,000) | 0.868 / 0.877 / 0.883 | 0.851 / 0.867 | 0.876; −0.003 [−0.009, +0.003]; 65 / 61%; −0.007 |

  - **Critical 1: POPE HURTS.** Zooming lowers accuracy on object-presence questions over photos: always-zoom is 0.017 (B = 280) and 0.010 (B = 560) below its own first look, and 0.032 / 0.015 below Stock-1120 (CIs exclude 0). g75_p280 −0.026 [−0.034, −0.018] and g75_p560 −0.014 [−0.021, −0.008] against the line, both devices. We had expected NEUTRAL.
  - **Critical 2: the thresholds do not transfer across domains.** With P1's document-calibrated thresholds the g75 gate fires on 93% (B = 280) and 99.6% (B = 560) of POPE questions, and on POPE the gate is no better than a random gate (within ±0.002). g25 fires on 0.6% / 3%. The entropy gate selects nothing useful on yes/no questions. The paper must scope the method to text-dense images (documents, infographics, charts, scene text) or calibrate per domain; it is not a general-purpose VQA speed-up.
  - **Critical 3: the HELPS margins are 1–2 points.** ChartQA +0.014 to +0.018 over the line; TextVQA +0.008 to +0.013 at B = 560 only. On TextVQA the B = 280 points do not help: g50_p280 −0.003 on a (n.s.), g75 / g100 n.s. below, and all four are 0.009–0.014 under Stock-1120.
  - **Critical 4: ChartQA stock level is low (0.537) and flat from 560 to 1120** (+0.001 [−0.008, +0.010]). Checked: metric and prompt are lmms-eval's own (0 mismatches on re-scoring). About 13 points are lost to answer format under the single-word prompt ("%" suffix on 342 of 2,500 answers, spelled-out numbers, "k" suffix, truncated multi-word answers); a format-lenient re-reading gives 0.650 / 0.672 / 0.674 and 0.684 for always-zoom at 560 (reported only; the official score binds). No published Gemma 4 E4B number exists for ChartQA, TextVQA or POPE, so these stock rows cannot be checked against a reference.
  - Wins. ChartQA: all eight points above the line on both devices; zoom beats every stock budget (g100_p560 − Stock-1120 +0.015 [+0.004, +0.026]), i.e. the gain is not only resolution; mostly on the human part (g50_p560 − Stock-1120: human +0.026 [+0.009, +0.042], augmented +0.007 [−0.006, +0.020]). TextVQA B = 560: all four points above the line on both devices; g25_p560 0.728 at 62 / 59% of Stock-1120 time against Stock-1120 0.720.
  - Times (device a / b, ms, ChartQA): Stock-280 65 / 144, Stock-560 102 / 274, Stock-1120 209 / 550, always zoom B = 280 138 / 297, B = 560 174 / 424. Real g50 execution within 3% of the composed time in 11 of 12 cells.
  - Deviations from lmms-eval: `max_new_tokens` 32 everywhere (lmms-eval: 16 ChartQA, 128 POPE). POPE timing sample is 300 adversarial questions (same 500 images serve all splits).
  - POPE per split (acc.): Stock-1120 0.863 / 0.878 / 0.908; always zoom B = 560 0.837 / 0.865 / 0.900; g50_p560 0.845 / 0.873 / 0.909 (adversarial / popular / random).
  - Inferred, not tested: why zoom hurts on POPE (a crop without the object may push towards "no", or the reverse).
  - Cost ≈ $3.74 (a $3.41, b $0.33, from uptime; cap $5.5). Pods `fz6l9uookcd760`, `wqksifxy5v022s` EXITED, not terminated.

- **F33. Gemma 4 E2B (P4), 2026-11-17: PARTIAL on one device (workstation RTX PRO 4500); no second device, so the rule's "both devices" condition was not tested.** Rule = P1's; thresholds from E2B's own first look on P1's calibration questions, committed before any test row. Files: `outputs/results/paper_p4/` (summary.md / .json, sweep.csv, thresholds.json; pre-fix outputs in `pre_sdpa_fix/`). ANLS as InfoVQA / DocVQA, full validation sets, image-cluster CI.

    | Row | ANLS | − stock line [CI] | Time, % of Stock-1120 |
    |---|---|---|---|
    | Stock 280 / 560 / 1120 | 0.371 / 0.733, 0.474 / 0.815, 0.542 / 0.856 | | 67 / 64 ms, 90 / 85 ms, 166 / 172 ms |
    | g25_p280 | 0.443 / 0.768 | −0.036 [−0.051, −0.020] / −0.009 [−0.022, +0.004] | 58 / 44 |
    | g50_p280 | 0.480 / 0.795 | −0.013 [−0.028, +0.002] / −0.022 [−0.031, −0.012] | 67 / 51 |
    | g75_p280 | 0.493 / 0.813 | −0.010 [−0.025, +0.005] / −0.012 [−0.020, −0.004] | 74 / 62 |
    | g100_p280 | 0.495 / 0.818 | −0.013 [−0.028, +0.001] / −0.016 [−0.024, −0.008] | 77 / 73 |
    | g25_p560 | 0.523 / 0.832 | +0.025 [+0.014, +0.036] / +0.012 [+0.007, +0.017] PASS | 70 / 55 |
    | g50_p560 | 0.539 / 0.838 | +0.025 [+0.012, +0.038] / +0.012 [+0.005, +0.018] PASS | 81 / 63 |
    | g75_p560 | 0.549 / 0.841 | +0.024 [+0.010, +0.037] / +0.006 [−0.000, +0.014] | 89 / 73 |
    | g100_p560 | 0.547 / 0.843 | +0.018 [+0.004, +0.032] / −0.001 [−0.009, +0.006] | 91 / 86 |

  - **Critical 1: the E4B result does not carry over in full.** Two points pass (E4B: 7 of 8), 9.0 points of time apart where the rule asks for 10. At B = 280 the zoom is BELOW the stock line at every point (CIs exclude 0 on DocVQA for three of four, on InfoVQA for g25). Always-zoom at 560 does not beat Stock-1120 (+0.005 [−0.010, +0.020] / −0.013 [−0.021, −0.004]); on E4B it did. Against the stock cascade at B = 560: InfoVQA n.s., DocVQA worse by 0.006–0.014.
  - **Critical 2: one device only, and not the paper's device.** The A4000 had no stock 18:05–21:20 UTC; the Server Edition card was not used. E2B's LLM stage is flat here (32 / 35 / 35 ms at 295 / 565 / 1,118 tokens); time is vision-dominated (19 / 35 / 90 ms), so the second LLM pass (about 35 ms) is costly relative to what the smaller page saves. Model size and card variant are not separated by this run. Device b timing with the committed thresholds would cost about $0.3; a Server Edition timing about $0.5 (not approved).
  - **Critical 3: stock transformers has an attention defect on E2B on this card.** With one KV head, an explicit mask and query length ≡ 1 (mod 32), SDPA returns a wrong last query row (torch 2.8, RTX PRO 4500; `repeat_kv` gives a stride-0 head dimension). It affects about 1 in 32 E2B prefills over 512 tokens. Fixed in script 72 by making `repeat_kv`'s output contiguous (no-op on E4B). E4B (2 KV heads) is not affected: synthetic test and control clean, so P1, P3 and P5 stand. E2B stock rows here are those of the corrected attention, not of the default path.
  - Wins: g25_p560 and g50_p560 beat the line on both datasets; every gated point beats a random gate (+0.007 to +0.028, CIs exclude 0); the question-level CI gives CONFIRMED (not binding). The mechanical band-layer rule (first full-attention layer inside the KV-sharing region) gives 19 on E2B and 29 on E4B, with no tuning on E2B.
  - E2B internals (35 layers, sharing region 15–34, full-attention layers 4, 9, …, 34): `notes/gemma4_internals.md`.
  - Test zoom rates exceed calibration again (e.g. g50_p560 0.715 / 0.386 against 0.650 / 0.350).
  - Dropped by the drop order, recorded before any timing row: the g50 real-execution check, device b timing.
  - Cost ≈ $2.95 (from uptime; cap $3). Pod `z60a6ye7gz2n9v` EXITED, not terminated.
  - Note for F31: P5's pod (same card type, another host) showed Stock-280 E4B at 105 ms; whether that fixed cost belongs to the card type or to that host is not established. Treat F31's time result as "that pod", not "that card".

- **F34. Exploratory, no new run (2026-11-18): do zoom and thinking mode fix the same questions? Computed from stored rows only (P1 `paper_p1/eval/preds.jsonl` and P0 `paper_p0_thinking/eval/preds.jsonl`), InfographicVQA validation, 2,801 questions. No rule was written beforehand; thresholds are in-sample quantiles; treat as hypothesis-forming only.**
  - ANLS: stock 280 / 560 / 1120 = 0.470 / 0.559 / 0.620; always zoom page 280 / 560 = 0.604 / 0.637; thinking at 280 / 1120 = 0.583 / 0.713.
  - At page 280, zoom without thinking (0.604) is above thinking without zoom (0.583), at a small fraction of the generated tokens (thinking: 361 tokens per question).
  - Complementarity (right = ANLS ≥ 0.5). Page 280: only zoom right 12.3%, only thinking right 11.0%, neither 26.4%; best-of-two oracle 0.711. Zoom-560 against thinking-1120: only zoom 5.5%, only thinking 13.0%, neither 21.1%; oracle 0.770. But stock-1120 against thinking-1120 already gives oracle 0.763 (thinking turns 4.9% of right answers wrong), so most of that headroom is "do not think when it hurts", not zoom. Oracles of two noisy answers overstate what a gate can reach.
  - Entropy-gated thinking at 1120 (think iff first-answer-token entropy is high): think on 25 / 50 / 75% of questions → 0.672 / 0.701 / 0.710 against 0.713 for always (random gate 0.645 / 0.669 / 0.692), with 108 / 185 / 248 thinking tokens per question against 289. Zoom-560 answer, thinking-1120 only when the 560 first look is unsure: 0.674 / 0.703 / 0.714.
  - Not measured: zoom and thinking together on the same question; batch-1 time of thinking; DocVQA (no thinking rows); any of this on held-out thresholds.

- **F35. Hidden-test submission (P6), 2026-11-18: by the pre-written rule PARTLY (final since 2026-12-01: all fourteen files scored, see the two updates below; the text of this entry from 2026-11-18, including "six of fourteen" and "the verdict waits" in the critical points, describes the state before those uploads). The equal-time claim holds on both hidden test sets; "matches Stock-1120" holds on InfographicVQA only.** Rule and upload procedure in `notes/decisions.md` (2026-11-18). Files: `outputs/results/paper_p6_test/` (`submit/` 14 files, `summary.md` with measured test timing, `server_scores.md`, `server_stats.md`, `server_per_sample/`). RRC challenge ch=17, Task 1 (DocVQA test, 5,188 questions, 1,287 images) and Task 3 (InfographicVQA test, 3,288 questions, 579 images); one upload per file, thresholds from the train split (P1), non-thinking.
  - *Update 2026-12-01 (four more InfographicVQA uploads by the user; `server_scores.md`, Task 3 update):* g100_p560 0.6629, g25_p560 0.6376, g75_p560 0.6628, stock280 0.4939. All four gated points are above the stock line (+0.040 / +0.050 / +0.049 / +0.045 for g25 / g50 / g75 / g100) and all four score at least Stock-1120 (0.6365; g25 by +0.001). InfographicVQA therefore meets both conditions of the P6 rule; DocVQA fails the first whatever its open rows score, so the rule's verdict is **PARTLY, no longer provisional**. No intervals for the new rows (scores only, as the rule specifies). Open: the four DocVQA rows g100 / g25 / g75 / stock280 (10 of 14 files scored). Also on this date: the final report text exists uncommitted in `report/` (abstract to discussion written and fact-checked; conclusion, code link and packaging open).
  - *Update 2026-12-01, later (four DocVQA uploads; all fourteen files scored; `server_scores.md` Task 1 update, `server_stats.md`):* g100_p560 0.8914, g25_p560 0.8801, g75_p560 0.8905, stock280 0.8059. **All eight gated test points are above the stock line with image-cluster CIs excluding 0:** DocVQA +0.8 [0.4, 1.3] / +1.2 [0.6, 1.7] / +1.2 [0.6, 1.7] / +0.9 [0.3, 1.4] points for g25 / g50 / g75 / g100; InfographicVQA +4.0 [3.1, 4.9] / +5.0 [4.0, 6.1] / +4.9 [3.8, 5.9] / +4.5 [3.5, 5.5]. Against Stock-1120: InfographicVQA g25 level (+0.1 [−1.0, 1.3]), g50 / g75 / g100 +2.1 / +2.6 / +2.6 (CIs exclude 0); DocVQA g25 below (−1.1 [−1.7, −0.5]), g50 / g75 / g100 level (−0.5 [−1.1, 0.1], −0.1 [−0.8, 0.5], −0.0 [−0.7, 0.6]). Always-zoom on DocVQA equals Stock-1120 at 79.1% of its time. **Final verdict of the P6 rule: PARTLY** (InfographicVQA meets both conditions; DocVQA meets the second, fails the first: g50 0.8867 < 0.8915). Every planned row is uploaded and reported.

    | | Stock-560 | g50_p560 | Stock-1120 | g50 − stock line [CI] | g50 − Stock-1120 [CI] | g50 time, % of Stock-1120 |
    |---|---|---|---|---|---|---|
    | DocVQA test | 0.8694 | 0.8867 | 0.8915 | +0.012 [+0.006, +0.017] | −0.005 [−0.011, +0.002] | 61% (135 / 221 ms) |
    | InfographicVQA test | 0.5847 | 0.6574 | 0.6365 | +0.050 [+0.040, +0.061] | +0.021 [+0.010, +0.032] | 71% (154 / 217 ms) |

  - CIs: paired bootstrap over images, 2,000 resamples, from the server's per-sample score files (`scripts/78_paper_p6_server_stats.py`). They were added after the point estimates were seen; the comparisons (rows, stock-line weights 0.255 / 0.430 from the measured test timing) were fixed before any score.
  - **Critical points.** (1) On DocVQA test the gate is not above Stock-1120 (validation had +0.007); the equal-time gain halved from validation (+0.024 → +0.012). (2) Only one zoom point per set is scored; the rule asks for two above the line, so the formal verdict waits for `g25` / `g75` / `g100` (and `stock280`). (3) On Task 1 the mean of the per-sample scores is 0.0041 below the server's overall score for all three files (cause unknown); differences are unaffected. (4) The server allows one private submission per task, deleted after a month; every score must be recorded at upload time.
  - Category scores (server): on DocVQA the gate is above Stock-1120 on table / list (+0.009) and free text (+0.010), below on figure (−0.020), form (−0.016), layout (−0.015). On InfographicVQA it is above in 11 of 12 categories (largest: map +0.059, arithmetic +0.058, question span +0.054), below on counting (0.076 against 0.083).
  - Test timing (300 + 300 test questions, device a): stock 280 / 560 / 1120 = 66 / 107 / 217 ms (InfographicVQA) and 66 / 105 / 221 ms (DocVQA); always zoom 177 / 175 ms; real execution of g50 within 1% of the composed time; gate decisions equal to the accuracy run on 300 / 300.
  - Checks before any test row: DocVQA test ids equal the server's example file exactly; the pod reproduced P1's validation answers, entropies, bands and gate decisions on 50 / 50 per set.
  - **Test ground truth:** the Task 1 per-sample downloads contain the hidden answers. They stay in the git-ignored `paper_p6_test/results/`; only `questionId, server_anls` is in git. No method choice may be made from test scores or answers.
  - Cost ≈ $2.16. Pod `8lzprww4d7kdwg` EXITED, not terminated.

- **F36. "Look and think" (P7), 2026-11-18: NO. Zoom adds nothing measurable on top of thinking mode.** Rule in `notes/decisions.md` (2026-11-18, before any row). Files: `outputs/results/paper_p7_lookthink/`. InfographicVQA validation, 2,801 questions, thinking on.

    | Row | ANLS | Thinking tokens per question | Rows with no thought channel |
    |---|---|---|---|
    | Stock 1120 + thinking (`t1120`, P0) | 0.713 | 285 | 381 |
    | Page 1120 + zoom + thinking (`zt_p1120`) | 0.715 | 189 | 1,483 |
    | Page 560 + zoom + thinking (`zt_p560`) | 0.704 | 195 | 1,470 |
    | Zoom at page 560, no thinking (`mt_p560`, P1) | 0.637 | 0 | – |

  - `zt_p1120 − t1120` = +0.002 [−0.013, +0.015] (not a WIN); `zt_p560 − t1120` = −0.009 [−0.024, +0.005] (lower bound under −0.010, not a MATCH). Flips against `t1120`: 173 right→wrong, 176 wrong→right (`zt_p1120`).
  - **Critical points.** (1) The rows did not test "zoom plus full thinking": after the empty model turn and the band turn the model skips its thought channel on 53% of questions (14% in the stock thinking run). Checked not to be a code fault (token sequence equal to P1's c1 plus the thinking system turn on 50 / 50; same injection path reproduces P0's thinking answers 20 / 20). (2) Where the zoom rows did think, 0.580 against `t1120` 0.55 on the same questions; where they did not, 0.834 against 0.857. (3) The best-of-two oracle (0.770) is far above what was achieved (0.715), so F34's "complementary" reading does not turn into a gain with this prompt form. (4) Gated ladders (non-thinking zoom when the first look is confident, else zoom + thinking): g50 0.702–0.710, g75 0.704–0.715, none above `t1120`.
  - Observation, not a pre-written claim: `zt_p1120` reaches `t1120`'s accuracy with one third fewer thinking tokens (189 against 285) because the model thinks less often. Whether that is a time saving is not measured (batch orders differ; no batch-1 latency), and why the model skips thinking is not known.
  - `t560` is incomplete (384 of 2,801): RunPod stopped the pod at 11:40:48 UTC and a restart was refused with HTTP 402 "Your account balance is too low to rent a pod". The verdict does not depend on `t560`. Finishing it: about 1.3 h ≈ $1 after funds are added (`scripts/run_paper_p7.sh` resumes).
  - Consequence: the "think longer or look closer" idea has no accuracy win over the model's best stock setting in this form. Prior-art check: `notes/related_work.md` section 31.
  - Cost ≈ $2.45 (from uptime). Pod `m5v2pf5b400lz7` EXITED (stopped by RunPod), not terminated.

- **F37. Exploratory, stored rows only (2026-11-18): more visual detail goes with less thinking.** No rule beforehand; InfographicVQA validation, 2,801 questions, P0 thinking rows (same single-turn prompt at both budgets), P7 zoom rows, P1 non-thinking rows. Hypothesis-forming only.

    | Row | ANLS | Thinking tokens per question | Thought channel skipped |
    |---|---|---|---|
    | Stock 280 + thinking | 0.583 | 357 | 8.0% |
    | Stock 1120 + thinking | 0.713 | 285 | 13.6% |
    | Page 560 + band + thinking (second turn) | 0.704 | 195 | 52.5% |
    | Page 1120 + band + thinking (second turn) | 0.715 | 189 | 52.9% |

  - Unconfounded part (same prompt form): going from budget 280 to 1120 cuts thinking by 72 tokens per question [63, 80] (paired, question-level bootstrap) while accuracy rises 13 points. On the 516 questions that are wrong at 280 and right at 1120 without thinking ("perception-limited"): 404 → 276 thinking tokens; right at both (1,290): 263 → 206; wrong at both (877): 459 → 398.
  - Thinking length tracks the non-thinking confidence: by quartile of the non-thinking first-token entropy at 1120, 161 / 246 / 304 / 427 thinking tokens and skip rates 34% / 14% / 5% / 1%. The model's own thinking length predicts a wrong non-thinking answer with AUROC 0.725 (entropy: 0.822).
  - Confounded part: the zoom rows skip thinking on 53% of questions, but page 560 and page 1120 give the same thinking length there (difference 5.9 tokens [−0.9, +13.3]); so in those rows the page budget does not matter, and the second-turn prompt form or the band does. Not separated (P8's control would do it).
  - Reading to be tested, not established: under thinking mode visual tokens and thinking tokens are substitutes, and since a thinking token costs a decode step while a visual token costs a fraction of a prefill, the low visual budget may be the SLOWEST setting end to end. Decode time per token and batch-1 time to the final answer are not measured.

Verified Gemma 4 internals (with file:line references): `notes/gemma4_internals.md`.
Not verified: whether Gemma's ViT has a CLS token (matters for porting VisionZip).

- **F38. P10 phase 1 "think longer or look closer" (cascade with thinking mode), 2026-11-21: NO by the
  pre-written strict rule.** Rule: `notes/decisions.md` (2026-11-18 merged rule, amendments of 2026-11-20/21;
  learned gate discarded by the user before any gate was trained, so G-trn / TRAINED GATE HELPS = not run).
  Tables: `outputs/results/paper_p10/summary.md` (generated 14:57 UTC with every rule row; the reported-only
  rows `t1120pool6` scores and `t280inj` / `t280ref` were still running and are not used by any rule). Sets:
  InfographicVQA val 2,801, DocVQA val 1,502, ChartQA test 1,500; time = image → last answer token, batch 1,
  100 questions per set, one pod (RTX PRO 4500 Blackwell Server Edition), settings interleaved per question.
  - *Verdict lines:* MATCH (cheapest cascade point non-inferior to thinking at 1120 by the −0.010 bound, in
    less time): InfographicVQA no, DocVQA no, ChartQA yes (lbt50, 62% of the time). GATE (≥ 2 of 3 points above
    gated thinking alone = SDR-MCoT-style baseline B2): InfographicVQA yes (+0.031 / +0.021 / +0.014, CIs
    exclude 0), DocVQA no (+0.003 to +0.006), ChartQA no (+0.012 to +0.013, CIs include 0). HULL (above stock +
    thinking hull): yes on all three. MATCH and GATE on the same set: 0 of 3 → NO; MATCH on 1 set → not PARTIAL
    either, so **no phase 2 (hidden test)**.
  - *What holds descriptively:* the cascade reaches thinking-at-1120 accuracy in point estimate at a fraction
    of its time on all three sets, with time-saving CIs excluding 0: InfographicVQA lbt50 0.712 vs 0.713 at
    53% (−0.001 [−0.017, +0.012]); DocVQA lbt50 0.895 vs 0.895 at 31% (lbt25 0.892 at 19%); ChartQA lbt50
    0.631 vs 0.619 at 62%. MATCH fails on two sets on the CI's lower bound (−0.017, −0.014), not on the point
    estimate. Most of the saving comes from the confidence gate (published); the zoom step adds accuracy
    beyond the gate only on InfographicVQA.
  - *Timing inversion:* SUBSTITUTION ONLY. Thinking tokens t280 − t1120: +72 [+62, +83] InfographicVQA, +24
    [+15, +32] DocVQA, +16 [+4, +27] ChartQA (lower budget → more thinking tokens on all three). Measured time
    t280 − t1120: +1,869 ms [+531, +3,340] InfographicVQA (inversion), +319 [−576, +1,508] DocVQA, −227
    [−1,252, +816] ChartQA (no inversion).
  - *Other rows:* zoom turn then thinking from 1120 (`zt_p1120`): 0.715 / 0.901 / 0.633 at 60% / 38% / 89% of
    t1120's time; the model skips thinking on 53% / 86% / 9% of questions there (replicates F36 on three sets).
  - *Reported-only rows (final hand-back, 16:45 UTC; no rule uses them):* thinking at 1120 resolution with
    6×6 pooling (280 tokens), 700 questions per set: score 0.344 / 0.466 / 0.490 against t1120 0.714 / 0.906 /
    0.603 (−0.370 / −0.439 / −0.113, CIs exclude 0), think tokens +155 / +165 / +36 and time +4.1 s / +5.4 s /
    +1.9 s over t1120. It is far below plain thinking at 280 (0.583 / 0.841 / 0.612) at the same token count, so
    untrained 6×6 pooling is out of distribution for the model, and the longer thinking tracks degraded
    visual input, not the token count as such. Refiner under thinking at 280 (InfographicVQA, 700 questions):
    refined 0.596 vs stock tokens 0.600 (−0.004 [−0.029, +0.022]); think tokens −17.8 [−34.9, −1.9]; skip rate
    unchanged. Thinking-skip control: an empty model turn plus a repeated question (`ctl_rep`) cuts the thought
    channel to 42.7% (zoom turn 45.4%, random band 63.4%, plain t1120 85.7%) at 0.701 / 0.713 / 0.711 / 0.714:
    the skip comes from the turn structure, not from the zoomed band.
  - *Checks:* evaluation features equal the stored rows on all 2,801 / 1,502 / 1,500 questions; batch-1 timed
    thinking answers equal the batched accuracy rows on 75–97 of 100 questions (thinking-mode batch effects);
    gate cost was timed with randomly initialised gate arms and the real lbt50 execution check was not run.
  - Use: one supporting slide with the rule's NO stated; the headline stays F29 / F35 (gated zoom).
  - Cost ≈ $13.99 by uptime (pod a ≈ $6.33, pod b ≈ $7.66); both pods EXITED 2026-11-21, not terminated.

- **F39. Refiner run 3, rung 140 (28k mix, one cosine pass), 2026-11-21: DATA HELPS by the pre-written rule,
  worded as the rule requires "more data and more optimiser steps help" (about 3,400 steps vs 499); the gap
  to the next budget stays "small".** Rule and review-driven amendments: `notes/decisions.md` (2026-11-21).
  Code `cb636fa`; pod `e5fwp6up8sx9o1`; 27,272 training rows (27,256 used), 1,000 held-out rows for the
  validation loss (722 images, split by image, outside the 4k base prefix), 45 near-duplicates of evaluation
  images dropped (dHash ≤ 4 bits), mix sha `6fcbeda2…` reproduced. CNN and Transformer, 1.41M / 1.42M params,
  3 seeds; no arm diverged. Evaluation: 2,000 questions per set, 19 rows in one batch (stock, 28k best-val,
  28k final, 4k CNN finals of run 2, 4k Transformer finals of run 1). Rung 280 was still training when this
  was written; the summary here was computed locally from the copied rung-140 files with `scripts/91`.
  - *Held-out validation KL (stock 0.657):* CNN 0.510 / 0.506 / 0.505 (4k refs 0.560 / 0.552 / 0.548);
    Transformer 0.577 / 0.587 / 0.539 (4k refs 0.613 / 0.600 / 0.598). The Transformer was above stock for
    about 2,400 of 3,407 steps (lr ≥ ~6e-4) and recovered as the cosine decayed; all three Transformer seeds
    had their best point at the last step. Second-pass criterion (CNN, last two points vs the two before):
    0.97% < 1% → "not still falling"; Transformer 4.3% (information).
  - *Gain over stock at 140 (InfographicVQA 0.342 / DocVQA 0.640), seed-averaged, paired 95% CI:* CNN 28k
    +0.032 [+0.020, +0.045] / +0.054 [+0.040, +0.067]; CNN 4k in the same batch +0.015 / +0.040; 28k − 4k
    +0.017 [+0.009, +0.025] / +0.014 [+0.006, +0.020] (per seed +0.014, +0.029, +0.009 / +0.013, +0.025,
    +0.003) → rule met on both sets; same verdict without near-duplicate questions. Transformer 28k +0.006
    [−0.007, +0.018] / +0.020 [+0.007, +0.034]; 28k − 4k +0.006 [−0.003, +0.015] / +0.007 [−0.001, +0.016]
    (no verdict by rule). CNN − Transformer at 28k +0.026 [+0.016, +0.036] / +0.033 [+0.024, +0.043], above
    the seed spread → CNN > Transformer holds. Final checkpoints give the same numbers as best-val.
  - *Gap closed to stock-280 (0.457 / 0.777):* CNN 27.9% [18.0, 38.5] / 39.2% [30.0, 47.9]; Transformer 4.8%
    / 14.8%. Run 2's rule: neither STRONG nor MODERATE. The refiner still does not replace the next budget
    (+2 ms).
  - *Caveats:* "more data" and "more steps" are confounded by design of this run (the rule says so); a 4k
    equal-step control was not run. lr 1e-3 was never tuned and is too high for the Transformer at accumulation
    8. Two same-seed GPU runs are not repeatable after the first optimiser step (selftest evidence), so single
    seeds carry that noise.
  - *Follow-up approved by the user (2026-11-21):* run 4 = continuation of the six 28k arms to convergence
    (lr restart 3e-4, halving on plateau; rule in `decisions.md` 16:05 / 16:30 UTC): rung 140 with a $10 hard
    stop (launched on a fresh pod, commit `e3bb6ed`), rung 280 with a $16 hard stop and cap 3 passes after run
    3's rung-280 pass ends.


- **F39b. Refiner run 3, rung 280 (same run as F39, main evaluation complete 2026-11-21 22:29 UTC): by the
  rule "more data does not help at this rung".** One cosine pass, 3,407 steps, no arm diverged. Held-out
  validation KL (stock 0.340): CNN 0.262 / 0.255 / 0.262 (4k refs 0.281 / 0.284 / 0.281); Transformer 0.339 /
  0.329 / 0.340, the third seed never went below stock, so its best-val checkpoint is step 0 (= stock) and its
  final is 0.350 (4k refs 0.322 / 0.334 / 0.355). Second-pass criterion: CNN 0.50% (< 1%, "not still
  falling"); Transformer 5.7% (information). Gain over stock at 280 (InfographicVQA 0.458 / DocVQA 0.776), 2,000
  questions per set, 19 rows in one batch: CNN 28k +0.022 [+0.012, +0.033] / +0.027 [+0.018, +0.037]; CNN 4k
  +0.019 / +0.020; 28k − 4k +0.003 [−0.003, +0.010] / +0.008 [+0.003, +0.012] → rule not met (InfographicVQA CI
  includes 0). Transformer 28k +0.002 [−0.007, +0.011] / +0.003 [−0.006, +0.011] (4k: −0.013 / +0.003). CNN −
  Transformer +0.021 [+0.012, +0.030] / +0.025 [+0.017, +0.032], above the seed spread. Gap closed to stock-560
  (0.551 / 0.845): CNN 24.3% / 39.5%, Transformer 1.8% / 4.1%; neither STRONG nor MODERATE. Summary computed
  locally with `scripts/91` from the copied files while the transfer evaluation was still running.

- **F40. Refiner run 4, rung 140: the six 28k arms continued to convergence (2026-11-21/22, pod
  `e4ksca8vtt0z30`, code `e3bb6ed`; rule in `decisions.md` 2026-11-21 16:05 / 16:30 UTC): every arm CONVERGED by
  the plateau rule; by the pre-written rule "training to convergence does not improve accuracy over one pass"
  for the CNN; it does for the Transformer (reported without a verdict).** Continuation from run 3's end state:
  lr ramped 1e-4 → 3e-4, halved when the held-out KL failed to improve by 0.5% over four validation points, stop
  after the third halved rate (3.75e-5) stalls; cap 3 passes, not reached (training ended at step 10,407 of
  13,628, "all arms stopped").
  - *Curve:* the restart at 3e-4 made all six arms worse for 800 steps and every arm was halved at continuation
    step 800 (the restart rate was too high; the coordinator's choice). CNN: no seed improved by 0.5% at any
    of the four rates; all three stopped at step 6,607; reported checkpoints 0.508 (step 6,407) / 0.506 (step
    3,207, the run-3 file) / 0.504 (step 6,407) against 0.510 / 0.506 / 0.505 after one pass. Transformer:
    improved once the rate was ≤ 1.5e-4; stopped at steps 10,407 / 9,407 / 8,207 with 0.521 / 0.536 / 0.511
    against 0.577 / 0.587 / 0.539 after one pass. So one cosine pass was enough for the CNN and not for the
    Transformer (about 2.4–3 passes).
  - *Accuracy, 2,000 questions per set, one batch of 19 rows (stock, 28k converged, 28k one pass, 4k one pass),
    gain over stock at 140 (0.342 / 0.640), InfographicVQA / DocVQA:* CNN converged +0.035 [+0.023, +0.047] /
    +0.059 [+0.045, +0.072]; CNN one pass +0.032 / +0.054; converged − one pass +0.003 [−0.001, +0.007] /
    +0.005 [+0.002, +0.008] → CONTINUATION HELPS not met (InfographicVQA CI includes 0). Transformer converged
    +0.015 [+0.003, +0.028] / +0.039 [+0.026, +0.054]; one pass +0.006 / +0.020; converged − one pass +0.010
    [+0.002, +0.018] / +0.019 [+0.012, +0.026] (no verdict by rule; both CIs exclude 0). CNN − Transformer at
    convergence +0.020 [+0.010, +0.029] / +0.020 [+0.011, +0.029], above the seed spread (0.012 / 0.011) → CNN >
    Transformer still holds, with the gap reduced from +0.026 / +0.033 after one pass. Against the old 4k
    one-pass refiners in the same batch (no verdict): CNN +0.020 [+0.012, +0.029] / +0.019 [+0.011, +0.025],
    Transformer +0.016 [+0.007, +0.025] / +0.026 [+0.017, +0.035].
  - *Gap closed to stock-280:* CNN converged 30.4% / 42.9%, Transformer converged 13.3% / 28.5%; neither STRONG
    nor MODERATE. The refiner still does not replace the next budget.
  - *Not run:* the 4k control trained by the same two-phase procedure (cost), so DATA HELPS at convergence is
    not evaluable; the rung-280 continuation (user decision 2026-11-21, balance $9.23; see decisions.md 18:55
    UTC). At rung 280 the CNN looks converged after one pass by its curve; the Transformer is not.
  - *Never trained on (no verdict), converged arms at rung 140, gain over stock:* OCRBench CNN +0.028 [+0.012,
    +0.045], Transformer −0.011 [−0.027, +0.006]; AI2D −0.004 / −0.012; MMStar +0.003 / −0.006 (CIs include 0);
    POPE CNN −0.008 [−0.018, +0.003], Transformer −0.016 [−0.027, −0.006]. One-pass arms at rung 280 (run 3's
    summary): CNN within ±0.003 on all four sets (CIs include 0); Transformer −0.030 OCRBench, −0.020 AI2D,
    −0.024 MMStar (CIs exclude 0; its third seed is the stock checkpoint), −0.004 POPE. So the CNN's gain
    carries over to unseen text reading at 140 and is neutral elsewhere; the Transformer does not transfer
    and lowers general sets.
  - Final files: `outputs/results/refiner_run4/rung140/summary.md`, `refiner4_curves_rung140.png`; run 3:
    `outputs/results/refiner_run3/summary.md`, `refiner3_curves.png`. Run 4 cost ≈ $4.90 (pod EXITED, not
    terminated). In the figure the Transformer's training KL drops at each new pass while its held-out KL
    stays flat (memorising repeated rows), consistent with the stop.

- **F41. Refiner run 4, rung 280 (28k, cosine pass continued at 1e-4 with halving on plateau, cap 2 passes), 2026-11-24: training to convergence does not help the CNN; it helps the Transformer; the CNN's lead shrinks.** Files: `outputs/results/refiner_run4/rung280/summary.md`, launch commit `2379464`, pod `vagaxowjjiy5uo` (Community RTX 5090). Rules as in the rung-140 launch (`notes/decisions.md`).
  - Convergence: 5 of 6 arms stopped by the rule; Transformer seed 2 hit the step cap (NOT CONVERGED at the cap). CNN seeds 1 and 2 report their phase-one checkpoints (the continuation never went below them).
  - InfographicVQA / DocVQA validation (2,000 each, one batch, stock-280 0.4581 / 0.7764, stock-560 0.5505 / 0.8454): CNN converged +0.0218 [+0.0109, +0.0326] / +0.0282 [+0.0183, +0.0388], gap closed 23.6% / 40.9%; CNN converged minus one pass +0.0009 [-0.0011, +0.0028] / -0.0001 [-0.0016, +0.0013] (no gain). Transformer converged +0.0167 [+0.0050, +0.0290] / +0.0150 [+0.0037, +0.0261], gap closed 18.1% / 21.8%; converged minus one pass +0.0148 [+0.0072, +0.0225] / +0.0123 [+0.0062, +0.0183].
  - CNN minus Transformer at convergence: +0.0051 [-0.0045, +0.0145] InfographicVQA (no difference claimed), +0.0132 [+0.0057, +0.0209] DocVQA (holds). At rung 140 it was +0.0197 on both.
  - Reading (the assistant's): the one-pass result at 280 understated the Transformer (it was undertrained, not unable); with enough steps it beats stock at 280. The CNN still wins or ties everywhere and needs one pass. "The Transformer does not beat stock at 280" must no longer be said.
  - Not re-evaluated: the unseen-dataset rows (OCRBench, AI2D, MMStar, POPE) still use run 3's one-pass checkpoints at 280.
  - Deck (2026-11-24): slide "refiner-val" now carries the 280 converged cells (0.480 / 0.805 CNN, 0.475 / 0.791 Transformer), all 280 cells from this batch; conclusion slide rewritten; slide 6 rewording; slide 7 and 8 redrawn as Gemma-aware diagrams. A literature search on 2026-11-24 found two papers that already use Gemma 4 E4B (arXiv 2610.23974 token pruning; arXiv 2611.20006 "Glance, then Select"), so "first study on Gemma 4 E4B" is not claimed; they should be added to related work.


## 3. What the literature already says (checked 2026-11-10)

- **Downsampling beats token-compression methods** on common benchmarks:
  VTC-Bench, "Are We Using the Right Benchmark", ACL 2026, https://arxiv.org/abs/2510.07143
  → our finding F1 is a Gemma 4 instance of a known effect, not a new discovery.
  Their proposal: judge methods on the samples where downsampling fails (we do this in F4).
- **Random pruning and pooling beat FastV / SparseVLM**: Wen et al., ACL 2025 Findings,
  https://arxiv.org/pdf/2502.11501. Similar: UniPruneBench https://arxiv.org/pdf/2511.02650v2,
  https://arxiv.org/html/2512.07580 (Qwen2.5-VL), IVC-Prune (ICLR 2026) https://arxiv.org/html/2602.03060v1
- **Checked 2026-11-12: the obvious "use the right lever" methods are also published.**
  Dropping redundant patches *before* the encoder, training-free: PixelPrune
  https://huggingface.co/papers/2604.00886 (weaker on position-sensitive tasks), Dyna-ViT (CVPR
  2026 Findings), V-PRUNE, FlashGaze (video), DocKylin's Adaptive Pixel Slimming (AAAI 2025,
  https://arxiv.org/abs/2406.19101v4). Choosing the resolution per query: CARES (ACL 2026,
  https://arxiv.org/html/2510.19496v1; needs a separate 350M proxy VLM), VisionThink
  (https://arxiv.org/pdf/2507.13348; RL fine-tuning, the model requests high-res), AwaRes
  (https://arxiv.org/html/2603.16932; retrieves high-res crops), an edge-to-server entropy
  cascade (https://arxiv.org/pdf/2512.16349). Not found: a router that needs no extra model and
  reuses the target model's own lowest-budget vision pass, on a budget-trained edge VLM.
- **Read in full on 2026-11-12: `notes/related_work.md`** (VTC-Bench, CARES, PixelPrune,
  VisionThink, AwaRes, Dyna-ViT: compute used, limitations and future work in their own words, and the
  gaps we can fill). Short version: VTC-Bench (one GPU, eval only) asks for "more base models
  that have great dynamic resolution support", has no DocVQA/InfoVQA, no latency and no learned
  compressors; CARES names its dependence on a 350M proxy VLM and weak dense-OCR allocation as
  limitations and has no image-only ablation or edge model; PixelPrune is training-free and
  image-only, never tried on Gemma; VisionThink and AwaRes fine-tune a 7B LLM (out of reach).
  Dyna-ViT (read from the user's PDF): one T4, image classification only, fixed keep ratio per
  dataset and a task-agnostic proxy, both listed as its own limitations.
- Nothing found that tests this on Gemma 4 or on a model trained at several token budgets.
- From memory, **not yet verified against the papers**: Honeybee (C-Abstractor vs D-Abstractor)
  and Cambrian-1 (SVA) compare conv vs attention connectors in full training; Qwen2-VL and
  InternVL merge neighbouring patches by ordered concat + projection; LLaVA-HR and Mini-Gemini
  inject high-res features into a low-res path in full training. Verify before citing.
- Gemma 4 tech report facts are in `notes/gemma4_internals.md` (all its vision numbers are in
  thinking mode, so they are not comparable to ours).

## 4. Assessment and plan

**Can we compete with training-free reducers (FastV, VisionZip, SparseVLM)?** Not on their
terms (many models, 8–20 benchmarks, saturated field, and the field's own critiques show
downsampling beats them). The narrow slice we can claim: *at equal token count, a small learned
residual from high-res patches beats downscaling on resolution-sensitive document questions, on
a frozen budget-trained VLM.* Compete on token budget (context length, memory), not on TTFT.

**Hybrid design (under test):** base = Stock-140 tokens; the merger adds a zero-init residual
computed from the high-res patch grid (exactly 6× the token grid). Step 0 = Stock-140.
This is a pilot exception to CLAUDE.md's "base path is always the k×k average"; CLAUDE.md
changes only if the user adopts the design.

**Hybrid pilot (commit `199cebb`, scripts `10`–`13`, `run_hybrid_pilot.sh`):**
- Arm `H` (`HiResConv`, 1,402,656 params) reads the high-res patches.
- Control `Bwide` (1,402,512 params) sees only the Stock-140 token; same training.
- Same teacher (3×3 pool of high-res patches), KL loss, 4K mix, steps, seed as Arm B.
- **Decision rule, fixed before results** (`notes/decisions.md`): GO if H − Stock-140 ≥ +0.02
  on at least one set (paired CI excluding 0), not negative on the other, and H − Bwide ≥ +0.01.
  KILL if H − Stock-140 < +0.01 on both, or H ≈ Bwide. Between: one larger-data run.
- Latency table for Stock-140/280/560, Arm A and the hybrid is produced by the same pipeline.

**If GO, next steps in order:** (1) 3 seeds for H and Bwide; (2) capacity upper bound and a
3-point learning-rate check scored on a held-out split of the *training* mix; (3) merger
families on the hybrid base as tools for one hypothesis, "the lost information is spatial
arrangement inside the window": order-blind (MLP, CA = LLaVA-UHD v3 content-adaptive pooling)
vs order-aware (Conv = low-rank 6×6 stride-6 convolution, Attn + slot-position bias);
(4) **shuffle ablation** (permute the 36 patches inside each window): an order-aware arm's
gain should vanish, an order-blind arm should not change; (5) one or two cheap untrained
baselines at 140 tokens (uniform subsampling, one easy-to-port training-free method).

**If KILL:** the project becomes a diagnostic study: why post-hoc token reduction fails on a
budget-trained VLM (F1–F4 + latency + probes), with the hybrid as a negative result.

**Idea to consider later (not planned, not tested):** since the ViT is the cost, the efficient
place to save is *before or inside* the encoder: run the high-res pass only on the image regions
that need it (text-dense windows), or merge tokens inside the ViT. A selective high-res residual
would keep the hybrid's accuracy on small text at a fraction of its extra vision cost.

**Cut from scope (decided in discussion, 2026-11-09/10):** Mamba merger (not required: the
course asks for CNNs *and* Transformers/Mambas; a 36-token window removes Mamba's advantage),
4×4 and 12×12 windows, most of the 10-benchmark list. Keep InfoVQA, DocVQA, ChartQA test and
one general set. The LoRA ceiling is optional (one run).

**External input considered:** "Astra" proposed a position-aware residual `y = Pool(X) + R(X)`
with zero-init, compared against original pooling and content-adaptive pooling at matched
params/data/tokens, with spatial and counting evals and measured TTFT. Adopted as the
order-aware arms above. Note: ordered concat + linear is exactly a k×k stride-k convolution.

**Proposed direction change (2026-11-12, NOT yet approved by the user).** The user judges the
hybrid's gain to be dataset adaptation (F7), so the merger/hybrid line ends as a negative
result. Proposal: keep the diagnosis (F1, F2, F5) as the first half and make the method what it
implies: *self-routed budget selection*. Run Gemma's cheapest vision pass (Stock-140 ViT, 32 ms),
let a tiny head (features + question) choose the native budget up front, and reuse the features
when it stays at 140. Compare an image-only CNN router with a question-aware Transformer router
(course requirement, and a real hypothesis: is the needed resolution a property of the image or
of the image-question pair?), against fixed budgets and the random-mixture line; train on one
dataset and test on others to rule out dataset adaptation. First test (about $1–2): label
4K training questions at the three budgets, cache Stock-140 features, train routers on the
laptop, score the accuracy/latency frontier offline. Honest novelty: incremental over CARES
(differences: no proxy model, native budgets, measured edge latency, frozen model).

**Proposal v2 (2026-11-12, NOT approved): region-level selection instead of a 3-way head.**
The user's objection to the router: "too small, just training the classification head".
Larger version with the router as a special case: Gemma looks at the whole page at budget 140,
a trained selector (image-only CNN vs question-aware Transformer) predicts which regions matter
for the question, and only those regions are encoded at high resolution. Training signal
without human labels: where Gemma's own Stock-560 pass attends when answering (self-distillation,
reusing the teacher machinery), optionally answer locations from OCR. Two ways to feed the
regions to the frozen model: (a) as a second image (a crop), which Gemma supports natively;
(b) as a sparse subset of high-res patches with their position ids (needs a check that the
frozen ViT and pooler tolerate it). Baselines: fixed budgets, whole-image router, random
regions, edge/entropy saliency (Dyna-ViT style), blank-block removal (PixelPrune style), oracle
regions. Gates, cheapest first: G1 oracle test (blurry page + sharp crop of the true answer
region, a few hundred val questions, about $1): does frozen Gemma approach Stock-560 accuracy
at lower cost? G2: does the Stock-560 pass's attention land on the answer region? G3: train
selectors. If G1 fails, fall back to the router plus the diagnostic study. Prior-art status:
`notes/related_work.md` section 9 (crowded area, no exact match found by search).

**Proposal v2, sharpened with the user (2026-11-12; user: "this is interesting"; still no go
for paid runs).** The user's wording: "the vision encoder attention and the textual embedding
attention that decides the token number". Precise form: *question-conditioned adaptive
tokenization*. (1) Stock-140 pass gives a grid of coarse tokens; each coarse cell covers
exactly 2×2 Stock-560 tokens (6×6 high-res patches; alignment verified on 4,000 training images
in the hybrid pilot). (2) A small cross-attention selector uses the question's token embeddings
(Gemma's own frozen embedding table, 2,560-d) as queries over the coarse vision tokens after
`embed_vision` (also 2,560-d, the same space) and scores every cell. (3) Each cell is kept
coarse (1 token) or split into its 4 fine tokens; with r split cells the image costs
140 + 3r tokens and about 36r extra ViT patches, so the attention scores set the token count
per question. r = 0 is Stock-140, r = all is Stock-560. Free baseline: cosine similarity
between question embeddings and projected coarse tokens, no training. Unverified, to test
before building: (a) whether the frozen LLM reads a sequence that mixes coarse and fine tokens
(fallback: fine regions as a second image); (b) whether the frozen ViT gives usable fine
tokens when it encodes only the selected patches; (c) whether the Stock-560 pass's attention
is a usable training target. Prior art to check: mixed-resolution / quadtree tokenization for
ViTs (from memory, not verified), plus `notes/related_work.md` section 9.

**User's suggestion (2026-11-12): use the q·k scores between word embeddings and vision
embeddings to learn the relevant parts, and maybe pass only those.** Assessment: possible, and
it is the natural core of the selector (score = (W_q·word)·(W_k·vision token), a learned
bilinear relevance; about 1–2M params). Three variants to keep apart: (1) raw q·k with no
training (free baseline; may be weak because input word embeddings and projected image tokens
are not known to be aligned in Gemma: unverified); (2) q·k read from Gemma's own LLM attention
layers (FastV / SparseVLM style; needs a partial LLM pass first); (3) learned Q and K
projections, trained by distillation with a penalty on how many regions are opened (gates
trained through the frozen LLM, as the merger trainer already does). Two cautions from our own
results: selecting among the *sharp* image's tokens cannot save more than about 18% of TTFT
(F5) and is what published text-guided pruning already does; so the scores must be computed on
the *blurry* tokens and used to decide which regions get encoded sharply. "Pass only the
relevant ones" (drop everything else) is a variant to test against "coarse tokens everywhere +
sharp tokens for relevant regions"; the second keeps page layout and is the safer default.
Prior art for text-guided selection before the LLM exists (from memory, not verified: TRIM,
Recoverable Compression, FocusLLaVA; SparseVLM does it inside the LLM).

**G1 in progress (2026-11-12, approved by the user).** Oracle test of adaptive tokenization
with no training: `scripts/17_ocr_answer_locations.py` (answer locations by OCR),
`scripts/18_mixed_token_oracle.py` (16 settings per question: coarse, fine_all, and for the
box and row oracles: inplace, append, only, sparse_append, crop, shifted control, raw q·k),
`scripts/19_summarize_mixed.py`, pipeline `scripts/run_mixed_oracle.sh`, setup
`scripts/pod_setup_mixed.sh`. Decision rule in `notes/decisions.md` (2026-11-12). User rules
added the same day: no computation on the laptop (everything on RunPod); fastest GPU in stock
if the price is not much higher. On "can we beat AwaRes?": not head-to-head (different,
fine-tuned 7B model); the fair target is relative: AwaRes keeps 99.8% of full-resolution
accuracy at 36% of the tokens, which for us means about 0.849 DocVQA ANLS at about 190 tokens.

**User's goal stated 2026-11-12: a result worth putting on arXiv, ideally beating a published
number.** Plan if G1 passes (not yet approved in detail): published numbers exist only on other
models, so add a second model for a like-for-like table. AwaRes and VisionThink both report
Qwen2.5-VL-7B on DocVQA, ChartQA, OCRBench, POPE, RealWorldQA and V* with lmms-eval. Their
Table 1 averages (accuracy at share of tokens): full resolution 80.46 at 1.00; AwaRes 80.30 at
0.36; VisionThink 79.23 at 0.61; low resolution 73.39 at 0.25; VisionZip 76.47, SparseVLM 75.11,
Holo-V 73.92, all at 0.70. Targets in order of realism for a FROZEN model with a ~1M selector:
(1) beat every training-free pruning method at about half their tokens; (2) beat VisionThink
(79.23) at fewer tokens; (3) come within about 1 point of AwaRes without any LLM fine-tuning.
Beating AwaRes outright is unlikely and is not promised. Cost: inference-only sweeps of a 7B
model on those six benchmarks, a few dollars each. Order: G1 on Gemma, then the same oracle
test on Qwen2.5-VL-7B (does a frozen Qwen read mixed tokens? its ViT uses window attention, so
sparse encoding needs care), then train selectors on both. Gemma stays the edge-model story.

**G1 smoke test (2026-11-12 17:17 UTC, commit `f3b7457`, 6 DocVQA questions; not evidence,
direction only).** Verified exactly on 3 of 3 items: injecting our own coarse tokens gives the
same greedy answers as stock-140, and injecting all fine tokens gives the same answers as the
stock high-res path, so the injection mechanism (`core.get_image_features` override plus
resized image-token spans) is correct. Sparse encoding of all patches equals the full ViT pass
in fp32 (max relative L2 about 2e-5); in bf16 the two differ by 0.7–0.9% median and 9–20% max
per token, which is rounding that depends on sequence layout, not a logic error. Six-question
ANLS: coarse 0.792 (129 tokens), fine_all 0.952 (516), inplace_box 0.928 (175), inplace_row
0.973 (222), only_row 0.932 (124), append_shift (control) 0.625, sparse_append 0.792. Full run:
`scripts/run_mixed_oracle.sh`, an Opus subagent monitors, copies results into `outputs/` and
confirms the pod stops.

**Plan for the selector (G3), proposed 2026-11-12, not yet approved or built.**
- *What it selects:* rows of the coarse token grid (about 10–14 rows per page), because the row
  band is what worked in G1 (F9); cell-level selection is a later extension. Top-K rows, later
  a threshold so the number of rows (and tokens) adapts per question, including zero rows.
- *Model (the user's q·k idea, learned):* question word embeddings from Gemma's frozen table
  and the coarse vision tokens after `embed_vision` (both 2,560-d), each projected to about
  256-d by a trained W_q / W_k; scores = q·k; pooled over question words; a small layer over
  the grid for context; pooled per row. About 1–2M params. Gemma stays frozen and is not in the
  training loop.
- *Labels, cheapest first:* (A) OCR answer rows on training pages (free labels, extractive
  answers only); (D) utility labels: for each training question, try each candidate band and
  record how much it raises the probability of the gold answer (about 10 teacher-forced passes
  per question, about $2 for 4K questions; needs no OCR and covers non-extractive answers);
  (B) Gemma's own attention from the Stock-560 pass (unverified); (C) end-to-end gates with a
  token penalty through the frozen LLM (most expensive). Start with A, add D.
- *Baselines the selector must beat:* random rows, a position prior (answers' usual rows,
  no image, no question), an image-only CNN over the coarse grid (no question; also the
  course's CNN vs Transformer comparison), raw q·k (already at chance), and the oracle as the
  ceiling.
- *Evaluation:* row recall on held-out questions; then end to end on the located subset
  (against the oracle) and on the FULL validation sets (honest numbers, non-extractive
  questions included), with measured TTFT, against Stock-140/280/560; train on DocVQA-train
  labels and test on InfoVQA / ChartQA to check for dataset adaptation.
- *Data:* train splits only, deduplicated against eval hashes (rule 4); the existing 4K mix has
  1,400 DocVQA + 1,400 InfoVQA training questions; a larger mix is cheap because Gemma is not
  trained.
- *Proposed G3 rule (to be fixed before the run):* on the DocVQA located subset the trained
  selector with the oracle's token count recovers at least half of the coarse → oracle-band
  gain (ANLS ≥ 0.762) and beats the position prior and the image-only CNN by ≥ 0.02; on the
  full DocVQA validation set it lies above the Stock-140 → Stock-560 line at its measured TTFT.
- *Cost estimate:* about $2–3 (feature caching, OCR on pod CPUs in parallel processes, selector
  training in minutes, one full-validation evaluation).

**Non-document benchmarks (user question 2026-11-12; nothing measured yet).** All evidence so
far is document OCR. Proposed first step, before building a docs-only selector: a budget sweep
(Stock-140 / 280 / 560) on the non-document benchmarks of the AwaRes / VisionThink table:
ChartQA test, OCRBench, POPE, RealWorldQA and V* Bench (plus TextVQA val as scene text), about
$2 on an L40S. It shows per benchmark whether there is any gap between blurry and sharp to
recover (as F8 did for documents). Expectations to test, not facts: little gap on general
perception sets (the Gemma report shows MMMU-Pro 52.6 → 51.4 from 1,120 to 280 tokens), so the
right behaviour there is "sharpen nothing" and the gain is speed, not accuracy; a real gap on
small-detail sets (V*, scene text, chart values). Open design points for non-documents: row
bands suit text lines, compact objects may need cell- or box-level selection; OCR labels do not
exist there, so the "which region helps" utility labels (source D) become the main supervision;
metrics must follow each benchmark's own scoring (lmms-eval) for any comparison with published
numbers.

**Simpler mechanism proposed 2026-11-12 (user: "there has to be a simpler, elegant and natural
solution to use only relevant tokens"); approved by the user ("go") and being tested as G2:
`scripts/20_attention_selector.py`, `21_summarize_attention.py`, `run_attention.sh`, decision rule
in `notes/decisions.md`.** Use no trained selector:
let Gemma's own attention choose. (1) Gemma reads the blurry page and the question, as it does
anyway. (2) At the last question token, read how much attention each row of the blurry page
gets inside the LLM (these are the model's own trained q·k scores between text and image; the
raw input-embedding q·k was at chance, F9). (3) Encode only the most-attended rows sharply and
append them after the question in the same sequence, then let it answer. Because attention is
causal, this is one streaming pass with the KV cache kept: no second model, no training, no
OCR, and it applies to any image type. Token count adapts by thresholding the attention.
Unknowns: whether attention on the *blurry* page lands on the answer rows (test: AUROC and
top-K row recall against the 486 OCR-located answers, per layer); whether sharp tokens placed
after the question are read as well as before it; which layers to trust (choose on half of
the data, test on the other half). Prior work to read first: ViCrop / "MLLMs know where to
look" (ICLR 2025, read in full on 2026-11-12: `notes/related_work.md` section 10; it is the
same mechanism used to ADD tokens and time for accuracy, and it names cost reduction with
variable token budgets as future work), HiDe (arXiv 2510.00054). If
attention localizes only moderately, a few hundred trained weights over the per-layer
attention maps would still be far simpler than the q·k selector of the G3 plan. Cost of the
test: about $1 (one pass with attention outputs on 486 questions plus the end-to-end runs).

**Selector results so far (2026-11-12; details in `notes/results_log.md`).**
- *G2:* Gemma's attention (layer 29 of 42) locates the answer rows: row AUROC 0.83 DocVQA, 0.66
  InfoVQA at the last question token; 0.86 / 0.74 at the last prompt token. Sharp rows appended
  after the question are read 0.07 worse than rows before it, so the plain one-pass design
  failed its rule.
- *G2b (rule passed: GO):* 3 attention-chosen rows placed BEFORE the question: pooled held-out
  0.617 vs 0.495 for the blurry page (+0.122 [+0.083, +0.164], 63% of the oracle's gain; +0.067
  [+0.024, +0.112] over a random band). DocVQA 0.621 → 0.780 (oracle 0.829); InfoVQA 0.428 →
  0.530 (oracle 0.612; margin over random not significant). Repeating the question after the
  sharp rows gives a one-pass layout that is as good pooled (oracle −0.016 [−0.049, +0.015]).
  A random band before the question also gains +0.055. The 50%-mass adaptive rule picks too few
  rows. No training, no OCR at inference, no extra model.
- *Full validation sets (F10):* done 2026-11-12 23:45 UTC; the two-pass setting beats Stock-280 at
  equal tokens on both sets; the one-pass setting ties it on DocVQA and loses on InfoVQA.
- *Still open:* measured latency of the two designs; non-document benchmarks; a better adaptive
  rule; infographics; the comparison on Qwen2.5-VL-7B for a published table; credit to ViCrop
  for the mechanism (`notes/related_work.md` section 10).

**Qwen2.5-VL-7B comparison: gate (stage 1) done on 2026-11-13, outcome in F11: not a GO for the
full table as designed; the user decides how to continue. The original estimate, for reference:** Goal: our own row in the AwaRes / VisionThink table (Qwen2.5-VL-7B, lmms-eval,
six benchmarks: DocVQA val 5,349, ChartQA test 2,500, OCRBench 1,000, POPE about 9,000,
RealWorldQA 765, V* 191; about 18,800 questions). Simplest port: low-resolution first pass
(half resolution per side, as in AwaRes) with attention read-out, then a pixel crop of the
attended region at full resolution as a second image (no token surgery; the zoomed crop was
as good as injected tokens on Gemma, F9). New work: an lmms-eval model wrapper with the
two-pass inference, attention read-out and layer calibration on Qwen, 2-D box selection for
natural images (row bands suit documents only), token-ratio accounting as in AwaRes. Sweeps:
full-resolution baseline and low-resolution baseline in our harness (sanity check against
their 80.46 and 73.39), then ours, plus calibration, debugging and one or two variants:
about 16–20 pod-hours ≈ $12–20 at $0.69–1.09/hr (remaining budget about $32). Engineering:
about 2–4 working days, about a week of calendar time. Staged: stage 1 gate (about $2, 1–2
days): DocVQA 500 + V* 191 + ChartQA 500 with low-res, full-res and low-res + attention crop;
continue only if the crop recovers at least half of the low → full gap at a token ratio
≤ 0.5. Honest expectation: above the training-free pruning rows (VisionZip 76.47 at 0.70) at
fewer tokens is plausible; beating VisionThink (79.23 at 0.61) is uncertain; beating AwaRes
(80.30 at 0.36, fine-tuned) is unlikely. Unknown: whether Qwen's attention localizes as
Gemma's does.

**Latency gate (user go on 2026-11-13: "if latency win is potentially real, yes we have to test that").**
- *Why it might be real (read in the Gemma source, `notes/gemma4_internals.md` item 1):* layers
  24–41 of the LLM reuse the keys/values of layers 22/23. So the attention read at layer 29 needs
  the page and question through 24 layers and only the last token through 6 more, the first
  answer token needs layers 24–41 on the last position only, and the page prefix computed in
  the first pass can be reused in the second. On paper our LLM work is about 9% more than
  Stock-280's (the question is read twice) and our ViT work is less (about 1,100 + 1,050 patches
  in two passes against 2,394 in one), for +0.031 / +0.021 ANLS. The ceiling of the idea is
  Stock-560 accuracy at Stock-280 time; today we capture about half of that gap on DocVQA and a
  fifth on InfoVQA.
- *Why it might not be:* at batch 1 through Hugging Face on a big GPU, time is per-layer overhead,
  not tokens (LLM part 73 ms at 123 tokens, 77 ms at 266), so a second LLM call costs about 50 ms
  whatever its size. Estimate for the plain two-pass: about 190 ms against 125 ms for Stock-280.
- *Test:* `scripts/28_latency_two_pass.py` + `29_summarize_latency.py` + `run_latency.sh`, helpers in
  `src/merger/prefill.py`; rule in `notes/decisions.md` ("Latency gate rule"). Plain and fast
  paths, batch 1 and 8, the stock budgets get the same shortcuts, self-tests gate every setting.
  Results go to `outputs/results/latency_two_pass/`. Status: see section 6.
- *If NO-GO:* shorten the first look (a small trained head on the layer-23 keys, or an earlier
  layer) or raise the gain per sharpened row; not more benchmarks.
- *Outcome (2026-11-13 15:04 UTC):* GO by the rule, in the batched regime only (F12).

**Trained head: plan as of 2026-11-13 (user agreed that training is needed and to the success
criterion; `notes/decisions.md`).**
- *Step 1, action tables (`scripts/30_action_tables.py`, `run_tables.sh`):* for every question of
  DocVQA val, InfoVQA val and a training mix (train splits only, de-duplicated by hash), store
  Gemma's answer from the blurry page and with EACH band of 3 sharp rows (greedy answer, ANLS,
  log-probability of the gold answer), plus first-look features: last-token attention per head
  at layers 23/29/35/41, last-token hidden state at layers 29 and 41, first-token confidence,
  and the attention of each question token at layers 17 and 23 (HiDe's read-out). Any head,
  seed or threshold is then trained and scored exactly by lookup, and the tables give the
  ceilings ("best band", "sharpen only when it helps") before anything is trained.
  Feature shards are large and git-ignored; tables are tracked.
- *Step 2:* ceilings and the training-free baselines from the tables (attention band; confidence
  gate), then heads: CNN vs Transformer (vs Mamba), 3 seeds, and the comparison of first-look
  signals (hidden state as GapSight, last-token attention as ViCrop/LookZoom, question-token
  attention as HiDe). Operating points come from the head's "sharpen or not" threshold.
- *Step 3:* time of the chosen operating points with the head in the loop (batch 1 and 8), and
  an end-to-end accuracy check with the fast path.
- *Credit:* the head design is GapSight's / Q-Zoom's / LookZoom's idea, and Q-Zoom already
  compares against its model's own token caps. What is left to us is narrow: the low-budget
  range on a model with native budgets, encoding only the chosen rows into the same token
  stream, the shared-keys first look, a matched-time comparison with intervals in both regimes
  (including the single-request loss), and the comparison of first-look signals.
  GapSight, Q-Zoom and LookZoom must be read in full before any claim (user asked for PDFs).

**What it would take to beat AwaRes / VisionThink (assessment of 2026-11-13, not a plan).**
Their table: low 73.39 at 25% tokens, VisionThink 79.23 at 61% (83% of the low → full gap),
AwaRes 80.30 at 36% (98%), full 80.46. Ours on three benchmarks: 61% of the gap at 51%. Missing:
(1) a "when" decision: they answer most questions from the low view, we always add a crop;
(2) a better "where" on charts and photos (ChartQA 64% of the gap, V* 47%, random crop as good);
(3) a fallback to full resolution for questions needing detail in several places; (4) their
six-benchmark table ($12–20). AwaRes is 0.16 points under full resolution, so beating it means
full accuracy under 36% of tokens, i.e. a near-perfect gate; theirs comes from LoRA + RL + labels
from two large models. Not realistic training-free or within the remaining budget. VisionThink:
a confidence gate on the low-resolution answer plus our crop might reach it (my guess 30–40%;
$3–5 to check), but AwaRes already dominates it, so it would not carry a paper. Both report
latency. The defensible claim is on another axis: no training of the model, no judge or grounder
models, a small edge model, and a first look made cheap by the shared keys/values.

**PLAN OF RECORD, 2026-11-13 evening (after the multi-agent pass; user: "we can do both, and if
we find a solid plan that can do very good, I will consider increasing the budget"). Supersedes
the older plan below.** Sources: `notes/ideas_2026-11-13.md` (candidates, falsification, skeptic
verdicts), `notes/related_work.md` sections 11–17, F12, F13 and the audit paragraph.
- *Two bars, both reported.* **Bar A (the field's standard, the headline):** beat published
  zoom / selection methods re-implemented on the same frozen model, in accuracy at equal or lower
  cost, and beat the training-free selector with a tiny trained one. **Bar B (the strict one,
  the analysis):** accuracy against the model's own budget ladder at equal measured time, in
  three serving regimes (single request, mixed batches, several questions per page), with
  preprocessing counted and the stock model given every shortcut.
- *Paper in one sentence:* on a frozen edge VLM with native token budgets, question-conditioned
  sharpening from the model's own attention, with a small trained selector, beats prior zoom
  methods on the same model at lower cost; against the model's own ladder at equal time it wins
  on tokens, ties in batches and loses for single requests, and the one lever that does win at
  equal time is a small distilled refiner (if E5 passes).
- *Experiments (A40 at $0.59/h; each rule fixed before the run; about $24 left after E0):*
  - **E0, running tonight (about $1.1):** encoder-side gate (`scripts/32`): banded encoding,
    blank-window pruning, and the clean timing of the trimmed stock vision path. Decides which
    vision path every later timing gives the stock model.
  - **E1 DROPPED by the user on 2026-11-13 ("beating methods on the models they didn't use, not worth it"); the free table-based variants (HiDe-style read-out, GapSight-style head, random band, position prior) stay inside E2 as ablations. Original text:** prior methods on Gemma (about $2.5): a ViCrop-style baseline (relative attention with
    its second prompt, a crop of the original image as a second image) on 1,000 questions per
    set, with accuracy, tokens and measured time. Free from the tables: HiDe-style read-out
    (question-token attention, already stored), a GapSight-style router (hidden-state head with
    loss-gap labels), random band, position prior. *Rule:* our attention band reaches at least
    the ViCrop-style accuracy at no more than its measured time on both sets.
  - **E2, trained selector (about $1.5 with the placebo run):** heads under 0.5M parameters, CNN /
    Transformer / Mamba, 3 seeds, trained on the 3,000-question training table, scored by lookup
    on the 5,801 validation questions; input ablation (hidden state, last-token attention,
    question-token attention, confidence); shuffled-label control; placebo bands to fix the real
    ceiling. *Rule:* at least +0.015 ANLS over the attention band on both sets, larger than the
    seed spread.
  - **E3, honest timing (about $2.5):** 300 random pages with all their questions; timer from the
    image to the first token with preprocessing in and out; batches of 8 different pages; 1, 2
    and 4 questions per page with a cached prefix; stock ladder with the trimmed vision path and
    the fast prefill; two-pass with and without the head; the ViCrop-style baseline; accuracy
    re-scored on the timed path; page-level bootstrap. No pass rule: this is Bar B's table.
  - **E4, confirmation (about $2.5):** the final policy on both full validation sets on the
    timed path (extending the DocVQA table to all 5,349 questions is +$1.5).
  - **E5, distilled refiner, the equal-time candidate (about $3.4 minimal):** the Bwide idea
    (a small module on the cheap tokens, taught by the same frozen model at a higher budget) at
    the 140 rung as MLP, CNN and Transformer variants, one seed each, plus one leave-one-dataset-
    out run; evaluated on 2,000 questions per set. *Rule:* at least +0.015 at equal time on both
    sets; held-out dataset at least +0.01.
  - Base total E1–E5: about $12.5, leaving about $11.
  - **If the budget is raised (about +$20):** seeds and the 280 rung for E5 (+$3.5); a
    10,000-question training table if E2's learning curve is still rising (+$5); Gemma 4 E2B
    replication with timing (+$2); Qwen2.5-VL-3B timed properly, to test whether zooming pays
    more on a model without a native ladder (+$5); one non-document set (ChartQA or TextVQA) with
    tables and baselines (+$4); a compiled-runtime check of the single-request result (+$1).
- *Honest odds (my estimates):* E1 passes about 70%; E2 passes on both sets about 50% (InfoVQA
  more likely than DocVQA); E5 passes in-domain about 70–80%, on the held-out dataset about 30%;
  E3 will show a tie in batches and a loss for single requests.
- *Grader's list under this plan:* baseline beaten on two datasets (at equal tokens today; at
  equal time if E5 passes); training with a CNN / Transformer / Mamba comparison (E2, E5); no
  larger model; novelty in the equal-time analysis, the ceilings, and the comparison of
  first-look signals. One model unless the budget is raised.
- *Dropped after the skeptics:* multi-page documents (NO-GO), reliability as a paper, banded
  encoding as a speed-up (pending E0's clean timing), the Qwen published-table comparison.
- *Still needed from the user:* the presentation date.

**Older plan, superseded (kept for the record): proposed plan as of 2026-11-13 morning.**
Story the plan builds: (1) diagnosis on a budget-trained edge VLM: reducing tokens after the
encoder (pooling, trained mergers, hybrid) loses to native downscaling, and the encoder is half
the cost (F1, F2, F5, F7); (2) oracle: sharp tokens only where the question needs them recover
full accuracy at half the tokens (F9); (3) method: the model's own attention finds where,
without training, and beats Stock-280 at equal tokens (F10); (4) how far it generalizes.
Steps in order, with gates:
1. *Real latency on Gemma* (about $1, half a day): Stock-140/280/560 and both of our versions on
   one GPU, with early exit at layer 29 and KV-cache reuse. Decides whether the headline is
   "tokens and time" or "tokens only".
2. *Qwen2.5-VL-7B gate* (about $2, 1–2 days): does Qwen's attention localize, and does a
   low-resolution pass plus an attention crop recover half of the low → full gap? Decides
   whether a published-table comparison is possible.
3. *Learned read-out and adaptive budget on Gemma* (about $3, 3–4 days): a small trained head
   over the per-layer attention maps that (a) picks the rows better than one fixed layer,
   especially on infographics, and (b) decides how many rows to sharpen, including none.
   CNN head vs Transformer head (course requirement). Labels from training-split questions
   (OCR answer rows and/or which-band-helps); 3 seeds; evaluated on the full validation sets.
4. *Non-document benchmarks on Gemma* (about $3–4, 2 days): ChartQA, TextVQA, POPE, V*,
   RealWorldQA at the three budgets and with the method.
5. *Qwen full table* (about $12–20, about a week), only if step 2 passes.
6. *Write-up*: rewrite README.md and CLAUDE.md for the new direction (they still describe the
   merger project), paper structure per the course criteria, figures, more than 10 citations
   (ViCrop credited for the mechanism).
Budget: steps 1–4 about $9–10; step 5 would take most of the rest. If money or time runs short,
drop step 5's variants first, then step 4's largest sets. Needed from the user: go for steps 1
and 2, the presentation date, OK to squash the partial-result commits, OK to delete the three
stopped pods.

## 5. Course requirements this must satisfy (PhD semester project)

Evaluation criteria: (1) novelty of the problem statement / research questions; (2) technical
level (data, ML/DL process, problem, methods/algorithms); (3) completeness (introduction,
motivation and related work, methodology, results and analysis, discussion and conclusion),
like the reference papers, with more than 10 citations.
Recommended: at least two similar but different evaluation datasets (met: InfoVQA + DocVQA);
CNNs and Transformers/Mambas for image data: **NOT met yet** (the Conv and Attn mergers were never trained; checkpoints exist only for B, P, H and Bwide). To be met by the head comparison (CNN vs Transformer vs Mamba).

Research questions as currently framed: RQ1 why feature averaging loses to downscaling;
RQ2 whether the loss is information or capacity; RQ3 whether spatial order inside the window
is the missing information (CNN vs Transformer comparison sits here); RQ4 accuracy vs measured
latency against Gemma's own budgets.

## 6. Infrastructure and running jobs

| Pod | GPU / price | State (2026-11-10) | Notes |
|---|---|---|---|
| `e4ksca8vtt0z30` `vlm-gemma4-refiner4-140` | RTX PRO 4500 Blackwell Server Edition 32 GB, Secure, US-KS-2, **$0.72/hr** (get-gpu-type 16:39 UTC: LOW stock, US-KS-2 only; CUDA floor 12.8, host CUDA 13.2, 16 vCPU / 13-CPU quota; image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 70 GB container disk, 30 GB persistent `/workspace`; port 22/tcp) | Created 2026-11-21 16:39:35 UTC; GO written 17:23:21 UTC, `train_28k` 17:23:28–22:08:46 UTC, REFINER4 DONE 23:13:22 UTC, stopped by its exit trap ≈ 23:28 UTC; **EXITED** confirmed by get-pod (uptime 24,509 s); not terminated, 30 GB volume bills at the stopped rate. About $4.90 (estimate from uptime) | Refiner run 4, rung 140, PART=28k, CAP_PASSES=3, CAP_USD=10: `scripts/run_refiner4.sh` from commit `e3bb6ed` (git archive in `/workspace/code_r4`), run-3 inputs in `/workspace/r3_in`, 4k files in `/workspace/ckpt_4k`. Results `/workspace/results_r4_rung140` → `outputs/results/refiner_run4/rung140/`, checkpoints `/workspace/ckpt_r4_rung140` → `outputs/ckpt_refiner4/rung140/` (watcher `scripts/watch_refiner4.sh 216.81.151.71 13888 140`). SSH `ssh -i ~/.ssh/runpod_ed25519 -p 13888 root@216.81.151.71`. Stops itself after the pipeline (900 s grace). |
| `e5fwp6up8sx9o1` `vlm-gemma4-refiner3` | RTX PRO 4500 Blackwell Server Edition 32 GB, Secure, US-KS-2, **$0.72/hr** (get-gpu-type 11:57 UTC: LOW stock, US-KS-2 only; the workstation PRO 4500 also LOW at $0.72 in EU-RO-1; CUDA floor 12.8, host CUDA 13.2, 16 vCPU / 13-CPU quota; image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 70 GB container disk, 30 GB persistent `/workspace`; port 22/tcp) | Created 2026-11-21 11:57:31 UTC; GO 12:59:51 UTC, full run 13:00:05–23:43:38 UTC (REFINER3 DONE, exit 0); stopped by the pipeline's exit trap after the 900 s grace (≈ 23:58:33 UTC from the uptime), **EXITED** confirmed by get-pod at ≈ 00:00 UTC on 2026-11-22; not terminated, the 30 GB volume bills at the stopped rate. Uptime 43,262 s = 12.02 h ≈ **$8.65** (estimate from uptime) | Refiner run 3: `scripts/run_refiner3.sh` MODE=full. First launch 11:59:06 UTC from `11a633a` failed in the self-test resume check (12:19:42 UTC; NOSTOP set, pod kept); relaunched 12:27:44 UTC from `cb636fa` (git archive in `/root/code/cb636fa`; NOSTOP removed per the header's relaunch procedure), self-test, preflight and dry run passed, projection FITS. 4k reference checkpoints in `/workspace/ckpt_4k`. Hard stop 2026-11-22 05:20:54 UTC (persisted, timer pid 247). Results `/workspace/results_r3` → `outputs/results/refiner_run3/`, checkpoints `/workspace/ckpt_r3` → `outputs/ckpt_refiner3/` (watcher `scripts/watch_refiner3.sh` in a re-run loop, because the failed attempt's "REFINER3 DONE" stays in pipeline.log). SSH `ssh -i ~/.ssh/runpod_ed25519 -p 10771 root@216.81.151.67`. |
| `aavaikxhj6o42o` `vlm-gemma4-paperp10-a` | RTX PRO 4500 Blackwell Server Edition 32 GB, Secure, US-KS-2, **$0.72/hr** (get-gpu-type 06:09 UTC: LOW stock, US-KS-2 only; CUDA floor 12.8, host CUDA 13.2, 16 vCPU / 13-CPU quota; image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 50 GB container disk, 30 GB persistent `/workspace`; port 22/tcp) | Created 2026-11-21 06:09:30 UTC; stopped by the executor after the final copy (all 24 result files sha256-checked against the local copies); **EXITED** confirmed by get-pod at about 15:00 UTC; not terminated, 30 GB disk bills at the stopped rate. Uptime 2,442 s + 29,202 s ≈ 8.79 h ≈ $6.33 (estimate from uptime, not a billing read) | Paper P10 phase 1, pod a (timing pod; jobs run: selftest, smoke, fitting pass A (9,000) and pass B 1,184 rows (learned gate then discarded by the user), features, timing 300 questions): `scripts/run_paper_p10.sh` TAG=a from commit `9976a1f` (git archive in `/workspace/code/9976a1f`; F19 checkpoint copied to `/workspace/ckpt/`), launched 06:10:19 UTC. Jobs after GO_a: fit, gatefit, timing, feat. Results `/workspace/results_p10` → `outputs/results/paper_p10/` (watcher `scripts/watch_paper_p10.sh a`). Stops itself (300 s grace; 900 s after a failure); safety stop 13 h after the pipeline start. Stopped by the executor's error at 06:50 UTC (killing the safety timer's sleep ran its stop command), restarted 06:50:47 UTC, pipeline relaunched 06:52:45 UTC with a 14 h safety stop (`notes/decisions.md`). SSH `ssh -i ~/.ssh/runpod_ed25519 -p 14970 root@216.81.151.63`. |
| `pnpo1axo52znbr` `vlm-gemma4-paperp10-b` | RTX PRO 4500 Blackwell Server Edition 32 GB, Secure, US-KS-2, **$0.72/hr** (same reads and shape as pod a) | Created 2026-11-21 06:09:39 UTC; pipeline done 16:42:52 UTC (19,325 thinking rows), stopped itself after the 300 s grace; **EXITED** confirmed by get-pod; not terminated, 30 GB disk bills at the stopped rate. Uptime ≈ 10.64 h ≈ $7.66 (estimate from uptime) | Paper P10 phase 1, pod b (evaluation thinking rows): `scripts/run_paper_p10.sh` TAG=b from commit `9976a1f`, launched 06:12:36 UTC. Results `/workspace/results_p10` → `outputs/results/paper_p10/` (per-pod file names; watcher `scripts/watch_paper_p10.sh b`). Stops itself; safety stop 13 h after the pipeline start. SSH `ssh -i ~/.ssh/runpod_ed25519 -p 19758 root@216.81.151.69`. |
| `m5v2pf5b400lz7` `vlm-gemma4-paperp7` | RTX PRO 4500 Blackwell Server Edition 32 GB, Secure, US-KS-2, **$0.72/hr** (get-gpu-type: LOW stock in US-KS-2 at 08:16 UTC; create-pod with CUDA floor 12.8; host CUDA 13.2, 16 vCPU, 13-CPU quota; image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 50 GB container disk, 20 GB persistent `/workspace`; ports 22/tcp only) | Created 2026-11-18 08:16:15 UTC; first launch (commit `f4c3c92`) failed in the smoke (OOM), relaunched 08:23 UTC (commit `d4c3fb6`); **stopped by RunPod at 11:40:48 UTC for low account balance** (audit log actor `runpod`; restart refused, HTTP 402); **EXITED** confirmed by get-pod; not terminated, 20 GB disk bills at the stopped rate. About $2.45 (estimate from uptime, 3.41 h). `t560` unfinished (384 / 2,801): needs funds, start, relaunch with the same command | Paper P7 "look and think" (zoom + thinking on; `scripts/run_paper_p7.sh`, code commit `f4c3c92` (scripts as `5fe4875`), shipped as a `git archive` to `/workspace/code/f4c3c92`). Results `/workspace/results_p7` → `outputs/results/paper_p7_lookthink/` (watcher `scripts/watch_paper_p7.sh`). Waits for GO after the smoke projection; stops itself 300 s after success (900 s after a failure); safety stop 12.5 h after the pipeline start. SSH `ssh -i ~/.ssh/runpod_ed25519 -p 11492 root@216.81.151.41`. |
| `8lzprww4d7kdwg` `vlm-gemma4-paperp6` | RTX PRO 4500 Blackwell Server Edition 32 GB, Secure, US-KS-2, **$0.72/hr** (get-gpu-type: LOW stock in US-KS-2 at 06:23 UTC; create-pod; host CUDA 13.2, 16 vCPU, 13-CPU quota; image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 50 GB container disk, 20 GB persistent `/workspace`; ports 22/tcp only) | Created 2026-11-18 06:23:29 UTC; RUNNING (pipeline started 06:24:28 UTC) | Paper P6 hidden-test submission files (`scripts/run_paper_p6.sh`, code commit `92ed847`, shipped as a `git archive` to `/workspace/code/92ed847`). Results `/workspace/results_p6` → `outputs/results/paper_p6_test/` (watcher `scripts/watch_paper_p6.sh`). Stops itself 300 s after success (900 s after a failure); safety stop 3.83 h after the pipeline start. SSH `ssh -i ~/.ssh/runpod_ed25519 -p 17123 root@216.81.151.70`. |
| `e5225njs6r563u` `vlm-gemma4-paperp5b` | RTX PRO 4500 Blackwell (workstation) 32 GB, Secure, EU-RO-1, **$0.72/hr** (create-pod; host CUDA 13.2, 23-CPU quota; image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 60 GB container disk, no volume; ports 22/tcp only; the Server Edition refused for capacity at 19:10 UTC) | Created 2026-11-17 19:10:49 UTC; pipeline done 22:04:52 UTC, stopped by its exit trap at about 22:09:52 UTC, **EXITED** confirmed by get-pod; not terminated, no volume. About $2.15 (estimate from uptime) | Paper P5 re-run, trimmed scope (decisions 19:40 / 19:11 UTC entries), `scripts/run_paper_p5.sh` from commit `41684f8` (git archive), started 19:11:50 UTC. Results `/workspace/results_p5` → `outputs/results/paper_p5/` (watcher `scripts/watch_paper_p5.sh`). Waits for GO after the smoke projection; stops itself (300 s grace); safety stop 15,800 s after start (23:35 UTC). Cap $3.3. SSH `ssh -i ~/.ssh/runpod_ed25519 -p 16373 root@213.173.110.239`. |
| `z60a6ye7gz2n9v` `vlm-gemma4-paperp4-a` | RTX PRO 4500 Blackwell (workstation) 32 GB, Secure, EUR-IS-1, **$0.72/hr** (host CUDA 13.2, 8 vCPU, 6-CPU quota → 6 threads; image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 40 GB container disk, 20 GB volume; ports 22/tcp only; created after both PRO 4500 variants and the A4000 refused for capacity from about 18:05 UTC) | Created 2026-11-17 18:57:34 UTC; **EXITED** at about 19:45 UTC (uptime 2,868 s, get-pod read): the EXIT trap of the first pipeline (commit `ee76f01`, killed at 19:24 UTC to apply the SDPA fix, see decisions.md 19:30 UTC) was still in its 1,200 s failure grace and stopped the pod once the NOSTOP file was removed; restart refused (host GPU taken). Not terminated; pre-fix outputs copied to `outputs/results/paper_p4/pre_sdpa_fix/`. First run segment 18:57:34–≈19:45 UTC ≈ $0.57 (estimate from uptime). Restarted 2026-11-17 20:07:21 UTC; pipeline done 23:24:21 UTC; stopped by the assistant after the final copy at ≈ 23:26 UTC (segment-2 uptime 11,901 s), **EXITED** confirmed by get-pod; not terminated, 20 GB volume bills at the stopped rate. Total about $2.95 (estimate from uptime) | Paper P4 (Gemma 4 E2B), device (a): `scripts/run_paper_p4.sh` DEV=a; commit `ee76f01` (aborted for the SDPA fix), `bfd7448` (failed at its startup check), now **`9ec524c`** started 20:09:10 UTC (git archive), safety stop 5.5 h later (01:39 UTC). Drop order items 1–2 applied 21:18 UTC (over the $3 cap): pipeline bash killed 21:20 UTC, eval continues; `scripts/run_paper_p4_tail.sh` (commit `2c6c404`) runs the timing without the g50 real check after the eval and stops the pod 120 s after it (expected ≈ 23:35 UTC); safety stop still armed. No device b pod (A4000 had no stock 18:05–21:20 UTC; device b timing dropped). SSH `ssh -i ~/.ssh/runpod_ed25519 -p 30939 root@157.157.221.177`. Results `/workspace/results_p4` → `outputs/results/paper_p4/` (watcher `scripts/watch_paper_p4.sh`). Stops itself (300 s grace, NOSTOP escape) plus a safety stop 5.5 h after 19:00:23 UTC (00:30 UTC). |
| `1hkqgisqoocc65` `vlm-gemma4-paperp5` | RTX PRO 4500 Blackwell (workstation) 32 GB, Secure, EU-RO-1, **$0.72/hr** (get-gpu-type / create-pod; host CUDA 13.2, 27-CPU quota; image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 60 GB container disk, no volume; ports 22/tcp only; both PRO 4500 variants refused for capacity 18:20–18:41 UTC, a create with a 20 GB volume also refused) | Created 2026-11-17 18:41:27 UTC; stopped by the assistant at about 19:05 UTC under the $3 cap rule (eval projected over the cap; code bug found), **EXITED** confirmed by get-pod; not terminated, no volume (container disk only). About $0.28 (estimate from uptime 1,399 s) | Paper P5 ablation table (`scripts/run_paper_p5.sh`, scripts 74/75, code commit `7b19240` via git archive; pipeline started 18:43:06 UTC). Results `/workspace/results_p5` → `outputs/results/paper_p5/` (watcher `scripts/watch_paper_p5.sh`). Waits for GO after the smoke projection; stops the pod itself (300 s grace); safety stop 4 h after start (22:43 UTC). Task cap $3. SSH `ssh -i ~/.ssh/runpod_ed25519 -p 24168 root@213.173.107.30`. |
| `wqksifxy5v022s` `vlm-gemma4-paperp3-b` | RTX A4000 16 GB, Community, **$0.17/hr** (create-pod; host CUDA 12.4, 14 vCPU, 11-CPU quota → 11 threads; image `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` + torch 2.8.0+cu126 in the venv; 40 GB container disk, 10 GB volume; ports 22/tcp only; A4000 out of stock 18:13–18:50 UTC) | Created 2026-11-17 18:51:01 UTC; pipeline done 20:41:09 UTC, stopped itself after the 300 s grace (≈ 20:46 UTC); **EXITED** confirmed by get-pod at 20:47 UTC; not terminated, 10 GB volume bills at the stopped rate. Uptime ≈ 1.92 h ≈ $0.33 (estimate from uptime) | Paper P3, device (b): timing only, `scripts/run_paper_p3.sh` DEV=b, code commit `9e2bd4e` (git archive), launched 18:52:07 UTC, GO written at launch. Results → `outputs/results/paper_p3/` (watcher). Stops itself (300 s grace) plus a safety stop 3.5 h after start. SSH `ssh -i ~/.ssh/runpod_ed25519 -p 1417 root@193.183.22.54`. |
| `fz6l9uookcd760` `vlm-gemma4-paperp3-a` | RTX PRO 4500 Blackwell Server Edition 32 GB, Secure, US-KS-2, **$0.72/hr** (list-gpu-types / create-pod; host CUDA 13.2, 16 vCPU, 13-CPU quota; image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 50 GB container disk, 20 GB volume; ports 22/tcp only; the workstation PRO 4500 refused for capacity at 18:12 UTC) | Created 2026-11-17 18:12:36 UTC; pipeline done 22:51:58 UTC, stopped itself after the 300 s grace (≈ 22:57 UTC); **EXITED** confirmed by get-pod at 22:58 UTC; not terminated, 20 GB volume bills at the stopped rate. Uptime ≈ 4.74 h ≈ $3.41 (estimate from uptime) | Paper P3 (more datasets), device (a): `scripts/run_paper_p3.sh` DEV=a, code commit `9e2bd4e` (git archive), launched 18:13:49 UTC; after the 19:20 UTC amendment its bash was killed at 18:59 UTC (ChartQA eval left running) and `RESUME=1` from commit `e624cab` started 19:02:56 UTC (safety stop 5.5 h after that); SSH `ssh -i ~/.ssh/runpod_ed25519 -p 18307 root@216.81.151.70`. Results `/workspace/results_p3` → `outputs/results/paper_p3/` (watcher `scripts/watch_paper_p3.sh`). Waits for GO after the smoke run; stops itself (300 s grace) plus a safety stop 5 h after the pipeline start. Task cap $4. |
| `f328rige9jpauz` `vlm-gemma4-p0-thinking` | RTX PRO 4500 Blackwell Server Edition 32 GB, Secure, US-KS-2, **$0.72/hr** (host CUDA 13.2, 16 vCPU; image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 60 GB container disk, no volume; ports 22/tcp only; created after both PRO 4500 variants, PRO 4000, RTX 5090 Community, L40S, PRO 5000 and A6000 had refused for capacity 16:20–16:30 UTC) | Created 2026-11-17 16:34:56 UTC; stopped 21:14:09 UTC by its resume driver (audit log), **EXITED** confirmed by get-pod; not terminated (60 GB container disk bills while stopped); uptime 4.654 h ≈ $3.35. Container restarted once ≈ 20:35 UTC (cause unknown); stage 2 resumed 20:56 | P0 thinking-mode reference check (`scripts/run_p0_thinking.sh`, scripts 60/61, code commit `69debc6`). Results `/workspace/results_p0t` → `outputs/results/paper_p0_thinking/` (watcher `scripts/watch_p0_thinking.sh`). The pipeline waits for GO1 / GO2 and stops the pod when it ends; hard safety stop armed at setup. Task cap $4. |
| `wpoy04hgswkjap` `vlm-gemma4-paperp1-a` | RTX PRO 4500 Blackwell Server Edition 32 GB, Secure, US-KS-2, **$0.72/hr** (host CUDA 13.2, 16 vCPU, 13-CPU quota; image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 40 GB container disk, 20 GB volume; the workstation PRO 4500 had no stock) | Created 2026-11-17 14:01:17 UTC; pipeline done 17:08:47 UTC, image-key map 17:10–17:12 UTC; stopped by the assistant after the final copy (uptime 11,385 s), **EXITED** confirmed by the stop call's read; not terminated, 20 GB volume bills at the stopped rate. About $2.28 (estimate from uptime) | Paper P1 + P2, device (a): `scripts/run_paper_p1.sh` DEV=a from commit `4d34745` (git archive). Results `/workspace/results_p1` → `outputs/results/paper_p1/`. NOSTOP set 16:31 UTC (image-key map runs after the timing; then stopped by hand); safety stop 5.5 h after 14:01:59 UTC (19:31:59 UTC). SSH `ssh -i ~/.ssh/runpod_ed25519 -p 17426 root@216.81.151.68`. |
| `x6e2pgrxqmy8j0` `vlm-gemma4-paperp1-b` | RTX A4000 16 GB, Community, **$0.17/hr** (host CUDA 12.4, 14 vCPU, 11-CPU cgroup quota → 11 threads; image `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` + torch 2.8.0+cu126 in the venv; 10 GB volume) | Created 2026-11-17 16:26:57 UTC (A4000 out of stock 14:05–16:09 UTC); pipeline done 17:53:17 UTC; stopped by the assistant after the final copy (uptime 5,258 s), **EXITED** confirmed by the stop call's read; not terminated, 10 GB volume bills at the stopped rate. About $0.25 (estimate from uptime) | Paper P1 + P2, device (b): timing only, `scripts/run_paper_p1.sh` DEV=b from commit `4d34745`; thresholds.json copied in (sha `90b2d899…`). Stops itself (300 s grace) plus a safety stop 4 h after 16:28:15 UTC. SSH `ssh -i ~/.ssh/runpod_ed25519 -p 1063 root@193.183.22.54`. Before it: `tk9bo4xoao4r5v` (A4000, 5 vCPU) created 16:09:22 UTC and terminated at once (below 8 vCPU, no work done). |
| `h90zvgoc2y8cue` `vlm-gemma4-encexit` | RTX PRO 4500 Blackwell 32 GB, Secure, EU-RO-1, $0.72/hr (host CUDA 13.2, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, 40 GB container disk, 20 GB volume) | Created 2026-11-17 09:24:44 UTC; RUNNING | Vision-encoder early exit (`scripts/run_encoder_exit.sh`, code commit `7486150`, shipped as a `git archive`). Results `/workspace/results_ee` → `outputs/results/encoder_exit/`. Pipeline stops the pod itself (300 s grace; 1200 s after a failure) plus a safety stop 3.75 h after its start. SSH `ssh -i ~/.ssh/runpod_ed25519 -p 44207 root@213.173.104.41`. |
| `r0hl8uh6qo4p34` `vlm-gemma4-prefillzoom2-b` | RTX A4000 16 GB, Community, $0.17/hr (host CUDA 12.6, 5 vCPU, 4.25-CPU cgroup quota → 4 threads; v1's A4000 host had 11) | Created 2026-11-17 10:34:57 UTC after the A4000 was out of stock 09:56–10:30 (the stopped `16msp759oybhdn` could not start); pipeline done 11:21:26 UTC; stopped by the assistant after the final copy (uptime 2,839 s), **EXITED** confirmed by the stop call's read; not terminated, 10 GB volume bills at the stopped rate. About $0.13 (estimate from uptime) | Prefill zoom v2, device (b): timing only (DEV=b, commit `dfefbfc`, GO = c1 written at launch). SSH `ssh -i ~/.ssh/runpod_ed25519 -p 8496 root@205.196.17.124`. |
| `rbfd2f0hbag5aw` `vlm-gemma4-prefillzoom2-a` | RTX PRO 4500 Blackwell Server Edition 32 GB, Secure, US-KS-2, $0.72/hr | Created 2026-11-17 09:56:13 UTC (the stopped `wxxxjcyrc08k84` and `16msp759oybhdn` could not start: host GPUs taken); pipeline done 10:46:44 UTC; stopped by the assistant after the final copy (uptime 3,031 s), **EXITED** confirmed by the stop call's read; not terminated, 20 GB volume bills at the stopped rate. About $0.61 (estimate from uptime) | Prefill zoom v2, device (a): setup + `scripts/run_prefill_zoom_v2.sh` DEV=a from commit `dfefbfc` (selftest, calibration, choice, wait for GO, test, timing). Results `/workspace/results_pz2` → `outputs/results/prefill_zoom_v2/`. SSH `ssh -i ~/.ssh/runpod_ed25519 -p 17019 root@216.81.151.64`. |
| `wxxxjcyrc08k84` `vlm-gemma4-prefillzoom-a` | RTX PRO 4500 Blackwell **Server Edition** 32 GB, Secure, US-KS-2, $0.72/hr | Created 2026-11-17 08:25:36 UTC (the stopped `jwxvfa7aa1z41d` could not start: host GPUs taken; the workstation PRO 4500 had no stock); pipeline (commit `d87a4bf`) done 09:34:06 UTC; stopped by the assistant after the final copy (uptime 4,180 s), **EXITED** confirmed by the stop call's read; not terminated, its 20 GB volume bills at the stopped rate. About $0.84 (estimate from uptime) | Single-prefill self-zoom, device (a): selftest, eval, timing (`scripts/run_prefill_zoom.sh` DEV=a, code commit `d87a4bf` (first launch `e230cdf`, selftest only), shipped as a `git archive` of `scripts src notes/decisions.md outputs/results/gated_zoom/test/preds.jsonl`). Results `/workspace/results_pz` → `outputs/results/prefill_zoom/`. SSH `ssh -i ~/.ssh/runpod_ed25519 -p 15427 root@216.81.151.56`. |
| `16msp759oybhdn` `vlm-gemma4-prefillzoom-b` | RTX A4000 16 GB, Community, $0.17/hr (host CUDA 12.4, image `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` + torch 2.8.0+cu126 in the venv) | Created 2026-11-17 08:25:45 UTC; pipeline (commit `f6ff142`) done 09:43:17 UTC; stopped by the assistant after the final copy (uptime 4,696 s), **EXITED** confirmed by the stop call's read; not terminated, its 10 GB volume bills at the stopped rate. About $0.22 (estimate from uptime) | Single-prefill self-zoom, device (b): timing only (DEV=b, commit `f6ff142`; torchaudio 2.8.0+cu126 installed by hand into the venv, later added to `scripts/pod_setup_prefill.sh`). 11.9-CPU cgroup-v1 quota on a 112-core host. SSH `ssh -i ~/.ssh/runpod_ed25519 -p 1025 root@193.183.22.54`. |
| `jwxvfa7aa1z41d` `vlm-gemma4-gatedzoom` | RTX PRO 4500 Blackwell 32 GB, Secure, EU-RO-1, $0.72/hr | Created 2026-11-17 05:02:12 UTC; one pipeline `scripts/run_gated_zoom.sh` (the pipeline log records code commit `ede9ba2`; thresholds commit `d72b50b`), done 06:36:32 UTC, stop trap 300 s later (about 06:41:32 UTC). **EXITED** (stopped by its own script, not terminated; confirmed by the user with list-pods at 07:12 UTC); its volume disk still bills at the stopped rate. About $1.19 (estimate from logs, `notes/budget.md`) | Confidence-gated self-zoom: `outputs/results/gated_zoom/` (pod `/workspace/results_gz`). SSH `ssh -i ~/.ssh/runpod_ed25519 -p 37534 root@213.173.107.19`. 27-CPU quota, threads pinned. |
| `h4531rakh9mgq0` `vlm-gemma4-twoscale2` | RTX PRO 4500 Blackwell 32 GB, Secure, EU-CZ-1, $0.72/hr | Created 2026-11-17 00:42:13 UTC (the stopped `yw16ly2lgp3lr1` could not start: host GPUs taken); one pipeline `scripts/run_twoscale2.sh` from commit `6cc9264` (00:46–01:49 UTC), stopped by its exit trap at 01:53:54 UTC (audit log), EXITED confirmed by get-pod; about $0.86 | Two-scale control, crop-first re-run (self-test, eval, timing, summary): `outputs/results/fovea_gates/twoscale2/`. SSH `ssh -i ~/.ssh/runpod_ed25519 -p 40153 root@213.192.6.74`. /workspace is a network filesystem (MFS); venv and model on the container disk (lost on stop); results `/workspace/results_fovea/twoscale2`; gate 1 per-item file copied from the repo. Torch threads set to the 27-CPU quota. |
| `yw16ly2lgp3lr1` `vlm-gemma4-fovea` | L40S 48 GB, Secure, $1.09/hr | Created 2026-11-16 17:26:11 UTC; RUNNING at hand-back (19:21 UTC): queued drivers run the un-pooling test (`scripts/run_unpool.sh`, commit `7de1e30`) then the two-scale control (`scripts/run_twoscale.sh`, commit `15e73f0`), and the last one stops the pod 5 min after it ends (expected about 22:40 UTC); safety stop 2026-11-17 00:30 UTC | Fovea gate 1 (done, `outputs/results/fovea_gates/gate1/`), un-pooling and two-scale control (running). SSH `ssh -i ~/.ssh/runpod_ed25519 -p 18215 root@202.181.159.219`. venv and model on the container disk; results `/workspace/results_fovea/`. Local detached watchers (`scripts/watch_unpool.sh`, `scripts/watch_twoscale.sh`) copy to `outputs/results/fovea_gates/`. |
| `2s7fjbi5ds1d30` `vlm-gemma4-refiner2` | RTX PRO 4500 Blackwell Server Edition 32 GB, Secure, US-KS-2, $0.72/hr | Ran 2026-11-16 16:32:42 → 2026-11-17 about 01:19:45 UTC; EXITED (stopped by the assistant after the final copy, confirmed by a pod read) | Refiner run 2: step 3a and Run A (Run B / C cancelled by the user's plan change). About $6.3. Commits `0434e91` (pipeline), `d8f0baa` (stop-after-Run-A watchdog). Results in `outputs/results/refiner_run2/`, final checkpoints in `outputs/ckpt_refiner2/runA/`. The 40 GB volume keeps the 28,322-row mix (`/workspace/mix_32k_store`, sha `6fcbeda2…ed4bf`) for a later Run B; /workspace is a network filesystem on this host; container disk (venv, model cache) lost on stop. |
| `o77tnqm65zpn7e` `vlm-gemma4-refiner` | RTX PRO 4500 Blackwell 32 GB, Secure, EU-RO-1, $0.72/hr | Ran 2026-11-14 16:30 → 21:38 UTC; EXITED (stopped by the assistant once idle, confirmed by the stop call's read) | Strict timing (F18), refiner rungs 140 and 280 (F19). About $3.7. venv and data on the container disk (lost on stop); model cache, results and `/workspace/ckpt_refiner` on the 40 GB volume disk. Final checkpoints also in `outputs/ckpt_refiner/` (git-ignored).
| `e64gin8t21l77k` `vlm-gemma4-latency` | A40 48 GB, Secure, CA-MTL-1, $0.59/hr | Ran 2026-11-13 14:28 → about 22:43 UTC; EXITED (pod read 2026-11-14) | Latency gate (F12), action tables (F13), encoder-side gate (F14), selector heads (F15), placebo / recall (F16), free selectors (F17). About $4.9. All results in the repo; feature shards (`feat_*.npz`, git-ignored) are on the laptop under `outputs/results/selector_tables/full/` with checksums. 40 GB disk bills while stopped. |
| `e64gin8t21l77k` `vlm-gemma4-latency` | A40 48 GB, Secure, CA-MTL-1, $0.59/hr | Created 2026-11-13 14:27:46 UTC; RUNNING at 15:05 UTC, stops itself at about 15:34 UTC (pipeline grace 1800 s; 2 h safety timer at 16:29 UTC as a backstop) | SSH `ssh -i ~/.ssh/runpod_ed25519 -p 22024 root@69.30.85.48`. Latency gate `scripts/run_latency.sh` (script 28 + summary 29) from commit `34ecd64`: smoke test (`--n 4 --selftest 2 --warmup 1 --reps 1`, all five settings valid) 14:33–14:36 UTC, full run 14:37–15:04 UTC. Results in `outputs/results/latency_two_pass/` (`raw.jsonl`, `selftest.json`, `summary.md`), smoke test in `…/smoke/`, logs in `…/logs/`. Peak GPU memory 18.1 GB (batch 1), 18.8 GB (batch 8). |
| `788aei08o78hc5` `vlm-gemma4-dev` | A5000, CA-MTL-1, $0.27/hr | No longer in the account's pod list on 2026-11-12 (not deleted by the assistant). Was EXITED since 2026-11-06 | 50 GB disk still bills at the stopped rate. Everything that matters is backed up in `outputs/`. User may delete it. |
| `a0yxwgdp9xwmh8` `vlm-qwen-gate` | RTX 4090 24 GB, Secure, $0.89/hr | Qwen gate 2026-11-13 05:26–08:48 UTC; EXITED at about 09:18 UTC (stopped itself; confirmed by a pod read) | SSH `ssh -i ~/.ssh/runpod_ed25519 -p 15569 root@69.145.85.93`. Setup needed three attempts (two PyPI network failures, one script bug: `grep` exit 1 under pipefail) and the first smoke tests found two code problems (eager attention in the ViT ran out of memory; the lmms-eval plugin needs a `tasks` subpackage), all fixed (commits `5927254`, `fed209c`, `0d35f91`, `2970fd0`). First gate pass 06:45–08:03 UTC: full/low/random runs valid; calibration and attention runs invalid (model loaded with eager attention, which lowers Qwen's scores by 0.04–0.06 ANLS; fixed in commit `52343a3`, details in `notes/results_log.md`); those parts relaunched 08:10 UTC with RUNS="attn_band attn_box". Gate pipeline `scripts/run_qwen_gate.sh` first launched 06:45 UTC; log `/workspace/qwen_gate_pipeline.log`, results `/workspace/results/qwen_gate/`; stops itself 1800 s after the run ends. Smoke test on 6 located DocVQA questions (not evidence): attention at layer 25 of 28, row AUROC 0.95–0.97; Qwen at low resolution already 0.97 ANLS vs 0.98 at full. Peak GPU memory 19.2 GB in calibration, 17.9 GB in lmms-eval. |
| `rlk1vxmd416i7j` `vlm-gemma4-g2` | RTX 5090 32 GB, Community, $0.69/hr | G2 (19:42–20:12 UTC), G2b (20:20–20:50), full-validation run (20:55–23:45) on 2026-11-12; EXITED on 2026-11-13 at about 00:15 UTC (stopped itself; confirmed by a pod read) | SSH `ssh -i ~/.ssh/runpod_ed25519 -p 40216 root@87.197.126.165`. Pipeline `scripts/run_attention.sh` launched 19:42 UTC from commit `6404bba`; log `/workspace/attn_pipeline.log`, results `/workspace/results/attn_selector/`; stops itself 1800 s after the run ends. Smoke test (8 questions per set) passed: 3.8 s/question, 16.7 GB peak; on 4 calibration questions relative attention had row AUROC 0.98–1.00 vs raw 0.72–0.89 (far too few to conclude). |
| `sl1cuffq015q1g` `vlm-gemma4-g1` | L40S 48 GB, Secure, EUR-IS-2, $1.09/hr | EXITED 2026-11-12 19:24 UTC after G1 (stopped itself; restart failed a minute later, host GPU taken). Results committed in `7385fbc`; nothing else of value on its disk | SSH `ssh -i ~/.ssh/runpod_ed25519 -p 29095 root@81.27.69.178`. Setup done 17:13 UTC (torch 2.8.0, transformers 5.15.0). Pipeline `scripts/run_mixed_oracle.sh` stops the pod on exit; logs in `/workspace/logs_mixed/` (`ocr2.log`, `mixed_oracle_pass1.log`, `mixed_oracle_pass2.log`), results in `/workspace/results/mixed_oracle/`. First launch (17:19 UTC, commit `f3b7457`) was killed at 18:21 UTC: OCR ran about 60 s/page with the GPU idle (thread oversubscription; see `notes/budget.md`). Relaunched from commit `d417b84`. |
| `9yaespnw20v7jv` `vlm-gemma4-pilot` | A40, EU-SE-1, $0.59/hr | EXITED: the pilot pipeline finished on 2026-11-10 and stopped the pod itself. Briefly restarted on 2026-11-12 only to copy the last results off | SSH `ssh -i ~/.ssh/runpod_ed25519 -p 22109 root@194.68.245.150` (address changes after a restart). Pipeline log `/workspace/hybrid_pipeline.log`, logs in `/workspace/logs_hybrid/`. The pipeline stops the pod itself on exit. |

Pod setup from scratch: `scripts/pod_setup.sh`. Code is shipped with `git archive` to
`/workspace/code/<commit>/` and runs with `GIT_COMMIT=<commit>`. Training mix: 4,000 Cauldron
train-split images, manifest sha256 `878b43aa…99b3` (`outputs/results/smoke_armA/data/`), must
match after any rebuild. Budget ledger: `notes/budget.md`.

**Pilot smoke test (2026-11-10, commit `199cebb`, all passed, no code changes):** rebuilt mix
sha matches `878b43aa…99b3`; hybrid step 0 equals Stock-140 bit for bit (fp32 and bf16, 3 test
images, 100 training images aligned, 5/5 identical greedy answers); training 1.55 samples/s on
the A40, peak 16.8 GB, 0 misaligned samples; eval 0.70 s per question. Projected pipeline time
4.9 h ≈ $2.90. **Preliminary latency, 6 items only (A40, TTFT ms): Stock-140 94, Stock-280 119,
Stock-560 221, Arm A 6×6 179, hybrid 211.** If the full run confirms it, the hybrid costs about
as much as Stock-560 to first token and the 6×6 arm costs more than Stock-280, so neither can
win on TTFT; the case would rest on token count alone. `scripts/13_latency.py` times vision in
a separate pass, which made its vision share unreliable (hybrid: 202 of 211 ms); the fixed
`scripts/15_latency_hooks.py` (commit `e8e7a91`) is queued on the pod to run right after the
pipeline. Also: a test of script 15 overlapped the pipeline's `13` run for about 15 s at
04:30 UTC, so `outputs/results/latency/` may be slightly perturbed; use `latency_v2`.
`scripts/pull_pilot_results.sh` copies results into `outputs/` every 5 minutes.

Results expected from the pilot (pull into `outputs/` and commit): `/workspace/results/latency/`,
`/workspace/results/smoke_armA/{preds,summary}_hybH*`, `…_hybBwide*`, `/workspace/ckpt_hybrid/`.

**Stranded files (2026-11-12):** pod `9yaespnw20v7jv` could not be restarted (4 attempts, host
GPUs taken). Still on its disk: the control's full DocVQA eval (`preds_hybBwide.jsonl` beyond
item 876, `summary_hybBwide.txt`) and `results/latency_v2/`. Locally we have H complete and the
control's InfoVQA complete. Latency can be re-measured with `scripts/15_latency_hooks.py` in
any later GPU session.

## 7. Open decisions for the user

1. Approve or reject the proposed direction change to self-routed budget selection
   (section 4). The hybrid is not adopted, so CLAUDE.md's base-path rule stays as is.
2. Add a private git remote: the repository exists only on the laptop. Related: squash the
   seven partial-result commits of 2026-11-12 (they stored seven versions of a 37 MB attention
   file; `.git` is 236 MB) before any push; needs the user's OK because it rewrites history.
3. Delete the stopped pods to end their disk billing: `9yaespnw20v7jv` (A40), `sl1cuffq015q1g`
   (L40S), `rlk1vxmd416i7j` (RTX 5090), `a0yxwgdp9xwmh8` (RTX 4090, Qwen). All results are in the repo; only the hybrid pilot's
   control DocVQA eval and `latency_v2` on `9yaespnw20v7jv` were never copied (no longer needed).
   The A5000 pod `788aei08o78hc5` is already gone from the account.
5. Next experiments: the latency gate is approved and in progress (section 4). After its result:
   GO → trained read-out head and non-document benchmarks; NO-GO → shorten the first look.
   Qwen full table: not recommended (F11 and the assessment in section 4).
4. `test.R` (unrelated coursework, contains a student ID) is deliberately untracked.

## 8. Working agreements (also in the assistant's memory)

- Commit every finished unit of work; no Claude co-author trailer; never commit `.env`.
- Every result maps to a commit; new experiments get new scripts, logged results' scripts are
  not edited in place.
- Ask before any spend over about $5; always stop pods when idle; pipelines end with a stop.
- Routine operations (commits, pod handling, log polling) go to Opus 5.5 subagents; planning,
  research and interpretation stay with the main model.
- Feedback style: blunt, verdict first, critical points before wins.
- A token reduction counts as a win only if measured time also improves at equal accuracy
  (user, 2026-11-13).
