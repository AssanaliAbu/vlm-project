# Pass rules fixed before the runs

This file collects the rules by which the results in the final report were judged. Each rule was written into the
project's decision log before the run it governs. Every rule below is quoted from that log with its date and the commit
in which the text first appeared, so the order of rule and result can be checked in the git history. The complete log
is a working file kept by the authors and is not part of the repository. "[...]" marks omitted text; names in capitals (for example STRONG, PARTLY) are the verdict labels.

## 1. Refiner: effect size ("gap closed")

Written: 2026-11-16 · first recorded in commit `33cc539` (2026-11-16)

> "Gap closed" = (refined-R − stock-R) / (stock-next-budget − stock-R) on the same questions, where the next budget is
> 280 for rung 140, 560 for rung 280 (and 1120 for rung 560 in Run C), so every evaluation also has a stock row at the
> next budget for the same questions. **STRONG:** the best arm family's seed mean closes ≥ 50% of the gap on both
> DocVQA and InfoVQA at one rung or more, paired CI of the gain excluding 0. **MODERATE:** ≥ 33%. Otherwise the effect
> stays small (workshop level).

Restated unchanged for the converged refiners. Written: 2026-11-21 16:05 UTC · first recorded in commit `7b6f8c5`
(2026-11-21)

> **Gap closed (run 2's rule, unchanged, copied from the 2026-11-16 entry):** [...] Applied to the 28k-converged
> families; the 4k-converged and one-pass families are shown for information.

Outcome: the CNN (the better family) closed 30.4 [21.1, 40.7] % (InfographicVQA) and 42.9 [33.9, 52.0] % (DocVQA) of
the gap at budget 140, and 23.6 [12.1, 34.3] % and 40.9 [29.0, 53.2] % at budget 280; neither STRONG nor MODERATE was
met at either budget. File: `results/metrics_refiner.md`.

Reported in: Results, "Refiner Accuracy" (Table 1).

## 2. Refiner: training to convergence (run 4)

Written: 2026-11-21 16:05 UTC · first recorded in commit `7b6f8c5` (2026-11-21)

> **Continuation (phase two):** step numbering continues phase one's (one curve). Learning rate CONT_LR = **3e-4** for
> every arm [...] Validation on the SAME held-out file (run 3's `val.jsonl`) every 200 continuation steps and at the
> cap [...] **Plateau rule (per arm, at every continuation validation point):** an arm *improves* if its
> validation KL < (1 − 0.005) × its best so far; [...] 4 consecutive non-improving points → its lr is halved and the counter resets
> (3e-4 → 1.5e-4 → 7.5e-5 → 3.75e-5). After the third halving, 4 more non-improving points (patience exhausted at
> CONT_LR / 8) → the arm **STOPS** [...] **Reported checkpoint:** per arm, the lowest held-out validation KL over the
> whole two-phase procedure (phase one's best-val checkpoint and every continuation point; tie → earlier step); never
> chosen on the evaluation sets.

Amendment. Written: 2026-11-21 16:30 UTC · first recorded in commit `a82426d` (2026-11-21)

> *CONVERGED* means: the arm's held-out validation KL failed to improve by 0.5% over four consecutive validation
> points (800 steps) at each of four learning rates (3e-4 and its three halvings); the halving count is never reset;
> [...] *First launch:* rung 140, 28k arms only (PART=28k), cap CAP_PASSES = 3 continuation passes (int(3 × 3,407) =
> 10,221 continuation steps) [...] **CONTINUATION HELPS at a rung:** for the CNN, seed-averaged (28kc − 28k1p), same
> batch, paired 95% CI above 0 on BOTH InfographicVQA and DocVQA (3 seeds per family, none diverged, full 2,000
> questions). Otherwise "training to convergence does not improve accuracy over one pass at this rung". The same
> quantity for the Transformer without a verdict.

Rung 280 only, before any rung-280 continuation. Written: 2026-11-24 08:40 UTC · first recorded in commit `50bda15`
(2026-11-24); the learning-rate change first appeared on 2026-11-21 18:55 UTC in commit `8b22320` (2026-11-21)

> (1) **CAP_PASSES = 2** here against 3 at rung 140 [...] cap = int(2 × 3,407) = 6,814 continuation steps; an arm
> still running at the cap is reported "NOT CONVERGED at the cap", never as converged. (2) **CONT_LR = 1e-4** per the
> 2026-11-21 18:55 UTC entry (rung 280 only; the 50-step ramp from phase one's final 1e-4 is then flat). [...] (5) The
> evaluation, selection, plateau and verdict rules of run 4 (2026-11-21 16:05 and 16:30 UTC entries) are unchanged.

Outcome: CNN, converged minus one-pass checkpoint: +0.3 [-0.1, +0.6] (InfographicVQA) and +0.5 [+0.2, +0.8] (DocVQA)
points at budget 140, +0.1 [-0.1, +0.3] and -0.0 [-0.2, +0.1] at budget 280; the interval is above 0 on both sets at
neither budget, so CONTINUATION HELPS was not met. The Transformer (no verdict) gained +1.0 to +1.9 points, all
intervals above 0. File: `results/metrics_refiner.md`.

Reported in: Methods, "Approach 1: Training by Self-Distillation"; Results, "Refiner Accuracy".

## 3. Gated zoom: validation rule (P1)

Written: 2026-11-17 13:30 UTC · first recorded in commit `88d2cda` (2026-11-17)

> For each B, the thresholds are the entropy quantiles of the skip-stock first look on calibration that give zoom
> rates 25%, 50% and 75%, pooled over the two sets; no accuracy is used to set them. Operating points: `g25`, `g50`,
> `g75`, `g100` (always zoom) at B = 280 and B = 560: eight points. [...] *Baselines on the same axes:* (i) the stock
> line = mixture of the two neighbouring skip-stock budgets at the same measured time [...] *Rule, per device:* a
> point PASSES if its ANLS minus the stock line is > 0 with the CI excluding 0 on BOTH datasets (full sets).
> **CONFIRMED** = at least two points pass on both devices, with times at least 10 points of Stock-1120 time apart.
> **PARTIAL** = at least one point passes on both devices, or two or more pass on one dataset only on both devices.
> **FAIL** = otherwise; then P3–P5 are not started and the result is reported as is.

Amendment (intervals resample images). Written: 2026-11-17 16:35 UTC · first recorded in commit `57efc69` (2026-11-17)

> P1 statistics amended (stricter), after the evaluation started and before any summary, CI or verdict existed [...]
> *Change:* every accuracy CI in P1 is computed twice, (q) paired bootstrap over questions as written, and (c) paired
> cluster bootstrap over IMAGES (resample images with replacement, take all their questions; image key = the dataset's
> own image / document identifier, or the image hash if none exists; [...] **The verdict is stated under both; the
> cluster version (c) is the one that counts and the one the paper cites.**

Outcome: CONFIRMED (image-cluster intervals). On the main GPU 7 of 8 points passed on both sets; the exception, zoom
from 280 at 25%, had an InfographicVQA margin of +1.4 [-0.3, +3.0]. On the RTX A4000 all 8 passed. Passing points lie
more than 10 points of stock-1120 time apart (main GPU: zoom from 280, median, at 51.4 / 41.9 %; zoom from 560, always,
at 79.0 / 76.7 %). File: `results/metrics_zoom_validation.md`.

Reported in: Methods, "Evaluation and Timing Protocol"; Results, "Gated Zoom at Equal Time" (Fig. 2).

## 4. Gated zoom: hidden-test rule (P6)

Written: 2026-11-18 · first recorded in commit `4530e50` (2026-11-18)

> **No tuning on test:** one upload per row and task. Every planned row is uploaded and reported whatever its score;
> no row is re-run or replaced after a score is seen (a file rejected by the format check may be fixed and re-sent,
> answers unchanged).

Amended reading, before any test row. Written: 2026-11-18 · first recorded in commit `e04690f` (2026-11-18)

> Rows per test set become seven ("mirror of the validation table at page 560"): `stock280_skip`, `stock560_skip`,
> `stock1120_skip`, `g25_p560`, `g50_p560`, `g75_p560`, `g100_p560`; thresholds B = 560 from P1's file (g25 0.5930,
> g50 0.0897, g75 0.0047). [...] **Reading (replaces the earlier one):** per test set, each of the four gated points
> is compared with the stock line (mixture of the two neighbouring stock budgets at the point's time); CONSISTENT = on
> both test sets `g50_p560` ≥ `stock1120_skip` and ≥ 2 of the four points are above the stock line; PARTLY = on one
> set; INCONSISTENT = on neither. Scores only, no CIs.

Intervals on the test sets, added after the scores were known. Written: 2026-11-18 · first recorded in commit
`7257b73` (2026-11-18)

> (4) New, not planned before the run: paired bootstrap CIs on test from these scores
> (`scripts/78_paper_p6_server_stats.py`), same procedure as on validation (2,000 resamples, image clusters binding).
> This was added after the point estimates were seen; it adds intervals to comparisons whose definitions (rows,
> stock-line weights) were fixed before any score.

Outcome: PARTLY. InfographicVQA: the median point scored 0.6574 against 0.6365 for stock 1120, and all four points lay
above the stock line (+4.0 to +5.0 points). DocVQA: all four points lay above the line (+0.8 to +1.2), but the median
point scored 0.8867 against 0.8915 for stock 1120. File: `results/metrics_zoom_test.md`.

Reported in: Results, "Gated Zoom on Hidden Test Sets" (Table 2); Methods, "Evaluation and Timing Protocol".

## 5. Gated zoom: further runs (P3, P4, P7)

More datasets (P3). Written: 2026-11-17 17:50 UTC · first recorded in commit `c449c43` (2026-11-17); POPE amendment
2026-11-17 19:20 UTC, commit `7c6e266` (2026-11-17)

> *thresholds are P1's file `outputs/results/paper_p1/thresholds.json` unchanged* (the gate is transferred, not
> re-fitted). [...] *Rule, per dataset:* **HELPS** = at least two of the four B = 560 points (g25, g50, g75, g100) are
> above the stock line with the CI excluding 0 on both devices; **HURTS** = any gated point (g25, g50, g75 at either
> budget) is below the stock line with the CI excluding 0 on either device; **NEUTRAL** = otherwise.

> before any POPE row exists (ChartQA evaluation still running) [...] The rule for POPE is applied on the three splits
> pooled (cluster bootstrap over images); per-split rows are reported.

Outcome: ChartQA HELPS (median point from 560 +1.7 [+0.8, +2.6]; 8 of 8 points above the line on both GPUs), TextVQA
HELPS (+1.1 [+0.5, +1.8]; 4 of 4 from 560 above on both GPUs), POPE HURTS (75% point from 560 -1.4 [-2.1, -0.8]).
File: `results/metrics_ablations.md`; verdict labels in `outputs/results/paper_p3/summary.json`.

Second model, Gemma 4 E2B (P4). Written: 2026-11-17 17:50 UTC · first recorded in commit `c449c43` (2026-11-17)

> *Settings, fixed mechanically, no tuning on E2B:* [...] *Rule:* P1's rule unchanged (point passes if above E2B's own
> stock line with the image-cluster CI excluding 0 on both datasets; **CONFIRMED** = two or more points pass on both
> devices at least 10 points of Stock-1120 time apart; **PARTIAL** / **FAIL** as in P1).

Outcome: PARTIAL, one GPU. Two points from 560 (25% and median) passed on both sets; all four points from 280 lay
below the line on both sets. File: `results/metrics_ablations.md`; verdict in `outputs/results/paper_p4/summary.md`.

Thinking on (P7). Written: 2026-11-18 · first recorded in commit `b03e087` (2026-11-18)

> Rows, InfographicVQA validation, full 2,801 questions, thinking on (`enable_thinking=True`, parser as in P0): [...]
> `zt_p1120` = page 1120 + band + thinking; `zt_p560` = page 560 + band + thinking; [...] ACCURACY WIN = `zt_p1120` −
> `t1120` > 0 with the CI excluding 0. MATCH = not a win, but `zt_p560` − `t1120` has its CI lower bound above −0.010
> (the smaller page with zoom is not worse than the best stock setting). NO = neither.

Outcome: NO. Zoom from 1120 with thinking minus thinking at 1120: +0.2 [-1.3, +1.5] points (not significant); the
model skipped its thinking on 53% of zoomed questions. File: `results/metrics_ablations.md`; verdict in
`outputs/results/paper_p7_lookthink/summary.json`.

Reported in: Results, "Ablations" ("Other data and model").
