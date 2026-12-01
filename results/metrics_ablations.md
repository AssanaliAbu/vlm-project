# Ablations (the runs behind the report's Ablations section and Discussion)

This table lists more than the report quotes: for space the report gives only part of these numbers. Each value is read from the listed tracked file (points = ANLS x 100; intervals are 95% bootstrap intervals as stored; significant = interval excludes 0). Zoom ablations: 500 + 500 validation questions, times on 100 + 100 questions on the second host.

## Zoom

- **random or centred band instead of the attention band (cost, points; all significant?)**: 3.4 to 10.0 points lost; all significant: True
  - details: A_rand_p280 InfoVQA -9.4 [-13.0, -5.9]; A_rand_p280 DocVQA -7.4 [-10.2, -4.8]; A_rand_p560 InfoVQA -6.3 [-9.3, -3.6]; A_rand_p560 DocVQA -3.4 [-5.3, -1.6]; A_centre_p280 InfoVQA -10.0 [-13.4, -6.5]; A_centre_p280 DocVQA -6.1 [-8.8, -3.5]; A_centre_p560 InfoVQA -9.2 [-12.2, -6.2]; A_centre_p560 DocVQA -3.7 [-6.1, -1.4]
  - source: `outputs/results/paper_p5/summary.json`
- **band read at budget-280 or -560 density instead of 1120 density (cost, points)**: 1.5 to 10.7 points lost; all significant: True
  - details: C_d280_p280 InfoVQA -10.7 [-14.0, -7.6]; C_d280_p280 DocVQA -4.4 [-6.8, -2.1]; C_d280_p560 InfoVQA -8.4 [-11.3, -6.0]; C_d280_p560 DocVQA -2.8 [-4.6, -1.1]; C_d560_p280 InfoVQA -4.9 [-7.2, -2.6]; C_d560_p280 DocVQA -2.6 [-4.6, -0.8]; C_d560_p560 InfoVQA -4.7 [-7.3, -2.2]; C_d560_p560 DocVQA -1.5 [-3.1, -0.1]
  - source: `outputs/results/paper_p5/summary.json`
- **another attention layer (23, 35, 41) or a two-pass zoom: largest change in ANLS (points)**: at most 1.9; any significant: False
  - details: A_l23_p280 InfoVQA +0.3 [-1.4, +2.0]; A_l23_p280 DocVQA -0.8 [-2.2, +0.5]; A_l35_p280 InfoVQA -0.8 [-2.3, +0.6]; A_l35_p280 DocVQA -0.6 [-1.5, +0.2]; A_l41_p280 InfoVQA -1.2 [-2.7, +0.4]; A_l41_p280 DocVQA -1.0 [-2.3, +0.2]; A_l23_p560 InfoVQA +1.2 [-0.2, +2.9]; A_l23_p560 DocVQA -0.2 [-1.2, +0.8]; A_l35_p560 InfoVQA +0.1 [-1.4, +1.5]; A_l35_p560 DocVQA -0.4 [-1.4, +0.7]; A_l41_p560 InfoVQA +0.9 [-0.5, +2.5]; A_l41_p560 DocVQA -0.1 [-1.2, +1.0]; E_ts_p280 InfoVQA +0.6 [-2.0, +3.3]; E_ts_p280 DocVQA +0.5 [-1.2, +2.3]; E_ts_p560 InfoVQA -1.9 [-4.7, +0.6]; E_ts_p560 DocVQA +0.5 [-1.2, +2.2]
  - source: `outputs/results/paper_p5/summary.json`
- **other confidence gates (max probability, margin) against the entropy gate: largest ANLS change (points)**: at most 0.7 (over 24 gated rows)
  - source: `outputs/results/paper_p5/summary.json`
- **band twice as large (50% of the rows): any significant gain; worst cell; extra time**: significant gain in any cell: False; worst B_f50_p560 InfoVQA -2.6 [-5.4, -0.0] points (significant: True); extra time 13.0 to 14.9 ms
  - details: B_f50_p280 InfoVQA +0.7 [-2.1, +3.5]; B_f50_p280 DocVQA +0.8 [-1.1, +2.6]; B_f50_p560 InfoVQA -2.6 [-5.4, -0.0]; B_f50_p560 DocVQA +0.5 [-0.9, +1.9]
  - source: `outputs/results/paper_p5/summary.json`
- **two-pass zoom against the single-prefill method, time on the second host**: two-pass 4.5 to 6.1 ms faster
  - source: `outputs/results/paper_p5/summary.json`

## Hardware

- **always zooming, time as % of stock 1120: second host (P5) vs main GPU (P1)**: second host 99.5 to 112.3% (from 560: 110.6 to 112.3%); main GPU 60 to 79%
  - details: second host GPU: NVIDIA RTX PRO 4500 Blackwell; main GPU: NVIDIA RTX PRO 4500 Blackwell Server Edition
  - source: `outputs/results/paper_p5/summary.json`, `outputs/results/paper_p1/summary.json`

## Other data

- **ChartQA: median point from 560 minus the stock line (main GPU); points significantly above on both GPUs**: +1.7 [+0.8, +2.6] points (significant: True); above on both GPUs: 8 of 8 points, 4 of 4 from 560
  - source: `outputs/results/paper_p3/summary.json`
- **TextVQA: median point from 560 minus the stock line (main GPU); points significantly above on both GPUs**: +1.1 [+0.5, +1.8] points (significant: True); above on both GPUs: 5 of 8 points, 4 of 4 from 560
  - source: `outputs/results/paper_p3/summary.json`
- **POPE: median point from 560 minus the stock line; 75% threshold and always zooming from 560 (main GPU)**: median -0.3 [-0.9, +0.3] (significant: False); g75_p560 -1.4 [-2.1, -0.8] (below: True); g100_p560 -1.4 [-2.1, -0.8] (below: True)
  - source: `outputs/results/paper_p3/summary.json`

## Other model

- **Gemma 4 E2B (one GPU): points from 560 passing on both sets; points from 280 below the line on both sets**: passing on both sets: ['g25_p560', 'g50_p560'] (2 of 4 from 560); all four from 280 below the line on both sets: True
  - details: g25_p280 InfoVQA -3.6 [-5.1, -2.0]; g25_p280 DocVQA -0.9 [-2.2, +0.4]; g50_p280 InfoVQA -1.3 [-2.8, +0.2]; g50_p280 DocVQA -2.2 [-3.1, -1.2]; g75_p280 InfoVQA -1.0 [-2.5, +0.5]; g75_p280 DocVQA -1.2 [-2.0, -0.4]; g100_p280 InfoVQA -1.3 [-2.8, +0.1]; g100_p280 DocVQA -1.6 [-2.4, -0.8]
  - source: `outputs/results/paper_p4/summary.json`

## Thinking

- **thinking on, zoom from 1120 minus thinking at 1120 (InfographicVQA); share of zoomed questions without a thought channel**: +0.2 [-1.3, +1.5] points (significant: False); skipped thinking on 53%
  - source: `outputs/results/paper_p7_lookthink/summary.json`

## Trained additions

- **6x6 merger (Arm B re-run) minus stock 140, full validation (points)**: InfoVQA -3.8 [-5.3, -2.4]; DocVQA -18.0 [-19.3, -16.7]
  - source: `outputs/results/smoke_armA/summary_armB-6x6-rerun.txt`
- **6x6 merger with retrained projector (Arm P) minus stock 140, full validation (points)**: InfoVQA -3.7 [-5.2, -2.2]; DocVQA -18.3 [-19.7, -17.1]
  - source: `outputs/results/smoke_armA/summary_armP-6x6.txt`
- **untrained 6x6 path vs stock 140, time to first token (A40, earlier timing protocol)**: 6x6 186.9 ms vs stock 140 105.4 ms
  - source: `outputs/results/latency/latency.md`
- **trained row selectors (non-shuffled heads) below the attention band (points)**: 1.3 to 6.1 points below
  - source: `outputs/results/selector_tables/heads/heads.json`
- **best trained encoder early exit (tr14@1120) minus stock 1120, and its time**: InfoVQA -15.1 [-18.9, -11.3] points at 95.6% of stock-1120 time; DocVQA -11.2 [-13.8, -8.6] points at 95.9% of stock-1120 time
  - source: `outputs/results/encoder_exit/summary.json`

## Discussion

- **finer pooling (k = 2 or 1 instead of 3) of the same features, against k = 3 at the same budget**: 12 of 12 settings lower; significantly lower in 9
  - details: InfoVQA R280_k2 -4.2 [-7.1, -1.4]; InfoVQA R280_k1 -6.9 [-10.4, -3.5]; InfoVQA R560_k2 -0.6 [-3.3, +2.2]; InfoVQA R560_k1 -8.9 [-12.4, -5.5]; InfoVQA R1120_k2 -2.5 [-5.1, +0.1]; InfoVQA R1120_k1 -12.0 [-16.0, -8.2]; DocVQA R280_k2 -6.3 [-9.0, -3.5]; DocVQA R280_k1 -12.3 [-15.7, -9.2]; DocVQA R560_k2 -1.4 [-3.5, +0.7]; DocVQA R560_k1 -11.5 [-14.5, -8.4]; DocVQA R1120_k2 -2.3 [-4.6, -0.2]; DocVQA R1120_k1 -15.2 [-18.3, -12.1]
  - source: `outputs/results/fovea_gates/unpool/summary.json`

## Not regenerated

- none: every ablation number of the section has a tracked source above.
