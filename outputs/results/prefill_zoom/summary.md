# Single-prefill self-zoom: summary

Rule fixed before results (`notes/decisions.md`, "Single-prefill self-zoom"). Accuracy: 500 + 500 test questions (paired with `outputs/results/gated_zoom/test/`; stock and two-pass rows copied from there), ANLS, paired bootstrap 2000 resamples, 95% CI. Time: PIL image -> first answer token, batch 1, mean over pages of the median of reps; % of a stock budget with a page-bootstrap CI.

## Verdicts

Device a (NVIDIA RTX PRO 4500 Blackwell Server Edition):
- **ap: NO** — ordering check: p280 WORSE (InfographicVQA -0.019, DocVQA -0.004); p560 OK (InfographicVQA +0.010, DocVQA +0.003); low point fail (InfographicVQA: Δ560 +0.029 [-0.006, +0.061], time 138.8% [136.7, 140.9] of Stock-560; DocVQA: Δ560 +0.012 [-0.008, +0.033], time 136.8% [134.7, 138.9] of Stock-560); high point fail (InfographicVQA: Δ1120 +0.013 [-0.018, +0.044], time 95.3% [94.1, 96.6] of Stock-1120; DocVQA: Δ1120 +0.018 [-0.000, +0.038], time 93.4% [92.0, 94.9] of Stock-1120)
- **ap_skip: PARTIAL** — ordering check: p280 WORSE (InfographicVQA -0.018, DocVQA -0.002); p560 OK (InfographicVQA +0.011, DocVQA +0.003); low point fail (InfographicVQA: Δ560 +0.030 [-0.005, +0.063], time 117.4% [115.7, 119.2] of Stock-560; DocVQA: Δ560 +0.014 [-0.006, +0.035], time 116.9% [114.9, 118.9] of Stock-560); high point PASS (InfographicVQA: Δ1120 +0.013 [-0.017, +0.044], time 79.4% [78.2, 80.7] of Stock-1120; DocVQA: Δ1120 +0.018 [-0.000, +0.038], time 78.5% [76.9, 80.3] of Stock-1120)
- **ts: NO** — ordering check: n/a; low point fail (InfographicVQA: Δ560 +0.048 [+0.010, +0.081], time 131.7% [130.2, 133.3] of Stock-560; DocVQA: Δ560 +0.016 [-0.006, +0.038], time 132.0% [130.1, 133.8] of Stock-560); high point fail (InfographicVQA: Δ1120 +0.002 [-0.027, +0.029], time 92.2% [90.9, 93.6] of Stock-1120; DocVQA: Δ1120 +0.016 [-0.002, +0.034], time 91.8% [90.7, 93.2] of Stock-1120)

Device b (NVIDIA RTX A4000):
- **ap: NO** — ordering check: p280 WORSE (InfographicVQA -0.019, DocVQA -0.004); p560 OK (InfographicVQA +0.010, DocVQA +0.003); low point fail (InfographicVQA: Δ560 +0.029 [-0.006, +0.061], time 121.2% [119.9, 122.5] of Stock-560; DocVQA: Δ560 +0.012 [-0.008, +0.033], time 122.5% [120.6, 124.2] of Stock-560); high point fail (InfographicVQA: Δ1120 +0.013 [-0.018, +0.044], time 93.5% [92.5, 94.5] of Stock-1120; DocVQA: Δ1120 +0.018 [-0.000, +0.038], time 93.1% [92.1, 94.1] of Stock-1120)
- **ap_skip: PARTIAL** — ordering check: p280 WORSE (InfographicVQA -0.018, DocVQA -0.002); p560 OK (InfographicVQA +0.011, DocVQA +0.003); low point fail (InfographicVQA: Δ560 +0.030 [-0.005, +0.063], time 101.7% [100.6, 102.7] of Stock-560; DocVQA: Δ560 +0.014 [-0.006, +0.035], time 103.0% [101.3, 104.6] of Stock-560); high point PASS (InfographicVQA: Δ1120 +0.013 [-0.017, +0.044], time 77.1% [76.0, 78.2] of Stock-1120; DocVQA: Δ1120 +0.018 [-0.000, +0.038], time 76.6% [75.7, 77.4] of Stock-1120)
- **ts: NO** — ordering check: n/a; low point fail (InfographicVQA: Δ560 +0.048 [+0.010, +0.081], time 119.0% [117.9, 120.1] of Stock-560; DocVQA: Δ560 +0.016 [-0.006, +0.038], time 120.1% [118.4, 121.6] of Stock-560); high point fail (InfographicVQA: Δ1120 +0.002 [-0.027, +0.029], time 92.0% [91.1, 93.0] of Stock-1120; DocVQA: Δ1120 +0.016 [-0.002, +0.034], time 92.3% [91.3, 93.4] of Stock-1120)

## Self-tests

- selftest_a: pages 60, checks 120, dep_exact 120, dep_maxdiff_max 0.0, skip_eq_ap 118, skip_band_eq_ap 120, skipsuffix_eq_ap 118, nocache_eq_ap 119, f25mask_eq_ap 7, prefix_backoff 0, d_ap_nocache_median 0.515625, d_ap_skip_median 0.4140625, d_ap_f25mask_median 32.515625, pages_skip_eq_ap_all_budgets 58, d_ap_skip_max 0.875, d_ap_nocache_max 1.8125, skip_mismatch_margins [0.125, 0.125]
- selftest_a_run1_e230cdf: pages 60, checks 120, dep_exact 120, dep_maxdiff_max 0.0, skip_eq_ap 118, skip_band_eq_ap 120, skipsuffix_eq_ap 118, nocache_eq_ap 119, f25mask_eq_ap 7, prefix_backoff 0, d_ap_nocache_median 0.515625, d_ap_skip_median 0.4140625, d_ap_f25mask_median 32.515625
- selftest_b: pages 60, checks 120, dep_exact 120, dep_maxdiff_max 0.0, skip_eq_ap 119, skip_band_eq_ap 119, skipsuffix_eq_ap 119, nocache_eq_ap 119, f25mask_eq_ap 7, prefix_backoff 0, d_ap_nocache_median 0.5, d_ap_skip_median 0.4375, d_ap_f25mask_median 32.40625, pages_skip_eq_ap_all_budgets 59, d_ap_skip_max 11.5625, d_ap_nocache_max 2.25, skip_mismatch_margins [0.0], d_ap_skipsuffix_max 0.75
- selftest_b_run1_d87a4bf: pages 50, checks 100, dep_exact 100, dep_maxdiff_max 0.0, skip_eq_ap 99, skip_band_eq_ap 99, skipsuffix_eq_ap 99, nocache_eq_ap 99, f25mask_eq_ap 7, prefix_backoff 0, d_ap_nocache_median 0.5, d_ap_skip_median 0.4375, d_ap_f25mask_median 32.40625, pages_skip_eq_ap_all_budgets 49, d_ap_skip_max 11.5625, d_ap_nocache_max 2.25, skip_mismatch_margins [0.0]

## InfographicVQA (n = 500)

Rows: stock280 0.473; stock560 0.557; stock1120 0.617; ts_p280_f25_a280 0.605; ts_p560_f25_a560 0.619; ap_p280 0.586; ap_p280_skip 0.587; ap_p280_nocache 0.585; ap_p560 0.629; ap_p560_skip 0.630; ap_p560_nocache 0.630

| Difference | ANLS [95% CI] |
|---|---|
| ap_p280 - stock560 | +0.029 [-0.006, +0.061] |
| ap_p280 - stock1120 | -0.031 [-0.063, +0.002] |
| ap_p280 - stock280 | +0.113 [+0.078, +0.149] |
| ap_p280 - ts_p280_f25_a280 | -0.019 [-0.048, +0.010] |
| ap_p560 - stock560 | +0.072 [+0.042, +0.101] |
| ap_p560 - stock1120 | +0.013 [-0.018, +0.044] |
| ap_p560 - ts_p560_f25_a560 | +0.010 [-0.017, +0.039] |
| ap_p280_skip - stock560 | +0.030 [-0.005, +0.063] |
| ap_p280_skip - stock1120 | -0.029 [-0.062, +0.003] |
| ap_p280_skip - stock280 | +0.114 [+0.079, +0.151] |
| ap_p280_skip - ts_p280_f25_a280 | -0.018 [-0.047, +0.011] |
| ap_p280_skip - ap_p280 | +0.001 [+0.000, +0.004] |
| ap_p560_skip - stock560 | +0.072 [+0.043, +0.103] |
| ap_p560_skip - stock1120 | +0.013 [-0.017, +0.044] |
| ap_p560_skip - ts_p560_f25_a560 | +0.011 [-0.015, +0.039] |
| ap_p560_skip - ap_p560 | +0.001 [-0.006, +0.008] |
| ap_p280_nocache - stock560 | +0.027 [-0.008, +0.061] |
| ap_p280_nocache - stock1120 | -0.032 [-0.065, +0.001] |
| ap_p280_nocache - stock280 | +0.112 [+0.076, +0.148] |
| ap_p280_nocache - ts_p280_f25_a280 | -0.020 [-0.050, +0.008] |
| ap_p280_nocache - ap_p280 | -0.001 [-0.004, +0.000] |
| ap_p560_nocache - stock560 | +0.073 [+0.043, +0.101] |
| ap_p560_nocache - stock1120 | +0.013 [-0.018, +0.044] |
| ap_p560_nocache - ts_p560_f25_a560 | +0.011 [-0.016, +0.039] |
| ap_p560_nocache - ap_p560 | +0.001 [-0.002, +0.005] |
| ts_p280_f25_a280 - stock560 | +0.048 [+0.010, +0.081] |
| ts_p280_f25_a280 - stock1120 | -0.012 [-0.046, +0.022] |
| ts_p280_f25_a280 - stock280 | +0.132 [+0.096, +0.169] |
| ts_p560_f25_a560 - stock560 | +0.062 [+0.031, +0.091] |
| ts_p560_f25_a560 - stock1120 | +0.002 [-0.027, +0.029] |

Agreement (per page budget):

- p280: ap_band_eq_twopass 0.49; ap_band_abs_shift_mean 1.842; skip_band_eq_ap 0.994; skip_band_eq_twopass 0.49; skip_first_eq_ap [497, 500]; nocache_first_eq_ap [494, 500]; nocache_pred_eq_ap [489, 500]; skip_pred_eq_ap [497, 500]; prefix_backoff 0; d_logit_nocache_median 0.625; d_logit_skip_median 0.4062; mean_tokens_ap 520.624; anls_ap_when_band_eq 0.6462; anls_ts_when_band_eq 0.6284; anls_ap_when_band_ne 0.5281; anls_ts_when_band_ne 0.5823
- p560: ap_band_eq_twopass 0.434; ap_band_abs_shift_mean 2.586; skip_band_eq_ap 0.994; skip_band_eq_twopass 0.43; skip_first_eq_ap [496, 500]; nocache_first_eq_ap [497, 500]; nocache_pred_eq_ap [489, 500]; skip_pred_eq_ap [496, 500]; prefix_backoff 0; d_logit_nocache_median 0.625; d_logit_skip_median 0.375; mean_tokens_ap 791.456; anls_ap_when_band_eq 0.6914; anls_ts_when_band_eq 0.6623; anls_ap_when_band_ne 0.5813; anls_ts_when_band_ne 0.5856

## DocVQA (n = 500)

Rows: stock280 0.802; stock560 0.857; stock1120 0.874; ts_p280_f25_a280 0.873; ts_p560_f25_a560 0.890; ap_p280 0.869; ap_p280_skip 0.871; ap_p280_nocache 0.869; ap_p560 0.893; ap_p560_skip 0.893; ap_p560_nocache 0.893

| Difference | ANLS [95% CI] |
|---|---|
| ap_p280 - stock560 | +0.012 [-0.008, +0.033] |
| ap_p280 - stock1120 | -0.005 [-0.025, +0.014] |
| ap_p280 - stock280 | +0.067 [+0.045, +0.090] |
| ap_p280 - ts_p280_f25_a280 | -0.004 [-0.023, +0.015] |
| ap_p560 - stock560 | +0.036 [+0.016, +0.057] |
| ap_p560 - stock1120 | +0.018 [-0.000, +0.038] |
| ap_p560 - ts_p560_f25_a560 | +0.003 [-0.015, +0.021] |
| ap_p280_skip - stock560 | +0.014 [-0.006, +0.035] |
| ap_p280_skip - stock1120 | -0.003 [-0.023, +0.016] |
| ap_p280_skip - stock280 | +0.069 [+0.046, +0.093] |
| ap_p280_skip - ts_p280_f25_a280 | -0.002 [-0.021, +0.016] |
| ap_p280_skip - ap_p280 | +0.002 [+0.000, +0.006] |
| ap_p560_skip - stock560 | +0.036 [+0.016, +0.057] |
| ap_p560_skip - stock1120 | +0.018 [-0.000, +0.038] |
| ap_p560_skip - ts_p560_f25_a560 | +0.003 [-0.015, +0.021] |
| ap_p560_skip - ap_p560 | +0.000 [+0.000, +0.000] |
| ap_p280_nocache - stock560 | +0.012 [-0.008, +0.033] |
| ap_p280_nocache - stock1120 | -0.005 [-0.025, +0.014] |
| ap_p280_nocache - stock280 | +0.067 [+0.045, +0.090] |
| ap_p280_nocache - ts_p280_f25_a280 | -0.004 [-0.023, +0.015] |
| ap_p280_nocache - ap_p280 | +0.000 [+0.000, +0.000] |
| ap_p560_nocache - stock560 | +0.036 [+0.016, +0.057] |
| ap_p560_nocache - stock1120 | +0.018 [-0.000, +0.038] |
| ap_p560_nocache - ts_p560_f25_a560 | +0.003 [-0.015, +0.021] |
| ap_p560_nocache - ap_p560 | +0.000 [+0.000, +0.000] |
| ts_p280_f25_a280 - stock560 | +0.016 [-0.006, +0.038] |
| ts_p280_f25_a280 - stock1120 | -0.001 [-0.020, +0.017] |
| ts_p280_f25_a280 - stock280 | +0.071 [+0.046, +0.096] |
| ts_p560_f25_a560 - stock560 | +0.033 [+0.012, +0.054] |
| ts_p560_f25_a560 - stock1120 | +0.016 [-0.002, +0.034] |

Agreement (per page budget):

- p280: ap_band_eq_twopass 0.602; ap_band_abs_shift_mean 0.884; skip_band_eq_ap 0.992; skip_band_eq_twopass 0.606; skip_first_eq_ap [499, 500]; nocache_first_eq_ap [499, 500]; nocache_pred_eq_ap [497, 500]; skip_pred_eq_ap [499, 500]; prefix_backoff 0; d_logit_nocache_median 0.5; d_logit_skip_median 0.375; mean_tokens_ap 521.002; anls_ap_when_band_eq 0.9014; anls_ts_when_band_eq 0.8851; anls_ap_when_band_ne 0.8205; anls_ts_when_band_ne 0.8559
- p560: ap_band_eq_twopass 0.598; ap_band_abs_shift_mean 0.93; skip_band_eq_ap 0.992; skip_band_eq_twopass 0.6; skip_first_eq_ap [497, 500]; nocache_first_eq_ap [500, 500]; nocache_pred_eq_ap [496, 500]; skip_pred_eq_ap [497, 500]; prefix_backoff 0; d_logit_nocache_median 0.5; d_logit_skip_median 0.375; mean_tokens_ap 789.834; anls_ap_when_band_eq 0.9272; anls_ts_when_band_eq 0.9202; anls_ap_when_band_ne 0.8418; anls_ts_when_band_ne 0.8451

## Timing, device a: NVIDIA RTX PRO 4500 Blackwell Server Edition (code d87a4bf)

InfographicVQA (60 pages; ms):

| Setting | prompt tokens | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-560 | % of Stock-1120 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock280 | 297.0 | 14.4 | 22.2 | 33.8 | – | – | – | 70.6 | 62.9% [61.5, 64.5] | 32.1% [31.0, 33.5] |
| stock560 | 568.9 | 21.8 | 41.5 | 48.8 | – | – | – | 112.2 | 100.0% [100.0, 100.0] | 51.1% [50.0, 52.2] |
| stock1120 | 1117.1 | 32.6 | 105.8 | 81.3 | – | – | – | 219.8 | 195.8% [191.5, 200.1] | 100.0% [100.0, 100.0] |
| stock280_plain | 297.0 | 14.1 | 22.3 | 44.9 | – | – | – | 81.5 | 72.6% [71.5, 73.9] | 37.1% [36.1, 38.3] |
| stock560_plain | 568.9 | 22.1 | 41.7 | 69.9 | – | – | – | 133.7 | 119.1% [118.1, 120.1] | 60.8% [59.8, 62.0] |
| stock1120_plain | 1117.1 | 32.7 | 106.0 | 123.2 | – | – | – | 261.9 | 233.3% [227.5, 238.8] | 119.1% [118.6, 119.6] |
| ts_p280_f25_a280 | 559.0 | 13.4 | 22.1 | 34.1 | 6.6 | 21.9 | 49.1 | 147.8 | 131.7% [130.2, 133.3] | 67.2% [66.0, 68.7] |
| ts_p280_f25_a280_s29 | 559.0 | 13.1 | 21.9 | 29.0 | 6.7 | 21.8 | 49.1 | 142.1 | 126.6% [125.1, 128.2] | 64.6% [63.3, 66.3] |
| ap_p280 | 584.2 | 13.0 | 22.0 | 45.8 | 6.4 | 21.8 | 46.4 | 155.8 | 138.8% [136.7, 140.9] | 70.9% [69.5, 72.6] |
| ap_p280_skip | 584.2 | 13.0 | 21.9 | 32.0 | 6.1 | 21.7 | 36.6 | 131.8 | 117.4% [115.7, 119.2] | 60.0% [58.5, 61.8] |
| ap_p280_nocache | 584.2 | 12.9 | 22.1 | 44.1 | 6.3 | 21.9 | 68.5 | 176.4 | 157.1% [154.8, 159.4] | 80.2% [79.1, 81.7] |
| ts_p560_f25_a560 | 830.9 | 20.7 | 41.7 | 49.2 | 7.2 | 22.0 | 61.5 | 202.6 | 180.5% [178.1, 182.7] | 92.2% [90.9, 93.6] |
| ts_p560_f25_a560_s29 | 830.9 | 20.4 | 41.5 | 43.8 | 7.3 | 21.9 | 61.6 | 197.4 | 175.8% [173.5, 177.9] | 89.8% [88.6, 91.2] |
| ap_p560 | 856.0 | 20.5 | 41.6 | 70.0 | 6.8 | 22.1 | 48.0 | 209.4 | 186.6% [184.0, 189.1] | 95.3% [94.1, 96.6] |
| ap_p560_skip | 856.0 | 20.3 | 41.3 | 46.1 | 6.6 | 21.9 | 37.9 | 174.4 | 155.4% [153.8, 157.0] | 79.4% [78.2, 80.7] |
| ap_p560_nocache | 856.0 | 20.3 | 42.1 | 68.0 | 6.7 | 22.2 | 90.8 | 250.4 | 223.0% [218.5, 227.4] | 113.9% [112.9, 114.9] |

First-token / band checks: ap_p280_nocache_vs_ap_p280 [58, 60]; ap_p280_skip_vs_ap_p280 [58, 60]; ts_p280_s29_vs_ts_p280 [60, 60]; ap_p280_band_eq_ts_p280 [35, 60]; ap_p560_nocache_vs_ap_p560 [60, 60]; ap_p560_skip_vs_ap_p560 [60, 60]; ts_p560_s29_vs_ts_p560 [60, 60]; ap_p560_band_eq_ts_p560 [29, 60]; stock280_plain_vs_fast [60, 60]; stock560_plain_vs_fast [60, 60]; stock1120_plain_vs_fast [60, 60]

DocVQA (60 pages; ms):

| Setting | prompt tokens | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-560 | % of Stock-1120 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock280 | 294.7 | 12.8 | 22.1 | 33.9 | – | – | – | 68.8 | 62.5% [61.0, 64.4] | 31.4% [30.2, 33.0] |
| stock560 | 561.5 | 20.5 | 41.1 | 48.5 | – | – | – | 110.1 | 100.0% [100.0, 100.0] | 50.2% [49.2, 51.4] |
| stock1120 | 1118.0 | 31.9 | 106.3 | 81.0 | – | – | – | 219.3 | 199.2% [194.6, 203.4] | 100.0% [100.0, 100.0] |
| stock280_plain | 294.7 | 12.5 | 22.1 | 44.9 | – | – | – | 79.7 | 72.4% [71.0, 74.1] | 36.4% [35.2, 37.9] |
| stock560_plain | 561.5 | 21.2 | 41.2 | 69.4 | – | – | – | 131.8 | 119.7% [118.6, 120.8] | 60.1% [59.3, 61.0] |
| stock1120_plain | 1118.0 | 31.7 | 106.5 | 122.8 | – | – | – | 261.1 | 237.2% [230.8, 242.6] | 119.1% [118.5, 119.5] |
| ts_p280_f25_a280 | 568.5 | 12.2 | 22.1 | 34.1 | 6.4 | 22.7 | 47.5 | 145.2 | 132.0% [130.1, 133.8] | 66.2% [64.7, 68.0] |
| ts_p280_f25_a280_s29 | 568.5 | 11.4 | 21.8 | 29.0 | 6.3 | 22.6 | 47.4 | 138.9 | 126.2% [124.3, 128.1] | 63.4% [61.8, 65.2] |
| ap_p280 | 590.4 | 11.7 | 21.9 | 45.0 | 5.7 | 22.6 | 43.3 | 150.6 | 136.8% [134.7, 138.9] | 68.7% [67.2, 70.5] |
| ap_p280_skip | 590.4 | 11.7 | 21.8 | 31.4 | 5.8 | 22.5 | 35.0 | 128.7 | 116.9% [114.9, 118.9] | 58.7% [57.1, 60.8] |
| ap_p280_nocache | 590.4 | 11.9 | 22.0 | 43.4 | 6.0 | 22.7 | 68.9 | 175.1 | 159.1% [157.0, 161.3] | 79.9% [78.6, 81.4] |
| ts_p560_f25_a560 | 835.2 | 20.1 | 41.0 | 48.8 | 7.4 | 22.8 | 61.4 | 201.4 | 183.0% [180.7, 185.1] | 91.8% [90.7, 93.2] |
| ts_p560_f25_a560_s29 | 835.2 | 20.1 | 41.0 | 43.4 | 7.2 | 22.8 | 61.6 | 196.4 | 178.4% [176.2, 180.4] | 89.6% [88.4, 90.9] |
| ap_p560 | 857.1 | 20.0 | 40.9 | 69.5 | 6.4 | 22.9 | 44.8 | 204.8 | 186.1% [183.3, 188.8] | 93.4% [92.0, 94.9] |
| ap_p560_skip | 857.1 | 20.2 | 40.7 | 45.6 | 6.4 | 22.6 | 36.0 | 172.1 | 156.4% [154.8, 158.0] | 78.5% [76.9, 80.3] |
| ap_p560_nocache | 857.1 | 20.2 | 41.6 | 67.4 | 6.5 | 23.1 | 90.8 | 249.7 | 226.9% [222.8, 230.5] | 113.9% [112.9, 114.9] |

First-token / band checks: ap_p280_nocache_vs_ap_p280 [60, 60]; ap_p280_skip_vs_ap_p280 [60, 60]; ts_p280_s29_vs_ts_p280 [60, 60]; ap_p280_band_eq_ts_p280 [42, 60]; ap_p560_nocache_vs_ap_p560 [60, 60]; ap_p560_skip_vs_ap_p560 [60, 60]; ts_p560_s29_vs_ts_p560 [60, 60]; ap_p560_band_eq_ts_p560 [41, 60]; stock280_plain_vs_fast [60, 60]; stock560_plain_vs_fast [59, 60]; stock1120_plain_vs_fast [57, 60]

LLM stage vs prompt tokens (fast stock path): Stock-280: 296 tokens, 33.9 ms; Stock-560: 565 tokens, 48.6 ms; Stock-1120: 1118 tokens, 81.1 ms; slope 57.6 ms per 1000 tokens, intercept 16.6 ms, 1120/280 ratio 2.40
LLM stage vs prompt tokens (plain stock path): Stock-280: 296 tokens, 44.9 ms; Stock-560: 565 tokens, 69.6 ms; Stock-1120: 1118 tokens, 123.0 ms; slope 95.1 ms per 1000 tokens, intercept 16.4 ms, 1120/280 ratio 2.74

## Timing, device b: NVIDIA RTX A4000 (code f6ff142)

InfographicVQA (60 pages; ms):

| Setting | prompt tokens | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-560 | % of Stock-1120 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock280 | 297.0 | 26.7 | 61.1 | 71.7 | – | – | – | 159.6 | 54.3% [53.2, 55.5] | 28.4% [27.6, 29.4] |
| stock560 | 568.9 | 45.2 | 127.3 | 121.4 | – | – | – | 293.9 | 100.0% [100.0, 100.0] | 52.3% [51.6, 53.2] |
| stock1120 | 1117.1 | 66.6 | 291.9 | 202.6 | – | – | – | 561.7 | 191.1% [188.1, 193.9] | 100.0% [100.0, 100.0] |
| stock280_plain | 297.0 | 25.8 | 61.6 | 98.2 | – | – | – | 186.1 | 63.3% [62.5, 64.2] | 33.1% [32.3, 34.0] |
| stock560_plain | 568.9 | 44.1 | 127.6 | 182.1 | – | – | – | 353.6 | 120.3% [119.2, 121.4] | 63.0% [62.2, 63.7] |
| stock1120_plain | 1117.1 | 66.8 | 292.6 | 316.8 | – | – | – | 676.3 | 230.1% [225.7, 234.0] | 120.4% [119.8, 121.0] |
| ts_p280_f25_a280 | 559.0 | 24.1 | 60.7 | 72.0 | 11.6 | 61.0 | 119.8 | 349.7 | 119.0% [117.9, 120.1] | 62.3% [61.3, 63.4] |
| ts_p280_f25_a280_s29 | 559.0 | 22.9 | 60.7 | 62.6 | 11.4 | 61.5 | 119.7 | 339.1 | 115.4% [114.2, 116.6] | 60.4% [59.4, 61.5] |
| ap_p280 | 584.2 | 23.0 | 61.4 | 97.4 | 10.8 | 62.1 | 101.1 | 356.2 | 121.2% [119.9, 122.5] | 63.4% [62.4, 64.5] |
| ap_p280_skip | 584.2 | 22.5 | 61.0 | 66.5 | 10.7 | 61.1 | 76.4 | 298.8 | 101.7% [100.6, 102.7] | 53.2% [52.2, 54.3] |
| ap_p280_nocache | 584.2 | 23.5 | 61.0 | 95.4 | 10.6 | 62.1 | 181.0 | 434.0 | 147.7% [146.0, 149.3] | 77.3% [76.5, 78.1] |
| ts_p560_f25_a560 | 830.9 | 36.8 | 127.3 | 121.8 | 12.1 | 60.6 | 157.9 | 516.9 | 175.9% [173.7, 177.9] | 92.0% [91.1, 93.0] |
| ts_p560_f25_a560_s29 | 830.9 | 38.9 | 127.2 | 111.8 | 13.0 | 60.9 | 158.2 | 510.3 | 173.6% [171.6, 175.5] | 90.9% [89.9, 91.8] |
| ap_p560 | 856.0 | 39.5 | 127.4 | 181.0 | 11.8 | 61.3 | 103.7 | 525.0 | 178.6% [176.3, 180.8] | 93.5% [92.5, 94.5] |
| ap_p560_skip | 856.0 | 39.4 | 127.3 | 114.5 | 12.6 | 60.8 | 78.1 | 432.9 | 147.3% [145.8, 148.7] | 77.1% [76.0, 78.2] |
| ap_p560_nocache | 856.0 | 38.9 | 127.4 | 178.8 | 11.3 | 61.3 | 245.0 | 663.0 | 225.6% [221.9, 228.9] | 118.0% [117.0, 119.0] |

First-token / band checks: ap_p280_nocache_vs_ap_p280 [60, 60]; ap_p280_skip_vs_ap_p280 [60, 60]; ts_p280_s29_vs_ts_p280 [60, 60]; ap_p280_band_eq_ts_p280 [34, 60]; ap_p560_nocache_vs_ap_p560 [58, 60]; ap_p560_skip_vs_ap_p560 [59, 60]; ts_p560_s29_vs_ts_p560 [60, 60]; ap_p560_band_eq_ts_p560 [31, 60]; stock280_plain_vs_fast [59, 60]; stock560_plain_vs_fast [60, 60]; stock1120_plain_vs_fast [60, 60]

DocVQA (60 pages; ms):

| Setting | prompt tokens | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-560 | % of Stock-1120 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock280 | 294.7 | 22.6 | 61.2 | 71.1 | – | – | – | 155.1 | 53.8% [52.7, 55.2] | 27.8% [26.9, 28.9] |
| stock560 | 561.5 | 41.3 | 126.6 | 120.4 | – | – | – | 288.2 | 100.0% [100.0, 100.0] | 51.6% [50.9, 52.4] |
| stock1120 | 1118.0 | 62.9 | 293.0 | 202.9 | – | – | – | 559.0 | 194.0% [191.0, 196.6] | 100.0% [100.0, 100.0] |
| stock280_plain | 294.7 | 21.0 | 62.1 | 97.3 | – | – | – | 180.8 | 62.7% [61.8, 63.8] | 32.3% [31.6, 33.4] |
| stock560_plain | 561.5 | 40.2 | 126.9 | 180.5 | – | – | – | 347.4 | 120.5% [119.7, 121.4] | 62.1% [61.5, 62.8] |
| stock1120_plain | 1118.0 | 61.4 | 293.9 | 317.1 | – | – | – | 672.6 | 233.4% [229.0, 237.0] | 120.3% [119.8, 120.8] |
| ts_p280_f25_a280 | 568.5 | 20.2 | 61.0 | 71.5 | 11.0 | 63.5 | 118.6 | 346.1 | 120.1% [118.4, 121.6] | 61.9% [60.6, 63.5] |
| ts_p280_f25_a280_s29 | 568.5 | 19.4 | 60.9 | 62.2 | 10.9 | 64.0 | 118.5 | 336.3 | 116.7% [114.9, 118.3] | 60.2% [58.8, 61.7] |
| ap_p280 | 590.4 | 19.5 | 61.7 | 96.8 | 10.1 | 64.6 | 100.4 | 353.1 | 122.5% [120.6, 124.2] | 63.2% [61.8, 64.6] |
| ap_p280_skip | 590.4 | 19.1 | 61.2 | 65.7 | 10.3 | 63.7 | 76.5 | 296.8 | 103.0% [101.3, 104.6] | 53.1% [51.8, 54.6] |
| ap_p280_nocache | 590.4 | 20.0 | 61.4 | 94.9 | 10.2 | 64.6 | 182.2 | 433.3 | 150.3% [148.9, 151.8] | 77.5% [76.4, 78.7] |
| ts_p560_f25_a560 | 835.2 | 34.8 | 126.5 | 121.0 | 12.2 | 63.1 | 158.0 | 515.9 | 179.0% [177.1, 180.6] | 92.3% [91.3, 93.4] |
| ts_p560_f25_a560_s29 | 835.2 | 36.1 | 126.5 | 110.8 | 11.4 | 63.5 | 158.3 | 507.0 | 175.9% [173.8, 177.8] | 90.7% [89.9, 91.5] |
| ap_p560 | 857.1 | 36.9 | 126.6 | 179.7 | 10.6 | 63.9 | 103.0 | 520.4 | 180.6% [177.8, 183.0] | 93.1% [92.1, 94.1] |
| ap_p560_skip | 857.1 | 35.8 | 126.4 | 113.4 | 10.2 | 63.4 | 78.0 | 428.1 | 148.5% [146.7, 150.2] | 76.6% [75.7, 77.4] |
| ap_p560_nocache | 857.1 | 37.1 | 126.5 | 177.6 | 10.9 | 63.8 | 244.9 | 661.3 | 229.4% [225.5, 232.8] | 118.3% [117.4, 119.2] |

First-token / band checks: ap_p280_nocache_vs_ap_p280 [60, 60]; ap_p280_skip_vs_ap_p280 [60, 60]; ts_p280_s29_vs_ts_p280 [60, 60]; ap_p280_band_eq_ts_p280 [42, 60]; ap_p560_nocache_vs_ap_p560 [60, 60]; ap_p560_skip_vs_ap_p560 [59, 60]; ts_p560_s29_vs_ts_p560 [60, 60]; ap_p560_band_eq_ts_p560 [45, 60]; stock280_plain_vs_fast [60, 60]; stock560_plain_vs_fast [60, 60]; stock1120_plain_vs_fast [59, 60]

LLM stage vs prompt tokens (fast stock path): Stock-280: 296 tokens, 71.4 ms; Stock-560: 565 tokens, 120.9 ms; Stock-1120: 1118 tokens, 202.8 ms; slope 158.1 ms per 1000 tokens, intercept 27.5 ms, 1120/280 ratio 2.84
LLM stage vs prompt tokens (plain stock path): Stock-280: 296 tokens, 97.7 ms; Stock-560: 565 tokens, 181.3 ms; Stock-1120: 1118 tokens, 317.0 ms; slope 263.6 ms per 1000 tokens, intercept 24.8 ms, 1120/280 ratio 3.24

