# Confidence-gated self-zoom: summary

Gate signal **neg_entropy** (zoom iff signal < T), thresholds from calibration: B=280: T_a -0.625425, T_b -0.145276; B=560: T_a -1.04163, T_b -0.429913

Paired bootstrap over questions (2000 resamples, 95% CI); time = PIL image -> first token of the final answer, mean over pages of the median of reps; % of Stock-1120 with a page bootstrap CI.

## Verdicts (rule fixed before results)

- page 280, T_a: **NO** — InfographicVQA: acc n, time y, beats random (CI) y, above stock line n (CI n); DocVQA: acc n, time y, beats random (CI) y, above stock line n (CI n)
- page 280, T_b: **NO** — InfographicVQA: acc n, time n, beats random (CI) y, above stock line n (CI n); DocVQA: acc n, time y, beats random (CI) y, above stock line y (CI n)
- page 560, T_a: **PARTIAL** — InfographicVQA: acc n, time n, beats random (CI) n, above stock line n (CI n); DocVQA: acc y, time y, beats random (CI) y, above stock line y (CI y)
- page 560, T_b: **PARTIAL** — InfographicVQA: acc n, time n, beats random (CI) y, above stock line n (CI n); DocVQA: acc y, time y, beats random (CI) y, above stock line y (CI y)

## InfographicVQA (n = 500)

Rows: stock280 0.473; ts_p280_f25_a280 0.605; ts_p280_2b_a280 0.600; stock560 0.557; ts_p560_f25_a560 0.619; ts_p560_2b_a560 0.632; stock1120 0.617

| Op. point | zoom rate | ANLS | − Stock-1120 | − Stock-560 | − always first look | − always zoom | − random gate (same rate) | − stock line (w1120) | time % of Stock-1120 |
|---|---|---|---|---|---|---|---|---|---|
| p280 T_a | 0.500 | 0.577 | -0.039 [-0.074, -0.005] | +0.020 [-0.013, +0.053] | +0.104 [+0.074, +0.136] | -0.028 [-0.048, -0.008] | +0.038 [+0.020, +0.058] | -0.004 [-0.034, +0.025] (0.40; raw 0.40) | 79.9% [73.4, 86.4] |
| p280 T_b | 0.712 | 0.591 | -0.026 [-0.059, +0.008] | +0.033 [-0.001, +0.067] | +0.118 [+0.085, +0.151] | -0.014 [-0.028, -0.001] | +0.024 [+0.010, +0.037] | -0.006 [-0.038, +0.024] (0.67; raw 0.67) | 88.9% [82.9, 94.6] |
| p560 T_a | 0.298 | 0.591 | -0.026 [-0.056, +0.003] | +0.033 [+0.014, +0.054] | +0.033 [+0.014, +0.054] | -0.028 [-0.050, -0.006] | +0.015 [-0.001, +0.031] | -0.004 [-0.027, +0.018] (0.64; raw 0.64) | 87.7% [81.2, 94.3] |
| p560 T_b | 0.474 | 0.605 | -0.011 [-0.040, +0.017] | +0.048 [+0.022, +0.074] | +0.048 [+0.022, +0.074] | -0.013 [-0.030, +0.003] | +0.019 [+0.003, +0.035] | -0.001 [-0.027, +0.024] (0.83; raw 0.83) | 94.2% [88.0, 100.6] |

Always zoom − Stock-1120: p280 -0.012 [-0.045, +0.021]; p560 +0.002 [-0.026, +0.029]. Always first look − Stock-1120: p280 -0.144 [-0.182, -0.106]; p560 -0.059 [-0.090, -0.029]

AUROC on test (low confidence → first-look ANLS < 0.5): maxp/280 0.802; margin/280 0.795; neg_entropy/280 0.803; maxp/560 0.817; margin/560 0.812; neg_entropy/560 0.820

Accuracy vs zoom rate, page 280 (neg_entropy, test-quantile thresholds, reported only): 0.0: 0.473, 0.1: 0.494, 0.2: 0.517, 0.3: 0.535, 0.4: 0.560, 0.5: 0.577, 0.6: 0.582, 0.7: 0.590, 0.8: 0.604, 0.9: 0.606, 1.0: 0.605
Accuracy vs zoom rate, page 560 (neg_entropy, test-quantile thresholds, reported only): 0.0: 0.557, 0.1: 0.567, 0.2: 0.583, 0.3: 0.591, 0.4: 0.601, 0.5: 0.604, 0.6: 0.618, 0.7: 0.621, 0.8: 0.619, 0.9: 0.621, 1.0: 0.619

Two-band rows (accuracy only): p280 0.600, − one band -0.005 [-0.028, +0.018], − Stock-1120 -0.016 [-0.050, +0.017]; p560 0.632, − one band +0.013 [-0.007, +0.035], − Stock-1120 +0.015 [-0.014, +0.043]

Differences to the stored twoscale2 rows: stock280: 33 preds differ, ΔANLS +0.0033; stock560: 24 preds differ, ΔANLS +0.0013; ts_p280_f25_a280: 8 preds differ, ΔANLS -0.0004, band start differs 0; ts_p560_f25_a560: 14 preds differ, ΔANLS -0.0068, band start differs 0
Fast-pass argmax == generated first token: p280 491/500; p560 497/500

Measured time, InfographicVQA (60 pages; ms, mean over pages of the median):

| Setting | zoom rate (timed pages) | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-1120 [CI] |
|---|---|---|---|---|---|---|---|---|---|
| stock280 | – | 19.7 | 29.9 | 66.1 | – | – | – | 115.8 | 53.6% [52.3, 55.2] |
| stock560 | – | 36.7 | 35.7 | 70.6 | – | – | – | 143.0 | 66.3% [64.7, 68.0] |
| stock1120 | – | 56.0 | 89.9 | 70.1 | – | – | – | 215.8 | 100.0% [100.0, 100.0] |
| fl280_plain | – | 19.5 | 29.7 | 65.9 | – | – | – | 115.2 | 53.4% [52.0, 55.0] |
| pol280_never | 0.000 | 19.1 | 29.8 | 66.6 | 0.0 | 0.0 | 0.0 | 115.5 | 53.5% [52.2, 55.1] |
| pol280_always | 1.000 | 19.3 | 29.7 | 66.5 | 9.4 | 29.6 | 69.6 | 224.0 | 103.8% [102.4, 105.3] |
| pol280_a | 0.533 | 18.6 | 29.7 | 66.3 | 4.9 | 15.7 | 37.0 | 172.3 | 79.9% [73.4, 86.4] |
| pol280_b | 0.717 | 18.4 | 29.7 | 66.2 | 6.3 | 21.2 | 49.7 | 191.7 | 88.9% [82.9, 94.6] |
| pol280_always_kv | 1.000 | 19.1 | 29.7 | 68.9 | 9.2 | 29.7 | 72.2 | 228.8 | 106.0% [104.5, 107.5] |
| pol280_a_kv | 0.533 | 18.8 | 29.7 | 68.9 | 4.9 | 15.8 | 38.5 | 176.5 | 81.8% [75.2, 88.4] |
| pol280_b_kv | 0.717 | 18.7 | 29.7 | 69.0 | 6.4 | 21.3 | 51.9 | 197.1 | 91.3% [85.1, 97.3] |
| fl560_plain | – | 35.2 | 35.4 | 70.7 | – | – | – | 141.3 | 65.5% [64.0, 67.2] |
| pol560_never | 0.000 | 35.5 | 35.4 | 71.1 | 0.0 | 0.0 | 0.0 | 142.2 | 65.9% [64.4, 67.4] |
| pol560_always | 1.000 | 33.1 | 35.4 | 71.1 | 11.7 | 29.7 | 69.7 | 250.9 | 116.3% [114.8, 117.8] |
| pol560_a | 0.433 | 34.1 | 35.4 | 71.0 | 5.6 | 12.9 | 30.4 | 189.3 | 87.7% [81.2, 94.3] |
| pol560_b | 0.567 | 33.6 | 35.4 | 70.9 | 6.9 | 16.8 | 39.4 | 203.2 | 94.2% [88.0, 100.6] |

First-token checks: fl280_plain_vs_stock280 60; pol280_never_vs_fl280_plain 60; pol280_always_kv_vs_nokv_zoomed [0, 60]; pol280_a_kv_vs_nokv_zoomed [0, 32]; pol280_b_kv_vs_nokv_zoomed [0, 43]; fl560_plain_vs_stock560 60; pol560_never_vs_fl560_plain 60

## DocVQA (n = 500)

Rows: stock280 0.802; ts_p280_f25_a280 0.873; ts_p280_2b_a280 0.883; stock560 0.857; ts_p560_f25_a560 0.890; ts_p560_2b_a560 0.892; stock1120 0.874

| Op. point | zoom rate | ANLS | − Stock-1120 | − Stock-560 | − always first look | − always zoom | − random gate (same rate) | − stock line (w1120) | time % of Stock-1120 |
|---|---|---|---|---|---|---|---|---|---|
| p280 T_a | 0.220 | 0.849 | -0.025 [-0.045, -0.006] | -0.008 [-0.030, +0.014] | +0.047 [+0.028, +0.068] | -0.024 [-0.040, -0.010] | +0.031 [+0.016, +0.047] | -0.008 [-0.030, +0.014] (0.00; raw -0.09) | 64.4% [59.5, 70.0] |
| p280 T_b | 0.436 | 0.861 | -0.013 [-0.032, +0.006] | +0.004 [-0.018, +0.025] | +0.059 [+0.035, +0.083] | -0.012 [-0.023, -0.004] | +0.028 [+0.014, +0.042] | +0.002 [-0.019, +0.022] (0.12; raw 0.12) | 71.2% [65.3, 77.4] |
| p560 T_a | 0.060 | 0.877 | +0.003 [-0.013, +0.018] | +0.020 [+0.009, +0.033] | +0.020 [+0.009, +0.033] | -0.013 [-0.030, +0.004] | +0.018 [+0.008, +0.030] | +0.019 [+0.008, +0.031] (0.07; raw 0.07) | 69.6% [66.7, 73.0] |
| p560 T_b | 0.240 | 0.888 | +0.014 [-0.001, +0.029] | +0.031 [+0.014, +0.050] | +0.031 [+0.014, +0.050] | -0.002 [-0.012, +0.009] | +0.023 [+0.010, +0.038] | +0.024 [+0.010, +0.039] (0.39; raw 0.39) | 80.0% [74.6, 86.0] |

Always zoom − Stock-1120: p280 -0.001 [-0.020, +0.017]; p560 +0.016 [-0.002, +0.033]. Always first look − Stock-1120: p280 -0.072 [-0.096, -0.049]; p560 -0.017 [-0.032, -0.003]

AUROC on test (low confidence → first-look ANLS < 0.5): maxp/280 0.814; margin/280 0.807; neg_entropy/280 0.822; maxp/560 0.835; margin/560 0.826; neg_entropy/560 0.845

Accuracy vs zoom rate, page 280 (neg_entropy, test-quantile thresholds, reported only): 0.0: 0.802, 0.1: 0.837, 0.2: 0.849, 0.3: 0.849, 0.4: 0.858, 0.5: 0.863, 0.6: 0.865, 0.7: 0.870, 0.8: 0.873, 0.9: 0.873, 1.0: 0.873
Accuracy vs zoom rate, page 560 (neg_entropy, test-quantile thresholds, reported only): 0.0: 0.857, 0.1: 0.884, 0.2: 0.888, 0.3: 0.886, 0.4: 0.887, 0.5: 0.888, 0.6: 0.888, 0.7: 0.890, 0.8: 0.890, 0.9: 0.890, 1.0: 0.890

Two-band rows (accuracy only): p280 0.883, − one band +0.010 [-0.002, +0.023], − Stock-1120 +0.009 [-0.008, +0.026]; p560 0.892, − one band +0.002 [-0.012, +0.015], − Stock-1120 +0.018 [+0.002, +0.034]

Differences to the stored twoscale2 rows: stock280: 4 preds differ, ΔANLS +0.0016; stock560: 9 preds differ, ΔANLS -0.0008; ts_p280_f25_a280: 5 preds differ, ΔANLS +0.0006, band start differs 0; ts_p560_f25_a560: 2 preds differ, ΔANLS -0.0013, band start differs 0
Fast-pass argmax == generated first token: p280 500/500; p560 497/500

Measured time, DocVQA (60 pages; ms, mean over pages of the median):

| Setting | zoom rate (timed pages) | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-1120 [CI] |
|---|---|---|---|---|---|---|---|---|---|
| stock280 | – | 18.5 | 29.9 | 66.1 | – | – | – | 114.6 | 55.5% [54.1, 57.1] |
| stock560 | – | 33.5 | 35.4 | 70.3 | – | – | – | 139.2 | 67.4% [65.9, 68.9] |
| stock1120 | – | 46.4 | 90.4 | 69.7 | – | – | – | 206.6 | 100.0% [100.0, 100.0] |
| fl280_plain | – | 17.6 | 29.7 | 65.9 | – | – | – | 113.2 | 54.8% [53.4, 56.5] |
| pol280_never | 0.000 | 17.5 | 29.7 | 66.5 | 0.0 | 0.0 | 0.0 | 113.7 | 55.1% [53.7, 56.7] |
| pol280_always | 1.000 | 17.3 | 29.7 | 66.5 | 10.1 | 29.5 | 68.9 | 222.1 | 107.5% [106.1, 109.0] |
| pol280_a | 0.183 | 17.3 | 29.7 | 66.5 | 1.4 | 5.4 | 12.6 | 133.0 | 64.4% [59.5, 70.0] |
| pol280_b | 0.317 | 17.4 | 29.7 | 66.4 | 2.4 | 9.4 | 21.7 | 147.0 | 71.2% [65.3, 77.4] |
| pol280_always_kv | 1.000 | 17.5 | 29.7 | 68.8 | 10.2 | 29.6 | 72.0 | 227.8 | 110.3% [108.9, 111.8] |
| pol280_a_kv | 0.183 | 17.6 | 29.7 | 68.9 | 1.4 | 5.5 | 13.3 | 136.4 | 66.0% [60.8, 71.9] |
| pol280_b_kv | 0.317 | 17.5 | 29.8 | 69.0 | 2.4 | 9.4 | 22.9 | 151.0 | 73.1% [67.0, 79.6] |
| fl560_plain | – | 32.6 | 35.0 | 70.4 | – | – | – | 138.0 | 66.8% [65.3, 68.4] |
| pol560_never | 0.000 | 32.6 | 35.1 | 70.8 | 0.0 | 0.0 | 0.0 | 138.4 | 67.0% [65.5, 68.6] |
| pol560_always | 1.000 | 32.4 | 35.1 | 70.8 | 11.1 | 29.6 | 69.5 | 248.6 | 120.3% [118.9, 121.9] |
| pol560_a | 0.050 | 32.5 | 35.1 | 70.8 | 0.5 | 1.5 | 3.5 | 143.9 | 69.6% [66.7, 73.0] |
| pol560_b | 0.250 | 32.6 | 35.1 | 70.7 | 2.0 | 7.4 | 17.4 | 165.3 | 80.0% [74.6, 86.0] |

First-token checks: fl280_plain_vs_stock280 60; pol280_never_vs_fl280_plain 60; pol280_always_kv_vs_nokv_zoomed [1, 60]; pol280_a_kv_vs_nokv_zoomed [0, 11]; pol280_b_kv_vs_nokv_zoomed [0, 19]; fl560_plain_vs_stock560 60; pol560_never_vs_fl560_plain 60

## AUROC (low confidence → first-look ANLS < 0.5)

Calibration: maxp pooled 0.818; margin pooled 0.807; neg_entropy pooled 0.830
Test: maxp pooled 0.836; margin pooled 0.827; neg_entropy pooled 0.846

