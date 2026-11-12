Attention-selector test: located subset only; the oracle rows are the answer's rows +/- 1.

Calibration (first half of DocVQA, n=125): row AUROC by candidate (raw = attention at the last question token; rel = divided by the pre-question attention): {'raw:best1': 0.776, 'raw:best3': 0.739, 'raw:best5': 0.713, 'raw:all': 0.583, 'rel:best1': 0.809, 'rel:best3': 0.794, 'rel:best5': 0.803, 'rel:all': 0.701}; chosen: rel:best1 = layers [29] of 42.

Best layers on calibration (layer: raw / relative / at last prompt token): 29: 0.776 / 0.809 / 0.868, 41: 0.726 / 0.765 / 0.847, 35: 0.705 / 0.764 / 0.858, 23: 0.672 / 0.705 / 0.835, 38: 0.647 / 0.688 / 0.769, 17: 0.643 / 0.718 / 0.575, 39: 0.639 / 0.688 / 0.801, 26: 0.612 / 0.730 / 0.761

## DocVQA, split test (n=125)

Localization: row AUROC of the chosen attention 0.826 (median 0.900; 0.5 = chance); top-K recall 0.67; share of the oracle rows inside the attention band 0.79 vs random band 0.36; rows per page 13, oracle rows 3.

| Setting | ANLS | vs coarse (paired, 95% CI) | Share of the oracle gain | Image tokens | Rows sharpened | Est. TTFT ms |
|---|---|---|---|---|---|---|
| coarse | 0.621 | +0.000 [+0.000, +0.000] |  | 129 | 0.0 | 105 |
| before_row_oracle | 0.829 | +0.209 [+0.136, +0.286] | 168% | 296 | 3.8 | 151 |
| after_row_oracle | 0.745 | +0.124 [+0.066, +0.189] | 100% | 296 | 3.8 | 151 |
| after_row_shift | 0.652 | +0.032 [-0.012, +0.080] | 25% | 296 | 3.8 | 151 |
| after_attn_topK | 0.721 | +0.100 [+0.045, +0.161] | 80% | 296 | 3.8 | 151 |
| after_attn_top3 | 0.705 | +0.085 [+0.030, +0.145] | 68% | 260 | 3.0 | 142 |
| after_attn_band3 | 0.702 | +0.081 [+0.026, +0.145] | 65% | 260 | 3.0 | 142 |
| before_attn_band3 | 0.758 | +0.138 [+0.070, +0.210] | 111% | 260 | 3.0 | 142 |
| after_random_band3 | 0.617 | -0.003 [-0.062, +0.054] | -3% | 260 | 3.0 | 142 |
| after_attn_mass50 | 0.678 | +0.057 [+0.009, +0.111] | 46% | 244 | 2.7 | 137 |

Paired comparisons (95% CI):
- after_row_oracle − before_row_oracle: -0.084 [-0.147, -0.023]
- after_attn_band3 − after_random_band3: +0.084 [+0.022, +0.153]
- after_attn_top3 − after_random_band3: +0.088 [+0.025, +0.158]
- after_attn_topK − after_row_shift: +0.068 [+0.018, +0.123]
- after_attn_band3 − before_attn_band3: -0.056 [-0.107, -0.008]
- after_attn_band3 − after_row_oracle: -0.043 [-0.085, -0.006]
- after_attn_mass50 − after_attn_band3: -0.024 [-0.060, +0.009]

## InfographicVQA, split test (n=236)

Localization: row AUROC of the chosen attention 0.658 (median 0.710; 0.5 = chance); top-K recall 0.42; share of the oracle rows inside the attention band 0.53 vs random band 0.28; rows per page 17, oracle rows 3.

| Setting | ANLS | vs coarse (paired, 95% CI) | Share of the oracle gain | Image tokens | Rows sharpened | Est. TTFT ms |
|---|---|---|---|---|---|---|
| coarse | 0.428 | +0.000 [+0.000, +0.000] |  | 126 | 0.0 | 104 |
| before_row_oracle | 0.612 | +0.184 [+0.130, +0.241] | 159% | 252 | 3.9 | 139 |
| after_row_oracle | 0.544 | +0.116 [+0.068, +0.171] | 100% | 252 | 3.9 | 139 |
| after_row_shift | 0.396 | -0.032 [-0.073, +0.005] | -28% | 252 | 3.9 | 139 |
| after_attn_topK | 0.462 | +0.034 [-0.006, +0.075] | 29% | 252 | 3.9 | 139 |
| after_attn_top3 | 0.461 | +0.033 [-0.007, +0.073] | 28% | 227 | 3.0 | 133 |
| after_attn_band3 | 0.455 | +0.027 [-0.019, +0.076] | 23% | 227 | 3.0 | 133 |
| before_attn_band3 | 0.518 | +0.091 [+0.046, +0.138] | 78% | 227 | 3.0 | 133 |
| after_random_band3 | 0.448 | +0.020 [-0.018, +0.062] | 17% | 227 | 3.0 | 133 |
| after_attn_mass50 | 0.456 | +0.028 [-0.014, +0.072] | 25% | 236 | 3.5 | 135 |

Paired comparisons (95% CI):
- after_row_oracle − before_row_oracle: -0.068 [-0.120, -0.013]
- after_attn_band3 − after_random_band3: +0.007 [-0.036, +0.052]
- after_attn_top3 − after_random_band3: +0.013 [-0.030, +0.054]
- after_attn_topK − after_row_shift: +0.066 [+0.016, +0.115]
- after_attn_band3 − before_attn_band3: -0.064 [-0.112, -0.019]
- after_attn_band3 − after_row_oracle: -0.089 [-0.132, -0.044]
- after_attn_mass50 − after_attn_band3: +0.001 [-0.037, +0.042]

## pooled, split test (n=361)

Localization: row AUROC of the chosen attention 0.716 (median 0.778; 0.5 = chance); top-K recall 0.51; share of the oracle rows inside the attention band 0.62 vs random band 0.31; rows per page 13, oracle rows 3.

| Setting | ANLS | vs coarse (paired, 95% CI) | Share of the oracle gain | Image tokens | Rows sharpened | Est. TTFT ms |
|---|---|---|---|---|---|---|
| coarse | 0.495 | +0.000 [+0.000, +0.000] |  | 127 | 0.0 | 104 |
| before_row_oracle | 0.687 | +0.193 [+0.147, +0.239] | 162% | 267 | 3.9 | 143 |
| after_row_oracle | 0.614 | +0.119 [+0.081, +0.158] | 100% | 267 | 3.9 | 143 |
| after_row_shift | 0.484 | -0.010 [-0.041, +0.018] | -9% | 267 | 3.9 | 143 |
| after_attn_topK | 0.552 | +0.057 [+0.025, +0.092] | 48% | 267 | 3.9 | 143 |
| after_attn_top3 | 0.545 | +0.051 [+0.017, +0.086] | 43% | 239 | 3.0 | 136 |
| after_attn_band3 | 0.540 | +0.046 [+0.008, +0.084] | 39% | 239 | 3.0 | 136 |
| before_attn_band3 | 0.601 | +0.107 [+0.068, +0.148] | 90% | 239 | 3.0 | 136 |
| after_random_band3 | 0.507 | +0.012 [-0.021, +0.045] | 10% | 239 | 3.0 | 136 |
| after_attn_mass50 | 0.533 | +0.038 [+0.005, +0.074] | 32% | 239 | 3.2 | 136 |

Paired comparisons (95% CI):
- after_row_oracle − before_row_oracle: -0.074 [-0.116, -0.033]
- after_attn_band3 − after_random_band3: +0.034 [-0.002, +0.072]
- after_attn_top3 − after_random_band3: +0.039 [+0.004, +0.074]
- after_attn_topK − after_row_shift: +0.067 [+0.033, +0.106]
- after_attn_band3 − before_attn_band3: -0.061 [-0.097, -0.026]
- after_attn_band3 − after_row_oracle: -0.073 [-0.105, -0.041]
- after_attn_mass50 − after_attn_band3: -0.007 [-0.037, +0.022]

## DocVQA, split calib (n=125)

Localization: row AUROC of the chosen attention 0.809 (median 0.900; 0.5 = chance); top-K recall 0.64; share of the oracle rows inside the attention band 0.75 vs random band 0.28; rows per page 13, oracle rows 3.

| Setting | ANLS | vs coarse (paired, 95% CI) | Share of the oracle gain | Image tokens | Rows sharpened | Est. TTFT ms |
|---|---|---|---|---|---|---|
| coarse | 0.706 | +0.000 [+0.000, +0.000] |  | 128 | 0.0 | 105 |
| before_row_oracle | 0.869 | +0.164 [+0.097, +0.232] | 155% | 273 | 3.5 | 145 |
| after_row_oracle | 0.811 | +0.106 [+0.037, +0.176] | 100% | 273 | 3.5 | 145 |
| after_row_shift | 0.645 | -0.060 [-0.115, -0.008] | -57% | 273 | 3.5 | 145 |
| after_attn_topK | 0.814 | +0.108 [+0.045, +0.178] | 103% | 273 | 3.5 | 145 |
| after_attn_top3 | 0.794 | +0.088 [+0.018, +0.162] | 84% | 253 | 3.0 | 140 |
| after_attn_band3 | 0.765 | +0.060 [-0.017, +0.134] | 56% | 253 | 3.0 | 140 |
| before_attn_band3 | 0.818 | +0.112 [+0.051, +0.174] | 106% | 253 | 3.0 | 140 |
| after_random_band3 | 0.684 | -0.022 [-0.077, +0.033] | -21% | 253 | 3.0 | 140 |
| after_attn_mass50 | 0.817 | +0.111 [+0.050, +0.178] | 105% | 240 | 2.8 | 136 |

Paired comparisons (95% CI):
- after_row_oracle − before_row_oracle: -0.058 [-0.111, -0.009]
- after_attn_band3 − after_random_band3: +0.082 [+0.009, +0.152]
- after_attn_top3 − after_random_band3: +0.111 [+0.039, +0.184]
- after_attn_topK − after_row_shift: +0.169 [+0.105, +0.236]
- after_attn_band3 − before_attn_band3: -0.053 [-0.108, +0.000]
- after_attn_band3 − after_row_oracle: -0.046 [-0.102, +0.008]
- after_attn_mass50 − after_attn_band3: +0.052 [-0.006, +0.111]

Test split, row AUROC, raw, mean of all layers: 0.534
Test split, row AUROC, relative, mean of all layers: 0.625
Per-layer row AUROC on the test split (layer: raw at last question token / relative / last prompt token):
-  0: 0.492 / 0.501 / 0.476
-  1: 0.444 / 0.525 / 0.455
-  2: 0.429 / 0.495 / 0.469
-  3: 0.453 / 0.552 / 0.441
-  4: 0.429 / 0.455 / 0.445
-  5: 0.485 / 0.508 / 0.470
-  6: 0.441 / 0.481 / 0.440
-  7: 0.428 / 0.483 / 0.439
-  8: 0.440 / 0.546 / 0.442
-  9: 0.423 / 0.509 / 0.419
- 10: 0.438 / 0.521 / 0.443
- 11: 0.520 / 0.587 / 0.494
- 12: 0.464 / 0.554 / 0.431
- 13: 0.454 / 0.542 / 0.438
- 14: 0.453 / 0.537 / 0.471
- 15: 0.449 / 0.538 / 0.464
- 16: 0.466 / 0.550 / 0.469
- 17: 0.617 / 0.672 / 0.528
- 18: 0.504 / 0.607 / 0.482
- 19: 0.536 / 0.591 / 0.505
- 20: 0.501 / 0.570 / 0.487
- 21: 0.521 / 0.544 / 0.494
- 22: 0.508 / 0.571 / 0.479
- 23: 0.657 / 0.652 / 0.748
- 24: 0.458 / 0.521 / 0.577
- 25: 0.536 / 0.581 / 0.653
- 26: 0.546 / 0.616 / 0.671
- 27: 0.539 / 0.561 / 0.684
- 28: 0.563 / 0.617 / 0.679
- 29: 0.707 / 0.716 / 0.785
- 30: 0.537 / 0.588 / 0.680
- 31: 0.494 / 0.549 / 0.691
- 32: 0.531 / 0.592 / 0.700
- 33: 0.515 / 0.570 / 0.653
- 34: 0.555 / 0.591 / 0.693
- 35: 0.670 / 0.692 / 0.780
- 36: 0.512 / 0.579 / 0.671
- 37: 0.532 / 0.603 / 0.692
- 38: 0.587 / 0.631 / 0.697
- 39: 0.584 / 0.633 / 0.703
- 40: 0.544 / 0.599 / 0.657
- 41: 0.669 / 0.683 / 0.760
