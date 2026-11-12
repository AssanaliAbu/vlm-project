G2b: sharp rows before the question; located subset; oracle rows = the answer's rows +/- 1.

Calibration (n=125): last question token -> rel:best1 layers [29] {'raw:best1': 0.7759, 'raw:best3': 0.7394, 'raw:best5': 0.7134, 'rel:best1': 0.8086, 'rel:best3': 0.7941, 'rel:best5': 0.8031}; last prompt token -> gen:best1 layers [29] {'gen:best1': 0.8684, 'gen:best3': 0.8607, 'gen:best5': 0.8503, 'relgen:best1': 0.8665, 'relgen:best3': 0.8668, 'relgen:best5': 0.8576}

## DocVQA, split test (n=125)

Row AUROC: last question token 0.826, last prompt token 0.864 (0.5 = chance). Share of the oracle rows inside the band: random_band3 0.36, qend_band3 0.79, gen_band3 0.87, gen_top3 0.78, gen_mass50 0.89, gen_band5 0.91; rows per page 13.

| Setting | ANLS | vs coarse (paired, 95% CI) | Share of the oracle gain | Image tokens | Rows | Est. TTFT ms |
|---|---|---|---|---|---|---|
| coarse | 0.621 | +0.000 [+0.000, +0.000] |  | 129 | 0.0 | 105 |
| before_row_oracle | 0.829 | +0.209 [+0.136, +0.286] | 100% | 296 | 3.8 | 151 |
| before_random_band3 | 0.673 | +0.053 [-0.005, +0.116] | 25% | 260 | 3.0 | 142 |
| before_qend_band3 | 0.758 | +0.138 [+0.070, +0.210] | 66% | 260 | 3.0 | 142 |
| before_gen_band3 | 0.780 | +0.160 [+0.089, +0.235] | 76% | 260 | 3.0 | 142 |
| before_gen_top3 | 0.790 | +0.169 [+0.099, +0.244] | 81% | 260 | 3.0 | 142 |
| before_gen_mass50 | 0.702 | +0.081 [+0.025, +0.138] | 39% | 195 | 1.5 | 124 |
| before_gen_band5 | 0.813 | +0.192 [+0.122, +0.268] | 92% | 347 | 5.0 | 163 |
| repeatq_row_oracle | 0.778 | +0.158 [+0.094, +0.229] | 75% | 296 | 3.8 | 151 |
| repeatq_qend_band3 | 0.750 | +0.129 [+0.067, +0.201] | 62% | 260 | 3.0 | 142 |

Paired comparisons (95% CI):
- before_gen_band3 − before_random_band3: +0.107 [+0.036, +0.178]
- before_qend_band3 − before_random_band3: +0.085 [+0.006, +0.163]
- before_gen_band3 − before_qend_band3: +0.022 [-0.031, +0.079]
- before_gen_band3 − before_row_oracle: -0.049 [-0.097, -0.003]
- before_gen_top3 − before_gen_band3: +0.009 [-0.030, +0.051]
- before_gen_mass50 − before_gen_band3: -0.079 [-0.148, -0.014]
- before_gen_band5 − before_gen_band3: +0.033 [-0.011, +0.080]
- repeatq_row_oracle − before_row_oracle: -0.051 [-0.102, -0.004]
- repeatq_qend_band3 − before_qend_band3: -0.009 [-0.049, +0.030]

## InfographicVQA, split test (n=236)

Row AUROC: last question token 0.658, last prompt token 0.743 (0.5 = chance). Share of the oracle rows inside the band: random_band3 0.28, qend_band3 0.53, gen_band3 0.61, gen_top3 0.56, gen_mass50 0.62, gen_band5 0.69; rows per page 17.

| Setting | ANLS | vs coarse (paired, 95% CI) | Share of the oracle gain | Image tokens | Rows | Est. TTFT ms |
|---|---|---|---|---|---|---|
| coarse | 0.428 | +0.000 [+0.000, +0.000] |  | 126 | 0.0 | 104 |
| before_row_oracle | 0.612 | +0.184 [+0.130, +0.241] | 100% | 252 | 3.9 | 139 |
| before_random_band3 | 0.484 | +0.056 [+0.009, +0.106] | 31% | 227 | 3.0 | 133 |
| before_qend_band3 | 0.518 | +0.091 [+0.046, +0.138] | 49% | 227 | 3.0 | 133 |
| before_gen_band3 | 0.530 | +0.102 [+0.056, +0.149] | 55% | 227 | 3.0 | 133 |
| before_gen_top3 | 0.512 | +0.084 [+0.039, +0.131] | 46% | 227 | 3.0 | 133 |
| before_gen_mass50 | 0.500 | +0.072 [+0.031, +0.113] | 39% | 209 | 2.7 | 128 |
| before_gen_band5 | 0.528 | +0.100 [+0.051, +0.151] | 54% | 295 | 5.0 | 150 |
| repeatq_row_oracle | 0.614 | +0.186 [+0.132, +0.241] | 101% | 252 | 3.9 | 139 |
| repeatq_qend_band3 | 0.509 | +0.082 [+0.034, +0.133] | 44% | 227 | 3.0 | 133 |

Paired comparisons (95% CI):
- before_gen_band3 − before_random_band3: +0.046 [-0.010, +0.103]
- before_qend_band3 − before_random_band3: +0.034 [-0.021, +0.089]
- before_gen_band3 − before_qend_band3: +0.011 [-0.020, +0.043]
- before_gen_band3 − before_row_oracle: -0.082 [-0.126, -0.040]
- before_gen_top3 − before_gen_band3: -0.018 [-0.052, +0.017]
- before_gen_mass50 − before_gen_band3: -0.030 [-0.072, +0.010]
- before_gen_band5 − before_gen_band3: -0.002 [-0.044, +0.036]
- repeatq_row_oracle − before_row_oracle: +0.002 [-0.037, +0.045]
- repeatq_qend_band3 − before_qend_band3: -0.009 [-0.046, +0.028]

## pooled, split test (n=361)

Row AUROC: last question token 0.716, last prompt token 0.785 (0.5 = chance). Share of the oracle rows inside the band: random_band3 0.31, qend_band3 0.62, gen_band3 0.70, gen_top3 0.63, gen_mass50 0.71, gen_band5 0.76; rows per page 13.

| Setting | ANLS | vs coarse (paired, 95% CI) | Share of the oracle gain | Image tokens | Rows | Est. TTFT ms |
|---|---|---|---|---|---|---|
| coarse | 0.495 | +0.000 [+0.000, +0.000] |  | 127 | 0.0 | 104 |
| before_row_oracle | 0.687 | +0.193 [+0.147, +0.239] | 100% | 267 | 3.9 | 143 |
| before_random_band3 | 0.550 | +0.055 [+0.018, +0.090] | 29% | 239 | 3.0 | 136 |
| before_qend_band3 | 0.601 | +0.107 [+0.068, +0.148] | 56% | 239 | 3.0 | 136 |
| before_gen_band3 | 0.617 | +0.122 [+0.083, +0.164] | 63% | 239 | 3.0 | 136 |
| before_gen_top3 | 0.608 | +0.114 [+0.077, +0.157] | 59% | 239 | 3.0 | 136 |
| before_gen_mass50 | 0.569 | +0.075 [+0.041, +0.110] | 39% | 204 | 2.3 | 126 |
| before_gen_band5 | 0.627 | +0.132 [+0.091, +0.173] | 69% | 313 | 5.0 | 155 |
| repeatq_row_oracle | 0.671 | +0.176 [+0.134, +0.219] | 92% | 267 | 3.9 | 143 |
| repeatq_qend_band3 | 0.593 | +0.098 [+0.059, +0.138] | 51% | 239 | 3.0 | 136 |

Paired comparisons (95% CI):
- before_gen_band3 − before_random_band3: +0.067 [+0.024, +0.112]
- before_qend_band3 − before_random_band3: +0.052 [+0.008, +0.098]
- before_gen_band3 − before_qend_band3: +0.015 [-0.013, +0.045]
- before_gen_band3 − before_row_oracle: -0.071 [-0.103, -0.039]
- before_gen_top3 − before_gen_band3: -0.008 [-0.035, +0.018]
- before_gen_mass50 − before_gen_band3: -0.047 [-0.083, -0.013]
- before_gen_band5 − before_gen_band3: +0.010 [-0.020, +0.039]
- repeatq_row_oracle − before_row_oracle: -0.016 [-0.049, +0.015]
- repeatq_qend_band3 − before_qend_band3: -0.009 [-0.036, +0.017]

## DocVQA, split calib (n=125)

Row AUROC: last question token 0.809, last prompt token 0.868 (0.5 = chance). Share of the oracle rows inside the band: random_band3 0.28, qend_band3 0.75, gen_band3 0.85, gen_top3 0.76, gen_mass50 0.87, gen_band5 0.89; rows per page 13.

| Setting | ANLS | vs coarse (paired, 95% CI) | Share of the oracle gain | Image tokens | Rows | Est. TTFT ms |
|---|---|---|---|---|---|---|
| coarse | 0.706 | +0.000 [+0.000, +0.000] |  | 128 | 0.0 | 105 |
| before_row_oracle | 0.869 | +0.164 [+0.097, +0.232] | 100% | 273 | 3.5 | 145 |
| before_random_band3 | 0.713 | +0.007 [-0.057, +0.070] | 4% | 253 | 3.0 | 140 |
| before_qend_band3 | 0.818 | +0.112 [+0.051, +0.174] | 69% | 253 | 3.0 | 140 |
| before_gen_band3 | 0.844 | +0.139 [+0.076, +0.204] | 85% | 253 | 3.0 | 140 |
| before_gen_top3 | 0.812 | +0.106 [+0.037, +0.175] | 65% | 253 | 3.0 | 140 |
| before_gen_mass50 | 0.786 | +0.081 [+0.019, +0.144] | 49% | 192 | 1.6 | 123 |
| before_gen_band5 | 0.841 | +0.135 [+0.065, +0.205] | 83% | 336 | 5.0 | 160 |
| repeatq_row_oracle | 0.902 | +0.197 [+0.130, +0.267] | 120% | 273 | 3.5 | 145 |
| repeatq_qend_band3 | 0.827 | +0.122 [+0.055, +0.189] | 74% | 253 | 3.0 | 140 |

Paired comparisons (95% CI):
- before_gen_band3 − before_random_band3: +0.132 [+0.064, +0.198]
- before_qend_band3 − before_random_band3: +0.105 [+0.040, +0.171]
- before_gen_band3 − before_qend_band3: +0.027 [-0.014, +0.066]
- before_gen_band3 − before_row_oracle: -0.025 [-0.067, +0.016]
- before_gen_top3 − before_gen_band3: -0.032 [-0.080, +0.014]
- before_gen_mass50 − before_gen_band3: -0.058 [-0.111, -0.009]
- before_gen_band5 − before_gen_band3: -0.004 [-0.057, +0.048]
- repeatq_row_oracle − before_row_oracle: +0.033 [-0.001, +0.071]
- repeatq_qend_band3 − before_qend_band3: +0.009 [-0.034, +0.051]

