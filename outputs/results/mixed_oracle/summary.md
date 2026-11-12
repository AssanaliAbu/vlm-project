Mixed-token oracle test: located subset only (extractive answers OCR could find).

## DocVQA (n=250)

| Setting | ANLS | vs coarse (paired, 95% CI) | Gap recovered | Image tokens | ViT patches | Est. TTFT ms |
|---|---|---|---|---|---|---|
| coarse | 0.667 | +0.000 [+0.000, +0.000] |  | 129 | 1160 | 105 |
| fine_all | 0.824 | +0.157 [+0.111, +0.209] |  | 516 | 5801 | 222 |
| inplace_box | 0.749 | +0.082 [+0.031, +0.135] | 52% | 182 | 1801 | 220 |
| append_box | 0.794 | +0.127 [+0.079, +0.174] | 81% | 200 | 1801 | 221 |
| only_box | 0.678 | +0.011 [-0.053, +0.072] | 7% | 71 | 1801 | 219 |
| sparse_append_box | 0.771 | +0.104 [+0.056, +0.156] | 66% | 200 | 1801 | 125 |
| crop_box | 0.848 | +0.181 [+0.134, +0.230] | 115% | 257 | 2310 | 141 |
| append_shift_box | 0.656 | -0.011 [-0.050, +0.025] | -7% | 200 | 1801 | 221 |
| append_qk_box | 0.645 | -0.022 [-0.067, +0.024] | -14% | 200 | 1801 | 221 |
| inplace_row | 0.841 | +0.174 [+0.123, +0.224] | 111% | 246 | 2560 | 223 |
| append_row | 0.849 | +0.182 [+0.135, +0.231] | 116% | 284 | 2560 | 227 |
| only_row | 0.817 | +0.150 [+0.099, +0.203] | 96% | 156 | 2560 | 220 |
| sparse_append_row | 0.857 | +0.190 [+0.143, +0.240] | 121% | 284 | 2560 | 148 |
| crop_row | 0.835 | +0.168 [+0.121, +0.218] | 107% | 254 | 2290 | 141 |
| append_shift_row | 0.659 | -0.008 [-0.043, +0.024] | -5% | 284 | 2560 | 227 |
| append_qk_row | 0.656 | -0.012 [-0.060, +0.038] | -7% | 284 | 2560 | 227 |
| stock-140 (stored, same questions) | 0.668 | | | | | |
| stock-280 (stored, same questions) | 0.778 | | | | | |
| stock-560 (stored, same questions) | 0.826 | | | | | |

Decision-rule comparisons (paired, 95% CI):
- append_box − append_shift_box: +0.137 [+0.093, +0.186]
- inplace_box − append_shift_box: +0.093 [+0.043, +0.146]
- sparse_append_box − append_box: -0.022 [-0.058, +0.013]
- append_qk_box − append_shift_box: -0.011 [-0.055, +0.037]
- crop_box − append_box: +0.054 [+0.020, +0.090]
- only_box − append_box: -0.115 [-0.170, -0.063]
- append_box − fine_all: -0.030 [-0.072, +0.009]
- append_row − append_shift_row: +0.190 [+0.145, +0.242]
- inplace_row − append_shift_row: +0.182 [+0.133, +0.232]
- sparse_append_row − append_row: +0.008 [-0.020, +0.038]
- append_qk_row − append_shift_row: -0.003 [-0.046, +0.041]
- crop_row − append_row: -0.015 [-0.046, +0.019]
- only_row − append_row: -0.032 [-0.073, +0.010]
- append_row − fine_all: +0.025 [-0.013, +0.062]

Cells selected (of 130 median): box median 15, row median 36.
- auroc_qk_centered_max_vs_box: mean 0.542, median 0.548, above 0.5 on 67% of questions (0.5 = chance)
- auroc_qk_raw_max_vs_box: mean 0.536, median 0.551, above 0.5 on 61% of questions (0.5 = chance)
- auroc_qk_centered_mean_vs_box: mean 0.524, median 0.540, above 0.5 on 62% of questions (0.5 = chance)

## InfographicVQA (n=236)

| Setting | ANLS | vs coarse (paired, 95% CI) | Gap recovered | Image tokens | ViT patches | Est. TTFT ms |
|---|---|---|---|---|---|---|
| coarse | 0.437 | +0.000 [+0.000, +0.000] |  | 126 | 1132 | 104 |
| fine_all | 0.601 | +0.164 [+0.104, +0.229] |  | 503 | 5661 | 217 |
| inplace_box | 0.591 | +0.155 [+0.100, +0.208] | 94% | 170 | 1658 | 219 |
| append_box | 0.599 | +0.162 [+0.109, +0.220] | 99% | 184 | 1658 | 220 |
| only_box | 0.518 | +0.081 [+0.017, +0.146] | 49% | 58 | 1658 | 218 |
| sparse_append_box | 0.586 | +0.149 [+0.100, +0.203] | 91% | 184 | 1658 | 121 |
| crop_box | 0.662 | +0.225 [+0.164, +0.286] | 137% | 253 | 2278 | 140 |
| append_shift_box | 0.423 | -0.014 [-0.051, +0.023] | -9% | 184 | 1658 | 220 |
| append_qk_box | 0.451 | +0.014 [-0.026, +0.054] | 9% | 184 | 1658 | 220 |
| inplace_row | 0.603 | +0.166 [+0.109, +0.223] | 101% | 220 | 2268 | 222 |
| append_row | 0.608 | +0.172 [+0.115, +0.230] | 104% | 252 | 2268 | 224 |
| only_row | 0.545 | +0.109 [+0.042, +0.171] | 66% | 126 | 2268 | 219 |
| sparse_append_row | 0.608 | +0.171 [+0.116, +0.227] | 104% | 252 | 2268 | 139 |
| crop_row | 0.646 | +0.209 [+0.152, +0.267] | 127% | 253 | 2276 | 140 |
| append_shift_row | 0.397 | -0.039 [-0.085, +0.005] | -24% | 252 | 2268 | 224 |
| append_qk_row | 0.471 | +0.034 [-0.009, +0.078] | 21% | 252 | 2268 | 224 |
| stock-140 (stored, same questions) | 0.422 | | | | | |
| stock-280 (stored, same questions) | 0.530 | | | | | |
| stock-560 (stored, same questions) | 0.610 | | | | | |

Decision-rule comparisons (paired, 95% CI):
- append_box − append_shift_box: +0.176 [+0.121, +0.234]
- inplace_box − append_shift_box: +0.169 [+0.112, +0.228]
- sparse_append_box − append_box: -0.013 [-0.052, +0.025]
- append_qk_box − append_shift_box: +0.028 [-0.011, +0.069]
- crop_box − append_box: +0.063 [+0.013, +0.117]
- only_box − append_box: -0.081 [-0.131, -0.033]
- append_box − fine_all: -0.002 [-0.058, +0.051]
- append_row − append_shift_row: +0.211 [+0.155, +0.269]
- inplace_row − append_shift_row: +0.205 [+0.153, +0.259]
- sparse_append_row − append_row: -0.001 [-0.035, +0.033]
- append_qk_row − append_shift_row: +0.073 [+0.026, +0.121]
- crop_row − append_row: +0.037 [-0.014, +0.086]
- only_row − append_row: -0.063 [-0.112, -0.020]
- append_row − fine_all: +0.007 [-0.042, +0.055]

Cells selected (of 126 median): box median 12, row median 28.
- auroc_qk_centered_max_vs_box: mean 0.545, median 0.539, above 0.5 on 64% of questions (0.5 = chance)
- auroc_qk_raw_max_vs_box: mean 0.544, median 0.537, above 0.5 on 66% of questions (0.5 = chance)
- auroc_qk_centered_mean_vs_box: mean 0.520, median 0.523, above 0.5 on 57% of questions (0.5 = chance)

