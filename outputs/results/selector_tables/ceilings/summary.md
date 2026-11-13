Ceilings and training-free baselines from the action tables. Oracle rows use the gold answers and are upper bounds; "best band" is a maximum over about ten tries and is inflated by lucky answers (see the spatially consistent row). Times come from the latency gate and exclude CPU preprocessing.

## DocVQA (n=3000; stock answers for 3000 of them; 10.3 candidate bands per question)

| Policy | ANLS [95% CI] | vs blurry page | vs Stock-280 (paired) | vs Stock-560 (paired) |
|---|---|---|---|---|
| blurry page (140 tokens) | 0.649 [0.633, 0.666] |  | -0.134 [-0.149, -0.120] | -0.201 [-0.216, -0.185] |
| stock-140 (stored run) | 0.651 [0.634, 0.668] |  |  |  |
| stock-280 (stored run) | 0.783 [0.768, 0.797] |  |  |  |
| stock-560 (stored run) | 0.850 [0.838, 0.862] |  |  |  |
| random band (mean over candidates) | 0.706 [0.693, 0.720] | +0.057 | -0.077 [-0.088, -0.066] | -0.144 [-0.154, -0.132] |
| top band (position prior) | 0.726 [0.710, 0.742] | +0.077 | -0.057 [-0.071, -0.044] | -0.124 [-0.138, -0.110] |
| attention band (training-free, F10) | 0.813 [0.800, 0.826] | +0.163 | +0.030 [+0.018, +0.043] | -0.037 [-0.049, -0.026] |
| band with the highest gold log-probability | 0.882 [0.871, 0.893] | +0.233 | +0.100 [+0.088, +0.112] | +0.032 [+0.022, +0.043] |
| best band, spatially consistent | 0.853 [0.841, 0.865] | +0.204 | +0.070 [+0.060, +0.082] | +0.003 [-0.007, +0.014] |
| best band (oracle where, always sharpen) | 0.906 [0.896, 0.915] | +0.256 | +0.123 [+0.112, +0.135] | +0.056 [+0.046, +0.066] |
| best of page and best band (oracle where + whether) | 0.907 | +0.257 | | |
| best of page and consistent best band | 0.859 | +0.210 | | |
| best of page and attention band (oracle whether only) | 0.834 | +0.185 | | |

Attention band against the blurry page: helps on 27.0% of questions, hurts on 3.6%, no change on 69.5%. Page already right (ANLS ≥ 0.5) on 68.5%; of the 946 it gets wrong, the attention band fixes 53.6%, some band fixes 75.1%, a spatially consistent band fixes 61.8%; among questions some band fixes, the median number of right bands is 3 of 10.3.
Position: the attention band starts in the top fifth of the page on 45.9% of questions.
Agreement: the page answer and the attention-band answer agree on 60.3% of questions; ANLS of the attention-band answer when they agree 0.876, when they differ 0.717 (page answer there: 0.306).

Training-free gate signals (AUROC; 0.5 = chance):

| Signal | sharpening helps (band > page) | page is wrong (ANLS < 0.5) |
|---|---|---|
| low first-token probability | 0.711 | 0.790 |
| low margin | 0.702 | 0.773 |
| high entropy | 0.719 | 0.808 |
| answers disagree (needs the second pass) | 0.913 | 0.786 |

Gate frontier, batch 1 (fast path): time per item Stock-140 97.4, Stock-280 115.4, Stock-560 188.3, two passes 175.9 ms. Stock line through 0.651 / 0.783 / 0.850.

| Gate | best margin over the stock line (ANLS) | at share sharpened | ANLS there | time there (ms) | margin when always sharpening |
|---|---|---|---|---|---|
| random | -0.001 | 0% | 0.649 | 97 | -0.026 |
| confidence (low first-token probability first) | -0.001 | 0% | 0.649 | 97 | -0.026 |
| entropy (high first) | -0.001 | 0% | 0.649 | 97 | -0.026 |
| oracle gate, attention band | +0.062 | 15% | 0.799 | 109 | +0.048 |
| oracle gate + best band (ceiling) | +0.114 | 36% | 0.907 | 126 | |
| oracle gate + consistent best band | +0.071 | 30% | 0.859 | 121 | |

Gate frontier, batch 8 (fast path, cache reuse): time per item Stock-140 36.0, Stock-280 72.5, Stock-560 168.2, two passes 66.7 ms. Stock line through 0.651 / 0.783 / 0.850.

| Gate | best margin over the stock line (ANLS) | at share sharpened | ANLS there | time there (ms) | margin when always sharpening |
|---|---|---|---|---|---|
| random | +0.051 | 100% | 0.813 | 67 | +0.051 |
| confidence (low first-token probability first) | +0.074 | 65% | 0.797 | 56 | +0.051 |
| entropy (high first) | +0.076 | 55% | 0.788 | 53 | +0.051 |
| oracle gate, attention band | +0.154 | 25% | 0.833 | 44 | +0.153 |
| oracle gate + best band (ceiling) | +0.216 | 36% | 0.907 | 47 | |
| oracle gate + consistent best band | +0.175 | 30% | 0.859 | 45 | |

## InfographicVQA (n=2801; stock answers for 2801 of them; 10.2 candidate bands per question)

| Policy | ANLS [95% CI] | vs blurry page | vs Stock-280 (paired) | vs Stock-560 (paired) |
|---|---|---|---|---|
| blurry page (140 tokens) | 0.353 [0.336, 0.370] |  | -0.115 [-0.129, -0.099] | -0.208 [-0.225, -0.192] |
| stock-140 (stored run) | 0.351 [0.335, 0.368] |  |  |  |
| stock-280 (stored run) | 0.467 [0.451, 0.485] |  |  |  |
| stock-560 (stored run) | 0.561 [0.544, 0.579] |  |  |  |
| random band (mean over candidates) | 0.387 [0.373, 0.401] | +0.034 | -0.081 [-0.094, -0.068] | -0.175 [-0.188, -0.160] |
| top band (position prior) | 0.368 [0.352, 0.386] | +0.016 | -0.099 [-0.115, -0.083] | -0.193 [-0.210, -0.176] |
| attention band (training-free, F10) | 0.488 [0.470, 0.506] | +0.135 | +0.020 [+0.005, +0.035] | -0.073 [-0.090, -0.057] |
| band with the highest gold log-probability | 0.609 [0.592, 0.628] | +0.257 | +0.142 [+0.125, +0.158] | +0.048 [+0.032, +0.064] |
| best band, spatially consistent | 0.518 [0.500, 0.535] | +0.165 | +0.050 [+0.036, +0.065] | -0.043 [-0.058, -0.027] |
| best band (oracle where, always sharpen) | 0.665 [0.649, 0.682] | +0.312 | +0.197 [+0.182, +0.212] | +0.104 [+0.088, +0.117] |
| best of page and best band (oracle where + whether) | 0.668 | +0.315 | | |
| best of page and consistent best band | 0.530 | +0.177 | | |
| best of page and attention band (oracle whether only) | 0.529 | +0.176 | | |

Attention band against the blurry page: helps on 22.5% of questions, hurts on 5.5%, no change on 72.0%. Page already right (ANLS ≥ 0.5) on 38.8%; of the 1714 it gets wrong, the attention band fixes 28.5%, some band fixes 51.5%, a spatially consistent band fixes 29.5%; among questions some band fixes, the median number of right bands is 2 of 10.2.
Position: the attention band starts in the top fifth of the page on 31.7% of questions.
Agreement: the page answer and the attention-band answer agree on 42.2% of questions; ANLS of the attention-band answer when they agree 0.616, when they differ 0.394 (page answer there: 0.161).

Training-free gate signals (AUROC; 0.5 = chance):

| Signal | sharpening helps (band > page) | page is wrong (ANLS < 0.5) |
|---|---|---|
| low first-token probability | 0.582 | 0.780 |
| low margin | 0.582 | 0.764 |
| high entropy | 0.586 | 0.786 |
| answers disagree (needs the second pass) | 0.772 | 0.722 |

Gate frontier, batch 1 (fast path): time per item Stock-140 89.6, Stock-280 111.5, Stock-560 186.5, two passes 164.5 ms. Stock line through 0.351 / 0.467 / 0.561.

| Gate | best margin over the stock line (ANLS) | at share sharpened | ANLS there | time there (ms) | margin when always sharpening |
|---|---|---|---|---|---|
| random | +0.002 | 0% | 0.353 | 90 | -0.046 |
| confidence (low first-token probability first) | +0.002 | 0% | 0.353 | 90 | -0.046 |
| entropy (high first) | +0.002 | 0% | 0.353 | 90 | -0.046 |
| oracle gate, attention band | +0.094 | 20% | 0.525 | 105 | +0.089 |
| oracle gate + best band (ceiling) | +0.191 | 40% | 0.668 | 119 | |
| oracle gate + consistent best band | +0.087 | 23% | 0.530 | 107 | |

Gate frontier, batch 8 (fast path, cache reuse): time per item Stock-140 35.0, Stock-280 72.4, Stock-560 167.5, two passes 54.4 ms. Stock line through 0.351 / 0.467 / 0.561.

| Gate | best margin over the stock line (ANLS) | at share sharpened | ANLS there | time there (ms) | margin when always sharpening |
|---|---|---|---|---|---|
| random | +0.076 | 100% | 0.488 | 54 | +0.076 |
| confidence (low first-token probability first) | +0.081 | 90% | 0.486 | 52 | +0.076 |
| entropy (high first) | +0.082 | 90% | 0.487 | 52 | +0.076 |
| oracle gate, attention band | +0.165 | 22% | 0.529 | 39 | +0.165 |
| oracle gate + best band (ceiling) | +0.293 | 40% | 0.668 | 43 | |
| oracle gate + consistent best band | +0.165 | 23% | 0.530 | 39 | |

