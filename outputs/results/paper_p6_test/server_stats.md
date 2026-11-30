# P6: paired statistics on the hidden test sets (from the server's per-sample score files)

Per-question ANLS as scored by the RRC server (downloaded CSVs). Paired bootstrap, 2,000 resamples; binding CI = clusters over images; question-level in brackets after it. Stock line = (1 − w) × Stock-560 + w × Stock-1120 per question, w fixed from the measured test timing before any score was known.

## DocVQA test (n = 5188, 1287 images)

| Row | mean of per-sample scores | server overall score | difference |
|---|---|---|---|
| g50_p560 | 0.8826 | 0.8867 | -0.0041 |
| stock1120_skip | 0.8874 | 0.8915 | -0.0041 |
| stock560_skip | 0.8653 | 0.8694 | -0.0041 |

| Comparison | difference | 95% CI, image clusters | 95% CI, questions | wins / losses (per question) |
|---|---|---|---|---|
| g50_p560 − stock line (equal time) | +0.0117 | [+0.0061, +0.0169] | [+0.0062, +0.0172] | 404 / 308 |
| g50_p560 − Stock-1120 | -0.0047 | [-0.0111, +0.0015] | [-0.0109, +0.0018] | 238 / 257 |
| g50_p560 − Stock-560 | +0.0173 | [+0.0112, +0.0230] | [+0.0111, +0.0231] | 290 / 147 |
| Stock-1120 − Stock-560 | +0.0220 | [+0.0162, +0.0282] | [+0.0161, +0.0278] | 325 / 160 |

## InfographicVQA test (n = 3288, 579 images)

| Row | mean of per-sample scores | server overall score | difference |
|---|---|---|---|
| stock1120_skip | 0.6365 | 0.6365 | -0.0000 |
| g50_p560 | 0.6574 | 0.6574 | +0.0000 |
| stock560_skip | 0.5847 | 0.5847 | -0.0000 |
| g100_p560 | 0.6629 | 0.6629 | +0.0000 |
| g25_p560 | 0.6376 | 0.6376 | -0.0000 |
| g75_p560 | 0.6628 | 0.6628 | +0.0000 |
| stock280_skip | 0.4939 | 0.4939 | +0.0000 |

| Comparison | difference | 95% CI, image clusters | 95% CI, questions | wins / losses (per question) |
|---|---|---|---|---|
| g50_p560 − stock line (equal time) | +0.0505 | [+0.0402, +0.0606] | [+0.0401, +0.0600] | 564 / 325 |
| g50_p560 − Stock-1120 | +0.0210 | [+0.0096, +0.0322] | [+0.0093, +0.0322] | 335 / 252 |
| g50_p560 − Stock-560 | +0.0728 | [+0.0607, +0.0848] | [+0.0604, +0.0835] | 457 / 137 |
| Stock-1120 − Stock-560 | +0.0518 | [+0.0396, +0.0642] | [+0.0403, +0.0629] | 427 / 182 |
| g25_p560 − stock line (equal time) | +0.0396 | [+0.0306, +0.0494] | [+0.0301, +0.0482] | 440 / 349 |
| g25_p560 − Stock-1120 | +0.0011 | [-0.0102, +0.0128] | [-0.0098, +0.0122] | 286 / 307 |
| g75_p560 − stock line (equal time) | +0.0486 | [+0.0381, +0.0586] | [+0.0381, +0.0585] | 604 / 290 |
| g75_p560 − Stock-1120 | +0.0264 | [+0.0147, +0.0374] | [+0.0147, +0.0376] | 358 / 241 |
| g100_p560 − stock line (equal time) | +0.0454 | [+0.0351, +0.0550] | [+0.0348, +0.0554] | 616 / 292 |
| g100_p560 − Stock-1120 | +0.0265 | [+0.0150, +0.0375] | [+0.0145, +0.0379] | 360 / 237 |
| g50_p560 − g100_p560 | -0.0055 | [-0.0086, -0.0024] | [-0.0086, -0.0024] | 15 / 56 |
| Stock-560 − Stock-280 | +0.0907 | [+0.0749, +0.1057] | [+0.0779, +0.1044] | 635 / 231 |

