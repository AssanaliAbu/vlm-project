Latency of the two-pass attention selector vs the stock budgets. GPU NVIDIA A40, torch 2.8.0+cu128, git 34ecd649f12ac1dafbe30bcee810d1495588ca1b; 30 items per dataset, 3 repetitions per item (median), 5 warm-up items. Time = pixel tensors to first token, per item (batch time / batch size); CPU preprocessing excluded. Read-out at layer 29; layers 24..41 share keys/values.

Self-tests (share of items passing; n = 16): {"A_injected_eq_real": 1.0, "B_stock_fast_eq_full": 0.9791666666666666, "B_stock_max_abs_logit_diff": 0.8125, "B_ours_fast_eq_full": 0.9375, "B_ours_max_abs_logit_diff": 0.75, "C_kv_eq_full": 1.0, "C_max_abs_logit_diff": 1.3046875, "D_rows_fast_eq_full": 1.0, "D_rows_eq_eager": 1.0, "D_rows_eq_logged": 1.0, "E_first_token_starts_logged_pred": 0.875, "eager_errors": []}
Settings valid for timing: {"stock/generate": true, "stock/fast": true, "ours/naive": true, "ours/fast": true, "ours/fast-kv": true}

## Batch 1, DocVQA (n=30)

| Setting | ANLS (F10) | Image tokens | ViT patches | LLM position-layers | Vision ms | LLM ms | Total ms, median [IQR] | Mean ms | x stock-280 (same path) | Self-test |
|---|---|---|---|---|---|---|---|---|---|---|
| stock-140/generate | 0.653 | 130 | 1170 | 6804 | 30.2 | 73.8 | 103.0 [94.1, 112.8] | 106.9 | 0.84 | ok |
| stock-140/fast | 0.653 | 130 | 1170 | 3906 | 30.7 | 65.4 | 96.6 [87.7, 105.7] | 97.4 | 0.84 | ok |
| stock-280/generate | 0.783 | 266 | 2394 | 12642 | 47.8 | 77.7 | 125.6 [123.1, 130.9] | 127.7 | 1.00 | ok |
| stock-280/fast | 0.783 | 266 | 2394 | 7242 | 47.6 | 66.6 | 114.1 [107.7, 118.8] | 115.4 | 1.00 | ok |
| stock-560/generate | 0.851 | 532 | 4788 | 23877 | 112.8 | 112.5 | 225.4 [223.3, 228.0] | 225.7 | 1.77 | ok |
| stock-560/fast | 0.851 | 532 | 4788 | 13662 | 112.8 | 73.1 | 186.0 [185.3, 188.9] | 188.3 | 1.63 | ok |
| ours/naive | 0.814 | 250 | 2250 | 18438 | 59.9 | 135.8 | 192.7 [183.2, 209.3] | 201.4 | 1.58 | ok |
| ours/fast | 0.814 | 250 | 2250 | 10560 | 60.4 | 110.6 | 167.7 [160.9, 182.0] | 175.9 | 1.52 | ok |
| ours/fast-kv | 0.814 | 250 | 2250 | 7320 | 56.8 | 122.3 | 177.8 [165.8, 203.9] | 186.8 | 1.62 | ok |

Stages of ours/fast-kv (median ms per item): blurry-page ViT 30.2, pass 1 + read-out 50.3, sharp rows ViT 27.6, pass 2 69.5

Equal-accuracy stock mixture: 54% Stock-280 + 46% Stock-560 reaches ANLS 0.814. Paired difference of the mean time per item, ours − mixture (95% CI, 2000 bootstrap resamples, seed 0):
- ours/naive vs generate mixture: 201.4 vs 172.4 ms, difference +29.1 [+22.0, +37.5] (+17%); vs Stock-280 +58%, vs Stock-560 -11% -> not faster
- ours/fast vs fast mixture: 175.9 vs 148.6 ms, difference +27.3 [+21.1, +33.5] (+18%); vs Stock-280 +52%, vs Stock-560 -7% -> not faster
- ours/fast-kv vs fast mixture: 186.8 vs 148.6 ms, difference +38.2 [+29.9, +46.7] (+26%); vs Stock-280 +62%, vs Stock-560 -1% -> not faster

## Batch 1, InfographicVQA (n=30)

| Setting | ANLS (F10) | Image tokens | ViT patches | LLM position-layers | Vision ms | LLM ms | Total ms, median [IQR] | Mean ms | x stock-280 (same path) | Self-test |
|---|---|---|---|---|---|---|---|---|---|---|
| stock-140/generate | 0.351 | 119 | 1071 | 6342 | 28.0 | 67.1 | 95.2 [91.6, 98.9] | 99.6 | 0.80 | ok |
| stock-140/fast | 0.351 | 119 | 1071 | 3642 | 28.1 | 57.5 | 86.6 [84.4, 89.0] | 89.6 | 0.80 | ok |
| stock-280/generate | 0.467 | 265 | 2385 | 12705 | 47.6 | 74.1 | 121.7 [120.7, 122.9] | 123.8 | 1.00 | ok |
| stock-280/fast | 0.467 | 265 | 2385 | 7278 | 47.4 | 60.0 | 107.5 [105.1, 115.3] | 111.5 | 1.00 | ok |
| stock-560/generate | 0.561 | 525 | 4725 | 23436 | 112.6 | 109.8 | 222.3 [221.7, 223.7] | 223.4 | 1.80 | ok |
| stock-560/fast | 0.561 | 525 | 4725 | 13410 | 112.5 | 72.2 | 184.6 [184.2, 185.1] | 186.5 | 1.67 | ok |
| ours/naive | 0.488 | 192 | 1728 | 15750 | 54.1 | 121.7 | 177.1 [171.8, 183.5] | 185.6 | 1.50 | ok |
| ours/fast | 0.488 | 192 | 1728 | 9024 | 55.4 | 101.1 | 154.8 [152.3, 163.5] | 164.5 | 1.47 | ok |
| ours/fast-kv | 0.488 | 192 | 1728 | 6000 | 54.2 | 110.1 | 165.2 [160.4, 178.0] | 174.3 | 1.56 | ok |

Stages of ours/fast-kv (median ms per item): blurry-page ViT 28.2, pass 1 + read-out 45.6, sharp rows ViT 25.8, pass 2 64.4

Equal-accuracy stock mixture: 78% Stock-280 + 22% Stock-560 reaches ANLS 0.488. Paired difference of the mean time per item, ours − mixture (95% CI, 2000 bootstrap resamples, seed 0):
- ours/naive vs generate mixture: 185.6 vs 146.1 ms, difference +39.6 [+32.1, +48.7] (+27%); vs Stock-280 +50%, vs Stock-560 -17% -> not faster
- ours/fast vs fast mixture: 164.5 vs 128.3 ms, difference +36.2 [+29.8, +43.2] (+28%); vs Stock-280 +47%, vs Stock-560 -12% -> not faster
- ours/fast-kv vs fast mixture: 174.3 vs 128.3 ms, difference +46.1 [+39.9, +53.2] (+36%); vs Stock-280 +56%, vs Stock-560 -7% -> not faster

## Batch 8, DocVQA (n=30)

| Setting | ANLS (F10) | Image tokens | ViT patches | LLM position-layers | Vision ms | LLM ms | Total ms, median [IQR] | Mean ms | x stock-280 (same path) | Self-test |
|---|---|---|---|---|---|---|---|---|---|---|
| stock-140/generate | 0.653 | 130 | 1170 | 6804 | 19.7 | 26.6 | 46.2 [44.8, 46.8] | 45.8 | 0.51 | ok |
| stock-140/fast | 0.653 | 130 | 1170 | 3906 | 19.7 | 16.5 | 36.2 [35.3, 36.4] | 36.0 | 0.50 | ok |
| stock-280/generate | 0.783 | 266 | 2394 | 12642 | 45.2 | 44.6 | 89.8 [89.5, 90.4] | 90.0 | 1.00 | ok |
| stock-280/fast | 0.783 | 266 | 2394 | 7242 | 45.2 | 27.1 | 72.3 [72.1, 72.6] | 72.5 | 1.00 | ok |
| stock-560/generate | 0.851 | 532 | 4788 | 23877 | 117.0 | 85.1 | 202.1 [201.6, 202.6] | 201.9 | 2.24 | ok |
| stock-560/fast | 0.851 | 532 | 4788 | 13662 | 117.0 | 51.3 | 168.2 [168.0, 168.7] | 168.2 | 2.32 | ok |
| ours/naive | 0.814 | 250 | 2250 | 18438 | 35.8 | 66.1 | 101.4 [99.0, 103.7] | 102.2 | 1.14 | ok |
| ours/fast | 0.814 | 250 | 2250 | 10560 | 35.8 | 40.4 | 75.7 [73.8, 77.1] | 76.0 | 1.05 | ok |
| ours/fast-kv | 0.814 | 250 | 2250 | 7320 | 35.7 | 31.3 | 66.3 [64.4, 67.8] | 66.7 | 0.92 | ok |

Stages of ours/fast-kv (median ms per item): blurry-page ViT 19.7, pass 1 + read-out 15.7, sharp rows ViT 16.0, pass 2 15.8

Equal-accuracy stock mixture: 54% Stock-280 + 46% Stock-560 reaches ANLS 0.814. Paired difference of the mean time per item, ours − mixture (95% CI, 2000 bootstrap resamples, seed 0):
- ours/naive vs generate mixture: 102.2 vs 141.0 ms, difference -38.8 [-40.7, -36.8] (-28%); vs Stock-280 +14%, vs Stock-560 -49% -> FASTER
- ours/fast vs fast mixture: 76.0 vs 116.1 ms, difference -40.0 [-41.5, -38.6] (-34%); vs Stock-280 +5%, vs Stock-560 -55% -> FASTER
- ours/fast-kv vs fast mixture: 66.7 vs 116.1 ms, difference -49.4 [-50.9, -47.8] (-43%); vs Stock-280 -8%, vs Stock-560 -60% -> FASTER

## Batch 8, InfographicVQA (n=30)

| Setting | ANLS (F10) | Image tokens | ViT patches | LLM position-layers | Vision ms | LLM ms | Total ms, median [IQR] | Mean ms | x stock-280 (same path) | Self-test |
|---|---|---|---|---|---|---|---|---|---|---|
| stock-140/generate | 0.351 | 119 | 1071 | 6342 | 19.7 | 24.5 | 44.2 [43.9, 44.9] | 44.3 | 0.49 | ok |
| stock-140/fast | 0.351 | 119 | 1071 | 3642 | 19.7 | 15.2 | 35.0 [34.9, 35.1] | 35.0 | 0.48 | ok |
| stock-280/generate | 0.467 | 265 | 2385 | 12705 | 45.2 | 45.1 | 90.4 [89.3, 91.5] | 90.1 | 1.00 | ok |
| stock-280/fast | 0.467 | 265 | 2385 | 7278 | 45.2 | 27.3 | 72.5 [71.9, 73.2] | 72.4 | 1.00 | ok |
| stock-560/generate | 0.561 | 525 | 4725 | 23436 | 117.0 | 83.6 | 200.6 [200.0, 202.3] | 201.1 | 2.23 | ok |
| stock-560/fast | 0.561 | 525 | 4725 | 13410 | 117.0 | 50.2 | 167.2 [167.0, 168.1] | 167.5 | 2.31 | ok |
| ours/naive | 0.488 | 192 | 1728 | 15750 | 29.8 | 57.9 | 87.9 [80.0, 89.6] | 85.4 | 0.95 | ok |
| ours/fast | 0.488 | 192 | 1728 | 9024 | 29.8 | 35.2 | 65.2 [59.2, 66.8] | 63.3 | 0.87 | ok |
| ours/fast-kv | 0.488 | 192 | 1728 | 6000 | 29.7 | 26.7 | 56.7 [49.5, 58.0] | 54.4 | 0.75 | ok |

Stages of ours/fast-kv (median ms per item): blurry-page ViT 19.7, pass 1 + read-out 14.5, sharp rows ViT 9.9, pass 2 12.1

Equal-accuracy stock mixture: 78% Stock-280 + 22% Stock-560 reaches ANLS 0.488. Paired difference of the mean time per item, ours − mixture (95% CI, 2000 bootstrap resamples, seed 0):
- ours/naive vs generate mixture: 85.4 vs 114.9 ms, difference -29.4 [-31.0, -27.9] (-26%); vs Stock-280 -5%, vs Stock-560 -58% -> FASTER
- ours/fast vs fast mixture: 63.3 vs 93.6 ms, difference -30.3 [-31.6, -29.1] (-32%); vs Stock-280 -13%, vs Stock-560 -62% -> FASTER
- ours/fast-kv vs fast mixture: 54.4 vs 93.6 ms, difference -39.2 [-40.6, -37.9] (-42%); vs Stock-280 -25%, vs Stock-560 -68% -> FASTER

## Decision (rule in notes/decisions.md, Latency gate)

Settings faster than the equal-accuracy stock mixture on BOTH datasets: batch 8 ours/fast, batch 8 ours/fast-kv, batch 8 ours/naive
Result: GO
