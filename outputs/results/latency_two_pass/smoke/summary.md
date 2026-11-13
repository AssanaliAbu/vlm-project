Latency of the two-pass attention selector vs the stock budgets. GPU NVIDIA A40, torch 2.8.0+cu128, git 34ecd649f12ac1dafbe30bcee810d1495588ca1b; 4 items per dataset, 1 repetitions per item (median), 1 warm-up items. Time = pixel tensors to first token, per item (batch time / batch size); CPU preprocessing excluded. Read-out at layer 29; layers 24..41 share keys/values.

Self-tests (share of items passing; n = 4): {"A_injected_eq_real": 1.0, "B_stock_fast_eq_full": 1.0, "B_stock_max_abs_logit_diff": 0.75, "B_ours_fast_eq_full": 1.0, "B_ours_max_abs_logit_diff": 0.625, "C_kv_eq_full": 1.0, "C_max_abs_logit_diff": 1.3046875, "D_rows_fast_eq_full": 1.0, "D_rows_eq_eager": 1.0, "D_rows_eq_logged": 1.0, "E_first_token_starts_logged_pred": 1.0, "eager_errors": []}
Settings valid for timing: {"stock/generate": true, "stock/fast": true, "ours/naive": true, "ours/fast": true, "ours/fast-kv": true}

## Batch 1, DocVQA (n=4)

| Setting | ANLS (F10) | Image tokens | ViT patches | LLM position-layers | Vision ms | LLM ms | Total ms, median [IQR] | Mean ms | x stock-280 (same path) | Self-test |
|---|---|---|---|---|---|---|---|---|---|---|
| stock-140/generate | 0.653 | 130 | 1170 | 6636 | 27.4 | 63.7 | 91.1 [90.6, 91.9] | 91.2 | 0.77 | ok |
| stock-140/fast | 0.653 | 130 | 1170 | 3810 | 27.2 | 56.5 | 83.6 [82.9, 84.6] | 83.7 | 0.80 | ok |
| stock-280/generate | 0.783 | 266 | 2394 | 12390 | 46.9 | 71.3 | 118.2 [118.1, 118.4] | 118.2 | 1.00 | ok |
| stock-280/fast | 0.783 | 266 | 2394 | 7098 | 47.3 | 57.1 | 104.4 [104.1, 104.5] | 104.3 | 1.00 | ok |
| stock-560/generate | 0.851 | 536 | 4824 | 23793 | 112.3 | 108.4 | 220.8 [220.4, 224.2] | 221.8 | 1.88 | ok |
| stock-560/fast | 0.851 | 536 | 4824 | 13614 | 112.3 | 71.4 | 183.7 [183.6, 184.1] | 183.8 | 1.76 | ok |
| ours/naive | 0.814 | 250 | 2250 | 18396 | 52.8 | 122.6 | 175.2 [173.9, 181.4] | 176.8 | 1.50 | ok |
| ours/fast | 0.814 | 250 | 2250 | 10536 | 52.6 | 98.6 | 151.1 [150.6, 152.5] | 151.4 | 1.45 | ok |
| ours/fast-kv | 0.814 | 250 | 2250 | 7272 | 52.5 | 107.8 | 160.6 [159.6, 161.1] | 160.4 | 1.54 | ok |

Stages of ours/fast-kv (median ms per item): blurry-page ViT 27.1, pass 1 + read-out 45.1, sharp rows ViT 25.6, pass 2 63.0

Equal-accuracy stock mixture: 54% Stock-280 + 46% Stock-560 reaches ANLS 0.814. Paired difference of the mean time per item, ours − mixture (95% CI, 2000 bootstrap resamples, seed 0):
- ours/naive vs generate mixture: 176.8 vs 165.4 ms, difference +11.4 [+9.1, +14.3] (+7%); vs Stock-280 +50%, vs Stock-560 -20% -> not faster
- ours/fast vs fast mixture: 151.4 vs 140.6 ms, difference +10.9 [+10.1, +11.8] (+8%); vs Stock-280 +45%, vs Stock-560 -18% -> not faster
- ours/fast-kv vs fast mixture: 160.4 vs 140.6 ms, difference +19.9 [+19.1, +20.6] (+14%); vs Stock-280 +54%, vs Stock-560 -13% -> not faster

## Batch 1, InfographicVQA (n=4)

| Setting | ANLS (F10) | Image tokens | ViT patches | LLM position-layers | Vision ms | LLM ms | Total ms, median [IQR] | Mean ms | x stock-280 (same path) | Self-test |
|---|---|---|---|---|---|---|---|---|---|---|
| stock-140/generate | 0.351 | 119 | 1071 | 6279 | 26.5 | 63.5 | 90.1 [89.3, 90.6] | 90.0 | 0.75 | ok |
| stock-140/fast | 0.351 | 119 | 1071 | 3606 | 26.8 | 56.0 | 82.7 [82.2, 84.4] | 83.1 | 0.80 | ok |
| stock-280/generate | 0.467 | 275 | 2475 | 12831 | 46.8 | 72.5 | 119.4 [118.8, 119.6] | 119.3 | 1.00 | ok |
| stock-280/fast | 0.467 | 275 | 2475 | 7350 | 47.0 | 56.4 | 103.6 [103.0, 104.0] | 103.5 | 1.00 | ok |
| stock-560/generate | 0.561 | 525 | 4725 | 23331 | 111.8 | 107.3 | 219.1 [218.7, 219.4] | 219.1 | 1.84 | ok |
| stock-560/fast | 0.561 | 525 | 4725 | 13350 | 112.2 | 70.9 | 183.1 [183.0, 183.3] | 183.1 | 1.77 | ok |
| ours/naive | 0.488 | 203 | 1827 | 16170 | 51.8 | 116.2 | 167.6 [167.2, 170.2] | 168.3 | 1.41 | ok |
| ours/fast | 0.488 | 203 | 1827 | 9264 | 51.1 | 97.0 | 148.4 [147.6, 148.9] | 148.3 | 1.43 | ok |
| ours/fast-kv | 0.488 | 203 | 1827 | 6264 | 51.1 | 105.5 | 156.9 [155.9, 158.4] | 157.1 | 1.52 | ok |

Stages of ours/fast-kv (median ms per item): blurry-page ViT 26.7, pass 1 + read-out 43.8, sharp rows ViT 24.6, pass 2 61.9

Equal-accuracy stock mixture: 78% Stock-280 + 22% Stock-560 reaches ANLS 0.488. Paired difference of the mean time per item, ours − mixture (95% CI, 2000 bootstrap resamples, seed 0):
- ours/naive vs generate mixture: 168.3 vs 141.6 ms, difference +26.8 [+25.5, +28.6] (+19%); vs Stock-280 +41%, vs Stock-560 -23% -> not faster
- ours/fast vs fast mixture: 148.3 vs 121.3 ms, difference +27.0 [+26.4, +27.8] (+22%); vs Stock-280 +43%, vs Stock-560 -19% -> not faster
- ours/fast-kv vs fast mixture: 157.1 vs 121.3 ms, difference +35.8 [+34.3, +37.2] (+29%); vs Stock-280 +52%, vs Stock-560 -14% -> not faster

## Batch 8, DocVQA (n=4)

| Setting | ANLS (F10) | Image tokens | ViT patches | LLM position-layers | Vision ms | LLM ms | Total ms, median [IQR] | Mean ms | x stock-280 (same path) | Self-test |
|---|---|---|---|---|---|---|---|---|---|---|
| stock-140/generate | 0.653 | 130 | 1170 | 6636 | 19.6 | 24.8 | 44.4 [44.2, 46.5] | 45.0 | 0.51 | ok |
| stock-140/fast | 0.653 | 130 | 1170 | 3810 | 19.7 | 15.5 | 35.1 [35.1, 36.3] | 35.5 | 0.50 | ok |
| stock-280/generate | 0.783 | 266 | 2394 | 12390 | 45.0 | 43.9 | 88.9 [88.8, 89.1] | 88.9 | 1.00 | ok |
| stock-280/fast | 0.783 | 266 | 2394 | 7098 | 45.0 | 26.7 | 71.8 [71.7, 71.8] | 71.8 | 1.00 | ok |
| stock-560/generate | 0.851 | 536 | 4824 | 23793 | 116.8 | 84.2 | 200.9 [200.7, 201.3] | 201.0 | 2.26 | ok |
| stock-560/fast | 0.851 | 536 | 4824 | 13614 | 116.7 | 50.8 | 167.5 [167.4, 167.8] | 167.6 | 2.34 | ok |
| ours/naive | 0.814 | 250 | 2250 | 18396 | 35.8 | 64.9 | 100.7 [98.6, 111.1] | 103.4 | 1.16 | ok |
| ours/fast | 0.814 | 250 | 2250 | 10536 | 35.7 | 39.7 | 75.4 [73.7, 83.0] | 77.3 | 1.08 | ok |
| ours/fast-kv | 0.814 | 250 | 2250 | 7272 | 35.7 | 30.3 | 66.0 [64.4, 74.4] | 68.3 | 0.95 | ok |

Stages of ours/fast-kv (median ms per item): blurry-page ViT 19.7, pass 1 + read-out 14.6, sharp rows ViT 16.0, pass 2 15.7

Equal-accuracy stock mixture: 54% Stock-280 + 46% Stock-560 reaches ANLS 0.814. Paired difference of the mean time per item, ours − mixture (95% CI, 2000 bootstrap resamples, seed 0):
- ours/naive vs generate mixture: 103.4 vs 140.0 ms, difference -36.6 [-41.4, -28.9] (-26%); vs Stock-280 +16%, vs Stock-560 -49% -> FASTER
- ours/fast vs fast mixture: 77.3 vs 115.5 ms, difference -38.1 [-41.7, -32.5] (-33%); vs Stock-280 +8%, vs Stock-560 -54% -> FASTER
- ours/fast-kv vs fast mixture: 68.3 vs 115.5 ms, difference -47.2 [-51.0, -41.0] (-41%); vs Stock-280 -5%, vs Stock-560 -59% -> FASTER

## Batch 8, InfographicVQA (n=4)

| Setting | ANLS (F10) | Image tokens | ViT patches | LLM position-layers | Vision ms | LLM ms | Total ms, median [IQR] | Mean ms | x stock-280 (same path) | Self-test |
|---|---|---|---|---|---|---|---|---|---|---|
| stock-140/generate | 0.351 | 119 | 1071 | 6279 | 19.6 | 23.9 | 43.5 [43.4, 43.6] | 43.5 | 0.48 | ok |
| stock-140/fast | 0.351 | 119 | 1071 | 3606 | 19.6 | 15.0 | 34.6 [34.5, 34.7] | 34.6 | 0.48 | ok |
| stock-280/generate | 0.467 | 275 | 2475 | 12831 | 44.9 | 45.3 | 90.2 [89.5, 90.3] | 90.0 | 1.00 | ok |
| stock-280/fast | 0.467 | 275 | 2475 | 7350 | 44.9 | 27.6 | 72.5 [72.2, 72.6] | 72.4 | 1.00 | ok |
| stock-560/generate | 0.561 | 525 | 4725 | 23331 | 116.6 | 82.0 | 198.6 [198.4, 198.8] | 198.6 | 2.21 | ok |
| stock-560/fast | 0.561 | 525 | 4725 | 13350 | 116.6 | 49.7 | 166.2 [166.0, 166.4] | 166.2 | 2.30 | ok |
| ours/naive | 0.488 | 203 | 1827 | 16170 | 30.9 | 57.6 | 88.5 [88.3, 88.9] | 88.6 | 0.98 | ok |
| ours/fast | 0.488 | 203 | 1827 | 9264 | 30.9 | 35.4 | 66.2 [66.1, 66.5] | 66.3 | 0.92 | ok |
| ours/fast-kv | 0.488 | 203 | 1827 | 6264 | 30.8 | 26.4 | 57.3 [57.1, 57.6] | 57.3 | 0.79 | ok |

Stages of ours/fast-kv (median ms per item): blurry-page ViT 19.6, pass 1 + read-out 14.1, sharp rows ViT 11.2, pass 2 12.4

Equal-accuracy stock mixture: 78% Stock-280 + 22% Stock-560 reaches ANLS 0.488. Paired difference of the mean time per item, ours − mixture (95% CI, 2000 bootstrap resamples, seed 0):
- ours/naive vs generate mixture: 88.6 vs 114.3 ms, difference -25.7 [-26.0, -25.4] (-22%); vs Stock-280 -2%, vs Stock-560 -55% -> FASTER
- ours/fast vs fast mixture: 66.3 vs 93.4 ms, difference -27.1 [-27.2, -26.9] (-29%); vs Stock-280 -8%, vs Stock-560 -60% -> FASTER
- ours/fast-kv vs fast mixture: 57.3 vs 93.4 ms, difference -36.0 [-36.2, -35.9] (-39%); vs Stock-280 -21%, vs Stock-560 -66% -> FASTER

## Decision (rule in notes/decisions.md, Latency gate)

Settings faster than the equal-accuracy stock mixture on BOTH datasets: batch 8 ours/fast, batch 8 ours/fast-kv, batch 8 ours/naive
Result: GO
