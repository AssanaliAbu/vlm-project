## Strict timing (single requests, image to first token, ms)

GPU: NVIDIA RTX PRO 4500 Blackwell; self-tests: {"A_stock-140": 1.0, "A_stock-280": 0.95, "A_stock-560": 1.0, "A_stock-1120": 1.0, "C_ours-3_rows": 1.0, "C_ours-3_token": 1.0, "C_ours-6_rows": 1.0, "C_ours-6_token": 0.95, "n": 20}

### DocVQA (120 pages)

| Arm | image tokens | total | 95% CI | pre | vision | llm | total without pre |
|---|---|---|---|---|---|---|---|
| stock-140/hf | - | 123.9 | [120.5, 128.2] | 15.8 | 0.0 | 108.0 | 108.2 |
| stock-280/hf | - | 125.7 | [122.3, 130.0] | 17.7 | 0.0 | 107.9 | 108.0 |
| stock-560/hf | - | 154.2 | [150.7, 158.6] | 21.2 | 0.0 | 132.9 | 133.0 |
| stock-1120/hf | - | 309.7 | [305.8, 314.6] | 27.3 | 0.0 | 282.3 | 282.4 |
| stock-140 | 129 | 112.9 | [109.5, 117.2] | 15.6 | 30.7 | 66.5 | 97.2 |
| stock-280 | 261 | 114.8 | [111.5, 119.1] | 17.1 | 30.7 | 66.9 | 97.7 |
| stock-560 | 529 | 128.6 | [125.1, 133.0] | 21.2 | 36.1 | 71.2 | 107.4 |
| stock-1120 | 1084 | 191.2 | [187.3, 196.0] | 27.9 | 91.8 | 71.3 | 163.3 |
| ours-3 | 258 | 228.8 | [221.8, 237.5] | 41.6 | 61.1 | 125.8 | 187.2 |
| ours-6 | 387 | 228.7 | [221.7, 237.5] | 41.4 | 61.4 | 125.4 | 187.3 |
- ours-3 minus stock-140: +115.912 [+112.168, +120.444] ms
- ours-3 minus stock-280: +113.970 [+110.202, +118.538] ms
- ours-3 minus stock-560: +100.192 [+96.587, +104.486] ms
- ours-3 minus stock-1120: +37.605 [+34.141, +41.746] ms
- ours-6 minus stock-140: +115.813 [+112.031, +120.387] ms
- ours-6 minus stock-280: +113.871 [+110.088, +118.544] ms
- ours-6 minus stock-560: +100.093 [+96.501, +104.490] ms
- ours-6 minus stock-1120: +37.506 [+34.023, +41.820] ms

### InfographicVQA (120 pages)

| Arm | image tokens | total | 95% CI | pre | vision | llm | total without pre |
|---|---|---|---|---|---|---|---|
| stock-140/hf | - | 123.8 | [119.9, 128.6] | 16.4 | 0.0 | 107.2 | 107.4 |
| stock-280/hf | - | 125.5 | [121.6, 130.5] | 18.0 | 0.0 | 107.5 | 107.6 |
| stock-560/hf | - | 164.3 | [159.9, 169.3] | 32.2 | 0.0 | 132.4 | 132.1 |
| stock-1120/hf | - | 327.4 | [322.8, 333.0] | 46.6 | 0.0 | 280.7 | 280.8 |
| stock-140 | 126 | 113.8 | [110.0, 118.3] | 16.4 | 30.6 | 66.4 | 97.5 |
| stock-280 | 260 | 114.9 | [111.1, 119.5] | 17.2 | 30.6 | 66.9 | 97.8 |
| stock-560 | 532 | 138.7 | [134.5, 143.5] | 31.3 | 36.1 | 71.2 | 107.4 |
| stock-1120 | 1082 | 208.9 | [204.2, 214.5] | 46.5 | 91.0 | 71.1 | 162.4 |
| ours-3 | 223 | 240.8 | [232.5, 251.1] | 51.2 | 61.7 | 126.0 | 189.6 |
| ours-6 | 319 | 237.0 | [229.1, 246.7] | 49.2 | 61.6 | 125.6 | 187.8 |
- ours-3 minus stock-140: +126.955 [+121.621, +133.307] ms
- ours-3 minus stock-280: +125.865 [+120.475, +132.152] ms
- ours-3 minus stock-560: +102.077 [+97.013, +107.995] ms
- ours-3 minus stock-1120: +31.922 [+26.575, +38.088] ms
- ours-6 minus stock-140: +123.186 [+118.591, +128.615] ms
- ours-6 minus stock-280: +122.096 [+117.469, +127.570] ms
- ours-6 minus stock-560: +98.308 [+93.693, +103.946] ms
- ours-6 minus stock-1120: +28.153 [+23.335, +33.527] ms

## Refiners at the 140 rung (teacher: stock-560); ANLS, paired against the stock tokens in the same batch

Module time (median ms): attn:0 0.88, attn:1 0.78, attn:2 0.76, conv:0 0.48, conv:1 0.41, conv:2 0.40, mlp:0:-docvqa 0.25, mlp:0:-infographic_vqa 0.23, mlp:0 0.23, mlp:1 0.23, mlp:2 0.23

### InfographicVQA (n=2000); stock-140 0.341

| Arm | ANLS | minus stock (paired 95% CI) | wins / losses |
|---|---|---|---|
| attn:0 | 0.325 | -0.016 [-0.031, -0.002] | 122 / 152 |
| attn:1 | 0.350 | +0.009 [-0.005, +0.023] | 142 / 121 |
| attn:2 | 0.346 | +0.005 [-0.009, +0.020] | 142 / 122 |
| conv:0 | 0.353 | +0.012 [+0.000, +0.025] | 109 / 80 |
| conv:1 | 0.358 | +0.017 [+0.005, +0.029] | 119 / 81 |
| conv:2 | 0.361 | +0.019 [+0.007, +0.033] | 129 / 84 |
| mlp:0:-docvqa | 0.350 | +0.009 [-0.005, +0.022] | 123 / 99 |
| mlp:0:-infographic_vqa | 0.350 | +0.008 [-0.004, +0.021] | 119 / 98 |
| mlp:0 | 0.357 | +0.016 [+0.002, +0.031] | 140 / 103 |
| mlp:1 | 0.356 | +0.014 [+0.001, +0.028] | 138 / 104 |
| mlp:2 | 0.356 | +0.015 [+0.001, +0.030] | 156 / 118 |

- mlp: seed means 0.357, 0.356, 0.356; mean over seeds 0.356 (spread 0.002); seed-averaged score minus stock +0.015 [+0.003, +0.027]
- conv: seed means 0.353, 0.358, 0.361; mean over seeds 0.357 (spread 0.007); seed-averaged score minus stock +0.016 [+0.005, +0.028]
- attn: seed means 0.325, 0.350, 0.346; mean over seeds 0.340 (spread 0.025); seed-averaged score minus stock -0.001 [-0.013, +0.011]
- conv minus mlp (seed-averaged, paired): +0.001 [-0.007, +0.009]
- attn minus mlp (seed-averaged, paired): -0.016 [-0.024, -0.008]
- attn minus conv (seed-averaged, paired): -0.017 [-0.026, -0.008]

### DocVQA (n=2000); stock-140 0.638

| Arm | ANLS | minus stock (paired 95% CI) | wins / losses |
|---|---|---|---|
| attn:0 | 0.647 | +0.009 [-0.006, +0.024] | 149 / 124 |
| attn:1 | 0.653 | +0.015 [+0.001, +0.029] | 149 / 115 |
| attn:2 | 0.659 | +0.021 [+0.006, +0.036] | 164 / 117 |
| conv:0 | 0.678 | +0.040 [+0.027, +0.054] | 146 / 69 |
| conv:1 | 0.681 | +0.043 [+0.030, +0.057] | 157 / 72 |
| conv:2 | 0.678 | +0.040 [+0.027, +0.054] | 155 / 76 |
| mlp:0:-docvqa | 0.660 | +0.022 [+0.008, +0.036] | 147 / 94 |
| mlp:0:-infographic_vqa | 0.661 | +0.023 [+0.010, +0.036] | 133 / 87 |
| mlp:0 | 0.672 | +0.034 [+0.020, +0.049] | 161 / 95 |
| mlp:1 | 0.669 | +0.031 [+0.017, +0.045] | 151 / 87 |
| mlp:2 | 0.674 | +0.036 [+0.022, +0.051] | 171 / 94 |

- mlp: seed means 0.672, 0.669, 0.674; mean over seeds 0.672 (spread 0.005); seed-averaged score minus stock +0.034 [+0.021, +0.047]
- conv: seed means 0.678, 0.681, 0.678; mean over seeds 0.679 (spread 0.003); seed-averaged score minus stock +0.041 [+0.029, +0.054]
- attn: seed means 0.647, 0.653, 0.659; mean over seeds 0.653 (spread 0.012); seed-averaged score minus stock +0.015 [+0.003, +0.029]
- conv minus mlp (seed-averaged, paired): +0.007 [-0.000, +0.015]
- attn minus mlp (seed-averaged, paired): -0.019 [-0.027, -0.011]
- attn minus conv (seed-averaged, paired): -0.026 [-0.035, -0.018]

## Refiners at the 280 rung (teacher: stock-1120); ANLS, paired against the stock tokens in the same batch

Module time (median ms): attn:0 0.91, attn:1 0.79, attn:2 0.77, conv:0 0.46, conv:1 0.39, conv:2 0.38, mlp:0:-docvqa 0.26, mlp:0:-infographic_vqa 0.24, mlp:0 0.24, mlp:1 0.24, mlp:2 0.24

### InfographicVQA (n=2000); stock-280 0.458

| Arm | ANLS | minus stock (paired 95% CI) | wins / losses |
|---|---|---|---|
| attn:0 | 0.441 | -0.016 [-0.031, -0.001] | 127 / 155 |
| attn:1 | 0.448 | -0.010 [-0.025, +0.004] | 126 / 141 |
| attn:2 | 0.446 | -0.012 [-0.026, +0.002] | 113 / 134 |
| conv:0 | 0.477 | +0.019 [+0.008, +0.031] | 108 / 68 |
| conv:1 | 0.479 | +0.021 [+0.010, +0.032] | 106 / 60 |
| conv:2 | 0.478 | +0.020 [+0.008, +0.031] | 108 / 67 |
| mlp:0:-docvqa | 0.466 | +0.008 [-0.006, +0.022] | 135 / 117 |
| mlp:0:-infographic_vqa | 0.453 | -0.004 [-0.017, +0.009] | 106 / 112 |
| mlp:0 | 0.459 | +0.001 [-0.012, +0.015] | 119 / 113 |
| mlp:1 | 0.478 | +0.020 [+0.007, +0.033] | 132 / 90 |
| mlp:2 | 0.471 | +0.013 [-0.000, +0.026] | 130 / 100 |

- mlp: seed means 0.459, 0.478, 0.471; mean over seeds 0.469 (spread 0.019); seed-averaged score minus stock +0.011 [-0.000, +0.023]
- conv: seed means 0.477, 0.479, 0.478; mean over seeds 0.478 (spread 0.001); seed-averaged score minus stock +0.020 [+0.009, +0.031]
- attn: seed means 0.441, 0.448, 0.446; mean over seeds 0.445 (spread 0.007); seed-averaged score minus stock -0.013 [-0.025, -0.001]
- conv minus mlp (seed-averaged, paired): +0.008 [+0.000, +0.016]
- attn minus mlp (seed-averaged, paired): -0.024 [-0.032, -0.016]
- attn minus conv (seed-averaged, paired): -0.033 [-0.042, -0.023]

### DocVQA (n=2000); stock-280 0.777

| Arm | ANLS | minus stock (paired 95% CI) | wins / losses |
|---|---|---|---|
| attn:0 | 0.772 | -0.006 [-0.019, +0.008] | 97 / 100 |
| attn:1 | 0.781 | +0.004 [-0.009, +0.017] | 105 / 91 |
| attn:2 | 0.784 | +0.007 [-0.005, +0.019] | 93 / 73 |
| conv:0 | 0.803 | +0.025 [+0.015, +0.036] | 89 / 40 |
| conv:1 | 0.796 | +0.018 [+0.008, +0.028] | 74 / 40 |
| conv:2 | 0.793 | +0.016 [+0.006, +0.026] | 69 / 39 |
| mlp:0:-docvqa | 0.785 | +0.008 [-0.004, +0.019] | 94 / 72 |
| mlp:0:-infographic_vqa | 0.796 | +0.019 [+0.007, +0.030] | 95 / 54 |
| mlp:0 | 0.776 | -0.001 [-0.015, +0.011] | 88 / 87 |
| mlp:1 | 0.791 | +0.014 [+0.002, +0.025] | 92 / 65 |
| mlp:2 | 0.787 | +0.010 [-0.002, +0.022] | 99 / 75 |

- mlp: seed means 0.776, 0.791, 0.787; mean over seeds 0.785 (spread 0.015); seed-averaged score minus stock +0.007 [-0.002, +0.018]
- conv: seed means 0.803, 0.796, 0.793; mean over seeds 0.797 (spread 0.009); seed-averaged score minus stock +0.020 [+0.011, +0.029]
- attn: seed means 0.772, 0.781, 0.784; mean over seeds 0.779 (spread 0.013); seed-averaged score minus stock +0.002 [-0.009, +0.012]
- conv minus mlp (seed-averaged, paired): +0.012 [+0.005, +0.020]
- attn minus mlp (seed-averaged, paired): -0.006 [-0.012, +0.001]
- attn minus conv (seed-averaged, paired): -0.018 [-0.026, -0.010]

