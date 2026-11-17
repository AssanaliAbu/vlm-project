## runA/rung140 (rung 140; git 0434e91; NVIDIA RTX PRO 4500 Blackwell Server Edition)

Teacher budgets: 560

Module time (median ms, n): convL:0 0.46 (12761), convL:1 0.30 (12761), convL:2 0.28 (12761), conv:0:-docvqa 0.20 (12761), conv:0:-infographic_vqa 0.17 (12761), conv:0 0.17 (12761), conv:1 0.17 (12761), conv:2 0.17 (12761), pconvL:0 1.07 (12761), pconvL:1 0.99 (12761), pconvL:2 0.98 (12761), pconv:0:-docvqa 0.56 (12761), pconv:0:-infographic_vqa 0.53 (12761), pconv:0 0.53 (12761), pconv:1 0.53 (12761), pconv:2 0.52 (12761)

patch_check.json: {"max_rel_l2": 0.004577632062137127, "min_cos": 0.9999955892562866, "ds": "InfographicVQA", "qid": "98313"}

fast_check.json: {"InfographicVQA": {"n": 10, "rows": 170, "same": 169, "same_score": 170, "s_fast": 2.5008434751071036, "s_plain": 3.488387248944491}, "DocVQA": {"n": 10, "rows": 170, "same": 169, "same_score": 170, "s_fast": 7.346974160987884, "s_plain": 7.785495024640113}, "ChartQA": {"n": 10, "rows": 170, "same": 167, "same_score": 170, "s_fast": 2.4646360646001995, "s_plain": 3.3966537597589195}, "TextVQA": {"n": 10, "rows": 170, "same": 170, "same_score": 170, "s_fast": 3.657673010136932, "s_plain": 4.604844216257334}, "OCRBench": {"n": 10, "rows": 170, "same": 170, "same_score": 170, "s_fast": 18.611294557340443, "s_plain": 20.00791616225615}, "AI2D": {"n": 10, "rows": 170, "same": 170, "same_score": 170, "s_fast": 2.1229512807913125, "s_plain": 3.3077386785298586}, "MMStar": {"n": 10, "rows": 170, "same": 170, "same_score": 170, "s_fast": 2.232258885167539, "s_plain": 3.407373140566051}, "POPE": {"n": 10, "rows": 170, "same": 170, "same_score": 170, "s_fast": 1.9590861946344376, "s_plain": 2.8660051049664617}}

### InfographicVQA (trained-on (val split)), n = 2000; stock-140 0.3412

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.3412 | - | - |
| convL:0 | 0.3540 | +0.013 [+0.001, +0.025] | 114 / 85 |
| convL:1 | 0.3541 | +0.013 [+0.001, +0.024] | 108 / 80 |
| convL:2 | 0.3607 | +0.020 [+0.008, +0.031] | 113 / 71 |
| conv:0:-docvqa | 0.3499 | +0.009 [-0.002, +0.020] | 98 / 80 |
| conv:0:-infographic_vqa | 0.3554 | +0.014 [+0.003, +0.026] | 104 / 75 |
| conv:0 | 0.3565 | +0.015 [+0.004, +0.027] | 120 / 86 |
| conv:1 | 0.3549 | +0.014 [+0.002, +0.026] | 113 / 84 |
| conv:2 | 0.3625 | +0.021 [+0.010, +0.034] | 126 / 83 |
| pconvL:0 | 0.3541 | +0.013 [+0.000, +0.025] | 122 / 96 |
| pconvL:1 | 0.1614 | -0.180 [-0.200, -0.158] | 128 / 498 |
| pconvL:2 | 0.3507 | +0.009 [-0.002, +0.022] | 109 / 87 |
| pconv:0:-docvqa | 0.3452 | +0.004 [-0.008, +0.016] | 105 / 93 |
| pconv:0:-infographic_vqa | 0.3489 | +0.008 [-0.004, +0.019] | 94 / 79 |
| pconv:0 | 0.3591 | +0.018 [+0.006, +0.030] | 109 / 73 |
| pconv:1 | 0.3616 | +0.020 [+0.009, +0.033] | 118 / 72 |
| pconv:2 | 0.3502 | +0.009 [-0.002, +0.021] | 108 / 87 |

- convL (3 seeds): seed means 0.3540, 0.3541, 0.3607; mean 0.3563 (spread 0.0067); seed-averaged minus stock +0.015 [+0.004, +0.026]
- conv (3 seeds): seed means 0.3565, 0.3549, 0.3625; mean 0.3580 (spread 0.0077); seed-averaged minus stock +0.017 [+0.006, +0.028]
- pconvL (3 seeds): seed means 0.3541, 0.1614, 0.3507; mean 0.2887 (spread 0.1927); seed-averaged minus stock -0.052 [-0.064, -0.040]
- pconv (3 seeds): seed means 0.3591, 0.3616, 0.3502; mean 0.3569 (spread 0.0113); seed-averaged minus stock +0.016 [+0.005, +0.026]
- pconv minus conv (seed-averaged, paired): -0.001 [-0.007, +0.004]
- pconvL minus conv (seed-averaged, paired): -0.069 [-0.077, -0.061]
- convL minus conv (seed-averaged, paired): -0.002 [-0.007, +0.003]
- pconvL minus convL (seed-averaged, paired): -0.068 [-0.076, -0.060]
- pconvL minus pconv (seed-averaged, paired): -0.068 [-0.077, -0.060]
- gap: stock-280 0.4565 vs stock-140 0.3412 on 2000 common questions; gap +0.115 [+0.097, +0.133]
  - gap closed by convL (seed average): 13.1% [3.7%, 21.7%]
  - gap closed by conv (seed average): 14.5% [5.7%, 23.8%]
  - gap closed by pconvL (seed average): -45.5% [-61.4%, -32.4%]
  - gap closed by pconv (seed average): 13.7% [4.7%, 22.3%]
  - gap closed by conv:0:-docvqa: 7.5% [-2.0%, 16.9%]
  - gap closed by conv:0:-infographic_vqa: 12.4% [2.6%, 22.3%]
  - gap closed by pconv:0:-docvqa: 3.5% [-7.4%, 13.3%]
  - gap closed by pconv:0:-infographic_vqa: 6.7% [-3.3%, 15.7%]

### DocVQA (trained-on (val split)), n = 2000; stock-140 0.6382

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.6382 | - | - |
| convL:0 | 0.6776 | +0.039 [+0.026, +0.053] | 154 / 75 |
| convL:1 | 0.6737 | +0.036 [+0.023, +0.048] | 134 / 65 |
| convL:2 | 0.6797 | +0.042 [+0.029, +0.055] | 147 / 67 |
| conv:0:-docvqa | 0.6694 | +0.031 [+0.019, +0.044] | 130 / 68 |
| conv:0:-infographic_vqa | 0.6751 | +0.037 [+0.024, +0.050] | 141 / 70 |
| conv:0 | 0.6802 | +0.042 [+0.029, +0.055] | 150 / 64 |
| conv:1 | 0.6773 | +0.039 [+0.027, +0.051] | 142 / 61 |
| conv:2 | 0.6835 | +0.045 [+0.032, +0.059] | 155 / 64 |
| pconvL:0 | 0.6842 | +0.046 [+0.033, +0.060] | 161 / 69 |
| pconvL:1 | 0.0583 | -0.580 [-0.600, -0.559] | 23 / 1221 |
| pconvL:2 | 0.6763 | +0.038 [+0.025, +0.052] | 153 / 75 |
| pconv:0:-docvqa | 0.6594 | +0.021 [+0.008, +0.035] | 130 / 84 |
| pconv:0:-infographic_vqa | 0.6700 | +0.032 [+0.020, +0.044] | 128 / 65 |
| pconv:0 | 0.6801 | +0.042 [+0.029, +0.055] | 141 / 60 |
| pconv:1 | 0.6797 | +0.042 [+0.029, +0.055] | 148 / 65 |
| pconv:2 | 0.6755 | +0.037 [+0.024, +0.051] | 146 / 74 |

- convL (3 seeds): seed means 0.6776, 0.6737, 0.6797; mean 0.6770 (spread 0.0060); seed-averaged minus stock +0.039 [+0.027, +0.051]
- conv (3 seeds): seed means 0.6802, 0.6773, 0.6835; mean 0.6803 (spread 0.0062); seed-averaged minus stock +0.042 [+0.031, +0.054]
- pconvL (3 seeds): seed means 0.6842, 0.0583, 0.6763; mean 0.4730 (spread 0.6259); seed-averaged minus stock -0.165 [-0.178, -0.152]
- pconv (3 seeds): seed means 0.6801, 0.6797, 0.6755; mean 0.6784 (spread 0.0046); seed-averaged minus stock +0.040 [+0.028, +0.053]
- pconv minus conv (seed-averaged, paired): -0.002 [-0.007, +0.003]
- pconvL minus conv (seed-averaged, paired): -0.207 [-0.215, -0.199]
- convL minus conv (seed-averaged, paired): -0.003 [-0.009, +0.002]
- pconvL minus convL (seed-averaged, paired): -0.204 [-0.212, -0.196]
- pconvL minus pconv (seed-averaged, paired): -0.205 [-0.213, -0.197]
- gap: stock-280 0.7768 vs stock-140 0.6382 on 2000 common questions; gap +0.139 [+0.123, +0.155]
  - gap closed by convL (seed average): 28.0% [19.9%, 36.3%]
  - gap closed by conv (seed average): 30.4% [22.7%, 38.4%]
  - gap closed by pconvL (seed average): -119.2% [-141.8%, -100.5%]
  - gap closed by pconv (seed average): 29.0% [21.1%, 37.1%]
  - gap closed by conv:0:-docvqa: 22.5% [14.1%, 30.7%]
  - gap closed by conv:0:-infographic_vqa: 26.6% [17.6%, 35.2%]
  - gap closed by pconv:0:-docvqa: 15.3% [5.9%, 24.1%]
  - gap closed by pconv:0:-infographic_vqa: 22.9% [14.9%, 30.6%]

### ChartQA (in-family (test split)), n = 1250; stock-140 0.4648

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.4648 | - | - |
| convL:0 | 0.5136 | +0.049 [+0.035, +0.064] | 74 / 13 |
| convL:1 | 0.5136 | +0.049 [+0.034, +0.063] | 74 / 13 |
| convL:2 | 0.5056 | +0.041 [+0.027, +0.055] | 65 / 14 |
| conv:0:-docvqa | 0.5064 | +0.042 [+0.027, +0.056] | 69 / 17 |
| conv:0:-infographic_vqa | 0.5112 | +0.046 [+0.031, +0.062] | 75 / 17 |
| conv:0 | 0.5072 | +0.042 [+0.029, +0.056] | 66 / 13 |
| conv:1 | 0.5104 | +0.046 [+0.033, +0.058] | 68 / 11 |
| conv:2 | 0.5120 | +0.047 [+0.033, +0.061] | 72 / 13 |
| pconvL:0 | 0.5072 | +0.042 [+0.027, +0.057] | 72 / 19 |
| pconvL:1 | 0.1160 | -0.349 [-0.378, -0.321] | 38 / 474 |
| pconvL:2 | 0.5112 | +0.046 [+0.031, +0.061] | 75 / 17 |
| pconv:0:-docvqa | 0.5072 | +0.042 [+0.028, +0.057] | 71 / 18 |
| pconv:0:-infographic_vqa | 0.5120 | +0.047 [+0.033, +0.062] | 76 / 17 |
| pconv:0 | 0.5088 | +0.044 [+0.030, +0.058] | 67 / 12 |
| pconv:1 | 0.5120 | +0.047 [+0.034, +0.062] | 72 / 13 |
| pconv:2 | 0.5080 | +0.043 [+0.029, +0.058] | 72 / 18 |

- convL (3 seeds): seed means 0.5136, 0.5136, 0.5056; mean 0.5109 (spread 0.0080); seed-averaged minus stock +0.046 [+0.033, +0.059]
- conv (3 seeds): seed means 0.5072, 0.5104, 0.5120; mean 0.5099 (spread 0.0048); seed-averaged minus stock +0.045 [+0.033, +0.057]
- pconvL (3 seeds): seed means 0.5072, 0.1160, 0.5112; mean 0.3781 (spread 0.3952); seed-averaged minus stock -0.087 [-0.102, -0.072]
- pconv (3 seeds): seed means 0.5088, 0.5120, 0.5080; mean 0.5096 (spread 0.0040); seed-averaged minus stock +0.045 [+0.032, +0.058]
- pconv minus conv (seed-averaged, paired): -0.000 [-0.006, +0.006]
- pconvL minus conv (seed-averaged, paired): -0.132 [-0.143, -0.121]
- convL minus conv (seed-averaged, paired): +0.001 [-0.005, +0.007]
- pconvL minus convL (seed-averaged, paired): -0.133 [-0.144, -0.122]
- pconvL minus pconv (seed-averaged, paired): -0.131 [-0.142, -0.121]

### TextVQA (in-family (val split)), n = 1667; stock-140 0.6361

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.6361 | - | - |
| convL:0 | 0.6504 | +0.014 [+0.001, +0.028] | 83 / 59 |
| convL:1 | 0.6567 | +0.021 [+0.009, +0.033] | 77 / 42 |
| convL:2 | 0.6494 | +0.013 [+0.000, +0.027] | 80 / 57 |
| conv:0:-docvqa | 0.6479 | +0.012 [-0.001, +0.024] | 68 / 49 |
| conv:0:-infographic_vqa | 0.6481 | +0.012 [-0.002, +0.026] | 89 / 69 |
| conv:0 | 0.6554 | +0.019 [+0.007, +0.031] | 75 / 42 |
| conv:1 | 0.6560 | +0.020 [+0.007, +0.033] | 83 / 51 |
| conv:2 | 0.6484 | +0.012 [-0.001, +0.026] | 78 / 58 |
| pconvL:0 | 0.6494 | +0.013 [+0.001, +0.027] | 78 / 57 |
| pconvL:1 | 0.0699 | -0.566 [-0.591, -0.542] | 25 / 975 |
| pconvL:2 | 0.6466 | +0.010 [-0.002, +0.024] | 70 / 56 |
| pconv:0:-docvqa | 0.6456 | +0.009 [-0.002, +0.022] | 67 / 48 |
| pconv:0:-infographic_vqa | 0.6520 | +0.016 [+0.004, +0.028] | 78 / 47 |
| pconv:0 | 0.6534 | +0.017 [+0.004, +0.030] | 80 / 52 |
| pconv:1 | 0.6467 | +0.011 [-0.003, +0.024] | 83 / 67 |
| pconv:2 | 0.6491 | +0.013 [+0.001, +0.027] | 76 / 55 |

- convL (3 seeds): seed means 0.6504, 0.6567, 0.6494; mean 0.6522 (spread 0.0074); seed-averaged minus stock +0.016 [+0.005, +0.028]
- conv (3 seeds): seed means 0.6554, 0.6560, 0.6484; mean 0.6533 (spread 0.0076); seed-averaged minus stock +0.017 [+0.006, +0.029]
- pconvL (3 seeds): seed means 0.6494, 0.0699, 0.6466; mean 0.4553 (spread 0.5795); seed-averaged minus stock -0.181 [-0.193, -0.168]
- pconv (3 seeds): seed means 0.6534, 0.6467, 0.6491; mean 0.6497 (spread 0.0067); seed-averaged minus stock +0.014 [+0.002, +0.026]
- pconv minus conv (seed-averaged, paired): -0.004 [-0.009, +0.002]
- pconvL minus conv (seed-averaged, paired): -0.198 [-0.207, -0.189]
- convL minus conv (seed-averaged, paired): -0.001 [-0.007, +0.005]
- pconvL minus convL (seed-averaged, paired): -0.197 [-0.205, -0.188]
- pconvL minus pconv (seed-averaged, paired): -0.194 [-0.204, -0.185]

### OCRBench (unseen), n = 1000; stock-140 0.6950

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.6950 | - | - |
| convL:0 | 0.7060 | +0.011 [-0.005, +0.029] | 45 / 34 |
| convL:1 | 0.7130 | +0.018 [+0.001, +0.036] | 51 / 33 |
| convL:2 | 0.7120 | +0.017 [+0.002, +0.034] | 47 / 30 |
| conv:0:-docvqa | 0.7170 | +0.022 [+0.006, +0.039] | 49 / 27 |
| conv:0:-infographic_vqa | 0.7130 | +0.018 [+0.001, +0.036] | 51 / 33 |
| conv:0 | 0.7150 | +0.020 [+0.003, +0.038] | 49 / 29 |
| conv:1 | 0.7210 | +0.026 [+0.009, +0.044] | 54 / 28 |
| conv:2 | 0.7150 | +0.020 [+0.003, +0.037] | 50 / 30 |
| pconvL:0 | 0.7100 | +0.015 [-0.003, +0.035] | 55 / 40 |
| pconvL:1 | 0.0200 | -0.675 [-0.705, -0.646] | 4 / 679 |
| pconvL:2 | 0.7070 | +0.012 [-0.006, +0.031] | 52 / 40 |
| pconv:0:-docvqa | 0.7120 | +0.017 [+0.001, +0.035] | 46 / 29 |
| pconv:0:-infographic_vqa | 0.7250 | +0.030 [+0.013, +0.046] | 52 / 22 |
| pconv:0 | 0.7210 | +0.026 [+0.009, +0.043] | 52 / 26 |
| pconv:1 | 0.7160 | +0.021 [+0.003, +0.040] | 55 / 34 |
| pconv:2 | 0.7190 | +0.024 [+0.006, +0.041] | 52 / 28 |

- convL (3 seeds): seed means 0.7060, 0.7130, 0.7120; mean 0.7103 (spread 0.0070); seed-averaged minus stock +0.015 [+0.000, +0.032]
- conv (3 seeds): seed means 0.7150, 0.7210, 0.7150; mean 0.7170 (spread 0.0060); seed-averaged minus stock +0.022 [+0.007, +0.038]
- pconvL (3 seeds): seed means 0.7100, 0.0200, 0.7070; mean 0.4790 (spread 0.6900); seed-averaged minus stock -0.216 [-0.233, -0.198]
- pconv (3 seeds): seed means 0.7210, 0.7160, 0.7190; mean 0.7187 (spread 0.0050); seed-averaged minus stock +0.024 [+0.009, +0.040]
- pconv minus conv (seed-averaged, paired): +0.002 [-0.005, +0.009]
- pconvL minus conv (seed-averaged, paired): -0.238 [-0.249, -0.227]
- convL minus conv (seed-averaged, paired): -0.007 [-0.013, +0.000]
- pconvL minus convL (seed-averaged, paired): -0.231 [-0.243, -0.220]
- pconvL minus pconv (seed-averaged, paired): -0.240 [-0.251, -0.229]

### AI2D (unseen), n = 1544; stock-140 0.7189

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.7189 | - | - |
| convL:0 | 0.7170 | -0.002 [-0.014, +0.011] | 46 / 49 |
| convL:1 | 0.7105 | -0.008 [-0.020, +0.003] | 38 / 51 |
| convL:2 | 0.7079 | -0.011 [-0.024, +0.002] | 48 / 65 |
| conv:0:-docvqa | 0.7183 | -0.001 [-0.012, +0.011] | 45 / 46 |
| conv:0:-infographic_vqa | 0.7183 | -0.001 [-0.013, +0.012] | 49 / 50 |
| conv:0 | 0.7124 | -0.006 [-0.018, +0.005] | 37 / 47 |
| conv:1 | 0.7241 | +0.005 [-0.006, +0.017] | 47 / 39 |
| conv:2 | 0.7202 | +0.001 [-0.010, +0.013] | 46 / 44 |
| pconvL:0 | 0.7118 | -0.007 [-0.020, +0.006] | 51 / 62 |
| pconvL:1 | 0.4806 | -0.238 [-0.267, -0.209] | 117 / 485 |
| pconvL:2 | 0.7202 | +0.001 [-0.011, +0.014] | 50 / 48 |
| pconv:0:-docvqa | 0.7150 | -0.004 [-0.016, +0.008] | 40 / 46 |
| pconv:0:-infographic_vqa | 0.7131 | -0.006 [-0.017, +0.006] | 40 / 49 |
| pconv:0 | 0.7183 | -0.001 [-0.012, +0.011] | 45 / 46 |
| pconv:1 | 0.7150 | -0.004 [-0.016, +0.008] | 49 / 55 |
| pconv:2 | 0.7111 | -0.008 [-0.019, +0.003] | 36 / 48 |

- convL (3 seeds): seed means 0.7170, 0.7105, 0.7079; mean 0.7118 (spread 0.0091); seed-averaged minus stock -0.007 [-0.018, +0.004]
- conv (3 seeds): seed means 0.7124, 0.7241, 0.7202; mean 0.7189 (spread 0.0117); seed-averaged minus stock -0.000 [-0.010, +0.011]
- pconvL (3 seeds): seed means 0.7118, 0.4806, 0.7202; mean 0.6375 (spread 0.2396); seed-averaged minus stock -0.081 [-0.095, -0.067]
- pconv (3 seeds): seed means 0.7183, 0.7150, 0.7111; mean 0.7148 (spread 0.0071); seed-averaged minus stock -0.004 [-0.014, +0.006]
- pconv minus conv (seed-averaged, paired): -0.004 [-0.009, +0.001]
- pconvL minus conv (seed-averaged, paired): -0.081 [-0.092, -0.071]
- convL minus conv (seed-averaged, paired): -0.007 [-0.013, -0.002]
- pconvL minus convL (seed-averaged, paired): -0.074 [-0.085, -0.064]
- pconvL minus pconv (seed-averaged, paired): -0.077 [-0.088, -0.066]

### MMStar (unseen), n = 1500; stock-140 0.3293

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.3293 | - | - |
| convL:0 | 0.3340 | +0.005 [-0.011, +0.021] | 77 / 70 |
| convL:1 | 0.3373 | +0.008 [-0.006, +0.021] | 62 / 50 |
| convL:2 | 0.3380 | +0.009 [-0.007, +0.024] | 74 / 61 |
| conv:0:-docvqa | 0.3460 | +0.017 [+0.002, +0.032] | 80 / 55 |
| conv:0:-infographic_vqa | 0.3367 | +0.007 [-0.008, +0.024] | 81 / 70 |
| conv:0 | 0.3293 | +0.000 [-0.013, +0.015] | 61 / 61 |
| conv:1 | 0.3540 | +0.025 [+0.009, +0.041] | 93 / 56 |
| conv:2 | 0.3333 | +0.004 [-0.011, +0.020] | 73 / 67 |
| pconvL:0 | 0.3327 | +0.003 [-0.012, +0.020] | 74 / 69 |
| pconvL:1 | 0.1513 | -0.178 [-0.205, -0.153] | 103 / 370 |
| pconvL:2 | 0.3420 | +0.013 [-0.001, +0.027] | 71 / 52 |
| pconv:0:-docvqa | 0.3367 | +0.007 [-0.007, +0.023] | 73 / 62 |
| pconv:0:-infographic_vqa | 0.3420 | +0.013 [-0.001, +0.028] | 71 / 52 |
| pconv:0 | 0.3393 | +0.010 [-0.005, +0.025] | 71 / 56 |
| pconv:1 | 0.3413 | +0.012 [-0.004, +0.029] | 86 / 68 |
| pconv:2 | 0.3400 | +0.011 [-0.002, +0.025] | 61 / 45 |

- convL (3 seeds): seed means 0.3340, 0.3373, 0.3380; mean 0.3364 (spread 0.0040); seed-averaged minus stock +0.007 [-0.006, +0.021]
- conv (3 seeds): seed means 0.3293, 0.3540, 0.3333; mean 0.3389 (spread 0.0247); seed-averaged minus stock +0.010 [-0.003, +0.024]
- pconvL (3 seeds): seed means 0.3327, 0.1513, 0.3420; mean 0.2753 (spread 0.1907); seed-averaged minus stock -0.054 [-0.068, -0.040]
- pconv (3 seeds): seed means 0.3393, 0.3413, 0.3400; mean 0.3402 (spread 0.0020); seed-averaged minus stock +0.011 [-0.002, +0.024]
- pconv minus conv (seed-averaged, paired): +0.001 [-0.005, +0.008]
- pconvL minus conv (seed-averaged, paired): -0.064 [-0.074, -0.053]
- convL minus conv (seed-averaged, paired): -0.002 [-0.010, +0.005]
- pconvL minus convL (seed-averaged, paired): -0.061 [-0.072, -0.050]
- pconvL minus pconv (seed-averaged, paired): -0.065 [-0.076, -0.054]

### POPE (unseen), n = 1800; stock-140 0.8511

| Row | score | minus stock [paired 95% CI] | wins / losses | F1 |
|---|---|---|---|---|
| stock | 0.8511 | - | - | 0.8431 |
| convL:0 | 0.8400 | -0.011 [-0.021, -0.002] | 30 / 50 | 0.8345 |
| convL:1 | 0.8394 | -0.012 [-0.021, -0.003] | 25 / 46 | 0.8351 |
| convL:2 | 0.8372 | -0.014 [-0.024, -0.004] | 30 / 55 | 0.8332 |
| conv:0:-docvqa | 0.8361 | -0.015 [-0.025, -0.005] | 28 / 55 | 0.8294 |
| conv:0:-infographic_vqa | 0.8494 | -0.002 [-0.012, +0.009] | 48 / 51 | 0.8429 |
| conv:0 | 0.8311 | -0.020 [-0.029, -0.011] | 20 / 56 | 0.8241 |
| conv:1 | 0.8333 | -0.018 [-0.028, -0.007] | 30 / 62 | 0.8260 |
| conv:2 | 0.8422 | -0.009 [-0.018, +0.001] | 30 / 46 | 0.8347 |
| pconvL:0 | 0.8411 | -0.010 [-0.021, +0.001] | 41 / 59 | 0.8360 |
| pconvL:1 | 0.4961 | -0.355 [-0.379, -0.328] | 82 / 721 | 0.0678 |
| pconvL:2 | 0.8333 | -0.018 [-0.028, -0.007] | 25 / 57 | 0.8276 |
| pconv:0:-docvqa | 0.8444 | -0.007 [-0.016, +0.002] | 27 / 39 | 0.8378 |
| pconv:0:-infographic_vqa | 0.8378 | -0.013 [-0.022, -0.004] | 21 / 45 | 0.8296 |
| pconv:0 | 0.8367 | -0.014 [-0.024, -0.005] | 25 / 51 | 0.8304 |
| pconv:1 | 0.8467 | -0.004 [-0.014, +0.006] | 41 / 49 | 0.8416 |
| pconv:2 | 0.8450 | -0.006 [-0.016, +0.003] | 31 / 42 | 0.8388 |

- convL (3 seeds): seed means 0.8400, 0.8394, 0.8372; mean 0.8389 (spread 0.0028); seed-averaged minus stock -0.012 [-0.021, -0.004]
- conv (3 seeds): seed means 0.8311, 0.8333, 0.8422; mean 0.8356 (spread 0.0111); seed-averaged minus stock -0.016 [-0.024, -0.007]
- pconvL (3 seeds): seed means 0.8411, 0.4961, 0.8333; mean 0.7235 (spread 0.3450); seed-averaged minus stock -0.128 [-0.139, -0.116]
- pconv (3 seeds): seed means 0.8367, 0.8467, 0.8450; mean 0.8428 (spread 0.0100); seed-averaged minus stock -0.008 [-0.017, +0.001]
- pconv minus conv (seed-averaged, paired): +0.007 [+0.003, +0.012]
- pconvL minus conv (seed-averaged, paired): -0.112 [-0.121, -0.102]
- convL minus conv (seed-averaged, paired): +0.003 [-0.002, +0.008]
- pconvL minus convL (seed-averaged, paired): -0.115 [-0.125, -0.106]
- pconvL minus pconv (seed-averaged, paired): -0.119 [-0.128, -0.109]

## runA/rung280 (rung 280; git 0434e91; NVIDIA RTX PRO 4500 Blackwell Server Edition)

Teacher budgets: 1120

Module time (median ms, n): convL:0 0.53 (12761), convL:1 0.35 (12761), convL:2 0.33 (12761), conv:0:-docvqa 0.23 (12761), conv:0:-infographic_vqa 0.19 (12761), conv:0 0.18 (12761), conv:1 0.18 (12761), conv:2 0.18 (12761), pconvL:0 1.05 (12761), pconvL:1 0.95 (12761), pconvL:2 0.93 (12761), pconv:0:-docvqa 0.54 (12761), pconv:0:-infographic_vqa 0.53 (12761), pconv:0 0.52 (12761), pconv:1 0.52 (12761), pconv:2 0.52 (12761)

patch_check.json: {"max_rel_l2": 0.004677374381572008, "min_cos": 0.9999951124191284, "ds": "InfographicVQA", "qid": "98313"}

fast_check.json: {"InfographicVQA": {"n": 10, "rows": 170, "same": 169, "same_score": 170, "s_fast": 4.244565180037171, "s_plain": 6.372710758354515}, "DocVQA": {"n": 10, "rows": 170, "same": 170, "same_score": 170, "s_fast": 4.937619144562632, "s_plain": 7.18781483406201}, "ChartQA": {"n": 10, "rows": 170, "same": 169, "same_score": 170, "s_fast": 3.7412371006794274, "s_plain": 5.813043303322047}, "TextVQA": {"n": 10, "rows": 170, "same": 167, "same_score": 169, "s_fast": 4.067359974142164, "s_plain": 6.072888472117484}, "OCRBench": {"n": 10, "rows": 170, "same": 170, "same_score": 170, "s_fast": 6.928167194593698, "s_plain": 8.77381548564881}, "AI2D": {"n": 10, "rows": 170, "same": 170, "same_score": 170, "s_fast": 3.952159351669252, "s_plain": 6.331079293042421}, "MMStar": {"n": 10, "rows": 170, "same": 170, "same_score": 170, "s_fast": 3.961667823139578, "s_plain": 6.3857318558730185}, "POPE": {"n": 10, "rows": 170, "same": 170, "same_score": 170, "s_fast": 3.4729978376999497, "s_plain": 5.566742271184921}}

### InfographicVQA (trained-on (val split)), n = 2000; stock-280 0.4584

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.4584 | - | - |
| convL:0 | 0.4674 | +0.009 [-0.003, +0.021] | 94 / 75 |
| convL:1 | 0.4750 | +0.017 [+0.005, +0.029] | 116 / 80 |
| convL:2 | 0.4791 | +0.021 [+0.010, +0.032] | 103 / 57 |
| conv:0:-docvqa | 0.4813 | +0.023 [+0.011, +0.035] | 112 / 65 |
| conv:0:-infographic_vqa | 0.4617 | +0.003 [-0.007, +0.014] | 69 / 62 |
| conv:0 | 0.4779 | +0.020 [+0.009, +0.030] | 97 / 53 |
| conv:1 | 0.4794 | +0.021 [+0.010, +0.033] | 111 / 64 |
| conv:2 | 0.4752 | +0.017 [+0.005, +0.028] | 102 / 68 |
| pconvL:0 | 0.4789 | +0.021 [+0.008, +0.033] | 122 / 76 |
| pconvL:1 | 0.4745 | +0.016 [+0.005, +0.027] | 101 / 65 |
| pconvL:2 | 0.4758 | +0.017 [+0.006, +0.030] | 102 / 67 |
| pconv:0:-docvqa | 0.4754 | +0.017 [+0.006, +0.028] | 103 / 68 |
| pconv:0:-infographic_vqa | 0.4712 | +0.013 [+0.002, +0.024] | 89 / 63 |
| pconv:0 | 0.4750 | +0.017 [+0.005, +0.029] | 110 / 74 |
| pconv:1 | 0.4805 | +0.022 [+0.010, +0.034] | 106 / 61 |
| pconv:2 | 0.4705 | +0.012 [+0.001, +0.024] | 93 / 69 |

- convL (3 seeds): seed means 0.4674, 0.4750, 0.4791; mean 0.4738 (spread 0.0117); seed-averaged minus stock +0.015 [+0.005, +0.026]
- conv (3 seeds): seed means 0.4779, 0.4794, 0.4752; mean 0.4775 (spread 0.0042); seed-averaged minus stock +0.019 [+0.009, +0.030]
- pconvL (3 seeds): seed means 0.4789, 0.4745, 0.4758; mean 0.4764 (spread 0.0044); seed-averaged minus stock +0.018 [+0.007, +0.029]
- pconv (3 seeds): seed means 0.4750, 0.4805, 0.4705; mean 0.4753 (spread 0.0100); seed-averaged minus stock +0.017 [+0.007, +0.027]
- pconv minus conv (seed-averaged, paired): -0.002 [-0.007, +0.003]
- pconvL minus conv (seed-averaged, paired): -0.001 [-0.006, +0.004]
- convL minus conv (seed-averaged, paired): -0.004 [-0.009, +0.002]
- pconvL minus convL (seed-averaged, paired): +0.003 [-0.003, +0.008]
- pconvL minus pconv (seed-averaged, paired): +0.001 [-0.005, +0.007]
- gap: stock-560 0.5505 vs stock-280 0.4584 on 2000 common questions; gap +0.092 [+0.076, +0.109]
  - gap closed by convL (seed average): 16.8% [5.8%, 27.1%]
  - gap closed by conv (seed average): 20.8% [10.5%, 30.9%]
  - gap closed by pconvL (seed average): 19.5% [8.7%, 29.9%]
  - gap closed by pconv (seed average): 18.4% [7.7%, 28.7%]
  - gap closed by conv:0:-docvqa: 24.9% [12.7%, 37.1%]
  - gap closed by conv:0:-infographic_vqa: 3.6% [-8.2%, 14.4%]
  - gap closed by pconv:0:-docvqa: 18.5% [6.6%, 30.3%]
  - gap closed by pconv:0:-infographic_vqa: 13.9% [2.5%, 24.7%]

### DocVQA (trained-on (val split)), n = 2000; stock-280 0.7763

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.7763 | - | - |
| convL:0 | 0.8035 | +0.027 [+0.017, +0.038] | 95 / 39 |
| convL:1 | 0.7977 | +0.021 [+0.011, +0.032] | 89 / 44 |
| convL:2 | 0.7957 | +0.019 [+0.010, +0.029] | 71 / 36 |
| conv:0:-docvqa | 0.7926 | +0.016 [+0.007, +0.026] | 71 / 40 |
| conv:0:-infographic_vqa | 0.8006 | +0.024 [+0.014, +0.034] | 83 / 34 |
| conv:0 | 0.8016 | +0.025 [+0.015, +0.036] | 90 / 40 |
| conv:1 | 0.7892 | +0.013 [+0.003, +0.023] | 70 / 46 |
| conv:2 | 0.7974 | +0.021 [+0.010, +0.031] | 84 / 43 |
| pconvL:0 | 0.7912 | +0.015 [+0.004, +0.025] | 84 / 55 |
| pconvL:1 | 0.7882 | +0.012 [+0.001, +0.022] | 79 / 56 |
| pconvL:2 | 0.7972 | +0.021 [+0.009, +0.032] | 92 / 50 |
| pconv:0:-docvqa | 0.7898 | +0.014 [+0.005, +0.023] | 67 / 40 |
| pconv:0:-infographic_vqa | 0.7940 | +0.018 [+0.009, +0.027] | 71 / 38 |
| pconv:0 | 0.7998 | +0.024 [+0.013, +0.033] | 83 / 39 |
| pconv:1 | 0.7911 | +0.015 [+0.004, +0.025] | 75 / 46 |
| pconv:2 | 0.7973 | +0.021 [+0.011, +0.030] | 73 / 33 |

- convL (3 seeds): seed means 0.8035, 0.7977, 0.7957; mean 0.7990 (spread 0.0078); seed-averaged minus stock +0.023 [+0.014, +0.032]
- conv (3 seeds): seed means 0.8016, 0.7892, 0.7974; mean 0.7961 (spread 0.0125); seed-averaged minus stock +0.020 [+0.010, +0.029]
- pconvL (3 seeds): seed means 0.7912, 0.7882, 0.7972; mean 0.7922 (spread 0.0091); seed-averaged minus stock +0.016 [+0.006, +0.026]
- pconv (3 seeds): seed means 0.7998, 0.7911, 0.7973; mean 0.7961 (spread 0.0087); seed-averaged minus stock +0.020 [+0.011, +0.028]
- pconv minus conv (seed-averaged, paired): -0.000 [-0.004, +0.005]
- pconvL minus conv (seed-averaged, paired): -0.004 [-0.008, -0.000]
- convL minus conv (seed-averaged, paired): +0.003 [-0.001, +0.007]
- pconvL minus convL (seed-averaged, paired): -0.007 [-0.012, -0.002]
- pconvL minus pconv (seed-averaged, paired): -0.004 [-0.009, +0.001]
- gap: stock-560 0.8454 vs stock-280 0.7763 on 2000 common questions; gap +0.069 [+0.055, +0.083]
  - gap closed by convL (seed average): 32.8% [21.3%, 43.7%]
  - gap closed by conv (seed average): 28.6% [15.6%, 40.5%]
  - gap closed by pconvL (seed average): 23.0% [8.8%, 35.3%]
  - gap closed by pconv (seed average): 28.6% [16.7%, 39.4%]
  - gap closed by conv:0:-docvqa: 23.6% [9.9%, 35.6%]
  - gap closed by conv:0:-infographic_vqa: 35.2% [22.0%, 48.3%]
  - gap closed by pconv:0:-docvqa: 19.6% [6.7%, 32.3%]
  - gap closed by pconv:0:-infographic_vqa: 25.6% [13.5%, 37.9%]

### ChartQA (in-family (test split)), n = 1250; stock-280 0.5528

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.5528 | - | - |
| convL:0 | 0.5520 | -0.001 [-0.012, +0.010] | 26 / 27 |
| convL:1 | 0.5576 | +0.005 [-0.006, +0.015] | 29 / 23 |
| convL:2 | 0.5560 | +0.003 [-0.006, +0.012] | 19 / 15 |
| conv:0:-docvqa | 0.5560 | +0.003 [-0.008, +0.014] | 27 / 23 |
| conv:0:-infographic_vqa | 0.5520 | -0.001 [-0.010, +0.008] | 16 / 17 |
| conv:0 | 0.5504 | -0.002 [-0.014, +0.008] | 21 / 24 |
| conv:1 | 0.5544 | +0.002 [-0.010, +0.012] | 26 / 24 |
| conv:2 | 0.5528 | +0.000 [-0.012, +0.011] | 25 / 25 |
| pconvL:0 | 0.5496 | -0.003 [-0.016, +0.009] | 28 / 32 |
| pconvL:1 | 0.5504 | -0.002 [-0.013, +0.008] | 22 / 25 |
| pconvL:2 | 0.5536 | +0.001 [-0.010, +0.012] | 26 / 25 |
| pconv:0:-docvqa | 0.5448 | -0.008 [-0.019, +0.002] | 20 / 30 |
| pconv:0:-infographic_vqa | 0.5544 | +0.002 [-0.010, +0.012] | 24 / 22 |
| pconv:0 | 0.5592 | +0.006 [-0.006, +0.017] | 29 / 21 |
| pconv:1 | 0.5536 | +0.001 [-0.010, +0.011] | 25 / 24 |
| pconv:2 | 0.5568 | +0.004 [-0.007, +0.014] | 28 / 23 |

- convL (3 seeds): seed means 0.5520, 0.5576, 0.5560; mean 0.5552 (spread 0.0056); seed-averaged minus stock +0.002 [-0.007, +0.011]
- conv (3 seeds): seed means 0.5504, 0.5544, 0.5528; mean 0.5525 (spread 0.0040); seed-averaged minus stock -0.000 [-0.010, +0.009]
- pconvL (3 seeds): seed means 0.5496, 0.5504, 0.5536; mean 0.5512 (spread 0.0040); seed-averaged minus stock -0.002 [-0.012, +0.008]
- pconv (3 seeds): seed means 0.5592, 0.5536, 0.5568; mean 0.5565 (spread 0.0056); seed-averaged minus stock +0.004 [-0.006, +0.013]
- pconv minus conv (seed-averaged, paired): +0.004 [-0.001, +0.009]
- pconvL minus conv (seed-averaged, paired): -0.001 [-0.006, +0.003]
- convL minus conv (seed-averaged, paired): +0.003 [-0.003, +0.009]
- pconvL minus convL (seed-averaged, paired): -0.004 [-0.010, +0.002]
- pconvL minus pconv (seed-averaged, paired): -0.005 [-0.011, +0.000]

### TextVQA (in-family (val split)), n = 1667; stock-280 0.6903

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.6903 | - | - |
| convL:0 | 0.6952 | +0.005 [-0.008, +0.017] | 69 / 65 |
| convL:1 | 0.6998 | +0.009 [-0.003, +0.022] | 74 / 62 |
| convL:2 | 0.6964 | +0.006 [-0.004, +0.017] | 48 / 41 |
| conv:0:-docvqa | 0.6967 | +0.006 [-0.005, +0.019] | 66 / 57 |
| conv:0:-infographic_vqa | 0.7004 | +0.010 [-0.002, +0.022] | 69 / 56 |
| conv:0 | 0.6949 | +0.005 [-0.007, +0.016] | 59 / 53 |
| conv:1 | 0.6921 | +0.002 [-0.010, +0.014] | 65 / 66 |
| conv:2 | 0.6979 | +0.008 [-0.003, +0.019] | 61 / 52 |
| pconvL:0 | 0.7008 | +0.010 [-0.001, +0.023] | 68 / 54 |
| pconvL:1 | 0.6969 | +0.007 [-0.006, +0.019] | 72 / 64 |
| pconvL:2 | 0.6953 | +0.005 [-0.008, +0.018] | 72 / 65 |
| pconv:0:-docvqa | 0.7010 | +0.011 [-0.001, +0.022] | 65 / 48 |
| pconv:0:-infographic_vqa | 0.7003 | +0.010 [-0.003, +0.022] | 74 / 61 |
| pconv:0 | 0.6992 | +0.009 [-0.003, +0.020] | 63 / 50 |
| pconv:1 | 0.6984 | +0.008 [-0.003, +0.019] | 58 / 48 |
| pconv:2 | 0.6996 | +0.009 [-0.003, +0.021] | 69 / 56 |

- convL (3 seeds): seed means 0.6952, 0.6998, 0.6964; mean 0.6971 (spread 0.0046); seed-averaged minus stock +0.007 [-0.003, +0.017]
- conv (3 seeds): seed means 0.6949, 0.6921, 0.6979; mean 0.6950 (spread 0.0058); seed-averaged minus stock +0.005 [-0.005, +0.016]
- pconvL (3 seeds): seed means 0.7008, 0.6969, 0.6953; mean 0.6977 (spread 0.0056); seed-averaged minus stock +0.007 [-0.004, +0.019]
- pconv (3 seeds): seed means 0.6992, 0.6984, 0.6996; mean 0.6991 (spread 0.0012); seed-averaged minus stock +0.009 [-0.001, +0.019]
- pconv minus conv (seed-averaged, paired): +0.004 [-0.002, +0.010]
- pconvL minus conv (seed-averaged, paired): +0.003 [-0.003, +0.009]
- convL minus conv (seed-averaged, paired): +0.002 [-0.004, +0.008]
- pconvL minus convL (seed-averaged, paired): +0.001 [-0.005, +0.006]
- pconvL minus pconv (seed-averaged, paired): -0.001 [-0.008, +0.005]

### OCRBench (unseen), n = 1000; stock-280 0.7560

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.7560 | - | - |
| convL:0 | 0.7490 | -0.007 [-0.021, +0.007] | 24 / 31 |
| convL:1 | 0.7580 | +0.002 [-0.011, +0.015] | 23 / 21 |
| convL:2 | 0.7570 | +0.001 [-0.011, +0.013] | 19 / 18 |
| conv:0:-docvqa | 0.7670 | +0.011 [-0.003, +0.025] | 31 / 20 |
| conv:0:-infographic_vqa | 0.7640 | +0.008 [-0.004, +0.020] | 24 / 16 |
| conv:0 | 0.7540 | -0.002 [-0.015, +0.011] | 21 / 23 |
| conv:1 | 0.7570 | +0.001 [-0.013, +0.014] | 24 / 23 |
| conv:2 | 0.7570 | +0.001 [-0.013, +0.015] | 23 / 22 |
| pconvL:0 | 0.7500 | -0.006 [-0.020, +0.008] | 24 / 30 |
| pconvL:1 | 0.7670 | +0.011 [-0.002, +0.025] | 29 / 18 |
| pconvL:2 | 0.7530 | -0.003 [-0.018, +0.012] | 28 / 31 |
| pconv:0:-docvqa | 0.7490 | -0.007 [-0.021, +0.007] | 23 / 30 |
| pconv:0:-infographic_vqa | 0.7610 | +0.005 [-0.009, +0.018] | 26 / 21 |
| pconv:0 | 0.7560 | +0.000 [-0.013, +0.013] | 22 / 22 |
| pconv:1 | 0.7490 | -0.007 [-0.022, +0.007] | 24 / 31 |
| pconv:2 | 0.7620 | +0.006 [-0.009, +0.020] | 29 / 23 |

- convL (3 seeds): seed means 0.7490, 0.7580, 0.7570; mean 0.7547 (spread 0.0090); seed-averaged minus stock -0.001 [-0.012, +0.010]
- conv (3 seeds): seed means 0.7540, 0.7570, 0.7570; mean 0.7560 (spread 0.0030); seed-averaged minus stock -0.000 [-0.012, +0.012]
- pconvL (3 seeds): seed means 0.7500, 0.7670, 0.7530; mean 0.7567 (spread 0.0170); seed-averaged minus stock +0.001 [-0.013, +0.014]
- pconv (3 seeds): seed means 0.7560, 0.7490, 0.7620; mean 0.7557 (spread 0.0130); seed-averaged minus stock -0.000 [-0.013, +0.012]
- pconv minus conv (seed-averaged, paired): -0.000 [-0.007, +0.007]
- pconvL minus conv (seed-averaged, paired): +0.001 [-0.005, +0.007]
- convL minus conv (seed-averaged, paired): -0.001 [-0.008, +0.006]
- pconvL minus convL (seed-averaged, paired): +0.002 [-0.005, +0.009]
- pconvL minus pconv (seed-averaged, paired): +0.001 [-0.006, +0.008]

### AI2D (unseen), n = 1544; stock-280 0.7280

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.7280 | - | - |
| convL:0 | 0.7254 | -0.003 [-0.017, +0.012] | 66 / 70 |
| convL:1 | 0.7306 | +0.003 [-0.009, +0.015] | 46 / 42 |
| convL:2 | 0.7280 | +0.000 [-0.010, +0.010] | 29 / 29 |
| conv:0:-docvqa | 0.7312 | +0.003 [-0.008, +0.015] | 47 / 42 |
| conv:0:-infographic_vqa | 0.7293 | +0.001 [-0.010, +0.013] | 43 / 41 |
| conv:0 | 0.7319 | +0.004 [-0.007, +0.014] | 39 / 33 |
| conv:1 | 0.7273 | -0.001 [-0.012, +0.012] | 41 / 42 |
| conv:2 | 0.7312 | +0.003 [-0.009, +0.016] | 50 / 45 |
| pconvL:0 | 0.7312 | +0.003 [-0.009, +0.016] | 55 / 50 |
| pconvL:1 | 0.7370 | +0.009 [-0.002, +0.021] | 47 / 33 |
| pconvL:2 | 0.7319 | +0.004 [-0.008, +0.017] | 53 / 47 |
| pconv:0:-docvqa | 0.7286 | +0.001 [-0.011, +0.013] | 46 / 45 |
| pconv:0:-infographic_vqa | 0.7247 | -0.003 [-0.015, +0.009] | 42 / 47 |
| pconv:0 | 0.7338 | +0.006 [-0.005, +0.017] | 45 / 36 |
| pconv:1 | 0.7286 | +0.001 [-0.011, +0.012] | 40 / 39 |
| pconv:2 | 0.7124 | -0.016 [-0.030, -0.002] | 50 / 74 |

- convL (3 seeds): seed means 0.7254, 0.7306, 0.7280; mean 0.7280 (spread 0.0052); seed-averaged minus stock -0.000 [-0.010, +0.011]
- conv (3 seeds): seed means 0.7319, 0.7273, 0.7312; mean 0.7301 (spread 0.0045); seed-averaged minus stock +0.002 [-0.008, +0.012]
- pconvL (3 seeds): seed means 0.7312, 0.7370, 0.7319; mean 0.7334 (spread 0.0058); seed-averaged minus stock +0.005 [-0.005, +0.017]
- pconv (3 seeds): seed means 0.7338, 0.7286, 0.7124; mean 0.7250 (spread 0.0214); seed-averaged minus stock -0.003 [-0.013, +0.007]
- pconv minus conv (seed-averaged, paired): -0.005 [-0.012, +0.001]
- pconvL minus conv (seed-averaged, paired): +0.003 [-0.003, +0.009]
- convL minus conv (seed-averaged, paired): -0.002 [-0.009, +0.005]
- pconvL minus convL (seed-averaged, paired): +0.005 [-0.002, +0.013]
- pconvL minus pconv (seed-averaged, paired): +0.008 [+0.001, +0.016]

### MMStar (unseen), n = 1500; stock-280 0.3567

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.3567 | - | - |
| convL:0 | 0.3473 | -0.009 [-0.023, +0.005] | 51 / 65 |
| convL:1 | 0.3580 | +0.001 [-0.011, +0.014] | 52 / 50 |
| convL:2 | 0.3647 | +0.008 [-0.003, +0.019] | 38 / 26 |
| conv:0:-docvqa | 0.3607 | +0.004 [-0.010, +0.017] | 60 / 54 |
| conv:0:-infographic_vqa | 0.3573 | +0.001 [-0.012, +0.013] | 49 / 48 |
| conv:0 | 0.3647 | +0.008 [-0.005, +0.020] | 54 / 42 |
| conv:1 | 0.3627 | +0.006 [-0.006, +0.018] | 52 / 43 |
| conv:2 | 0.3607 | +0.004 [-0.010, +0.017] | 60 / 54 |
| pconvL:0 | 0.3567 | +0.000 [-0.014, +0.013] | 57 / 57 |
| pconvL:1 | 0.3667 | +0.010 [-0.004, +0.024] | 67 / 52 |
| pconvL:2 | 0.3587 | +0.002 [-0.012, +0.017] | 63 / 60 |
| pconv:0:-docvqa | 0.3560 | -0.001 [-0.013, +0.012] | 47 / 48 |
| pconv:0:-infographic_vqa | 0.3647 | +0.008 [-0.006, +0.022] | 62 / 50 |
| pconv:0 | 0.3620 | +0.005 [-0.008, +0.019] | 57 / 49 |
| pconv:1 | 0.3607 | +0.004 [-0.009, +0.017] | 54 / 48 |
| pconv:2 | 0.3560 | -0.001 [-0.015, +0.013] | 59 / 60 |

- convL (3 seeds): seed means 0.3473, 0.3580, 0.3647; mean 0.3567 (spread 0.0173); seed-averaged minus stock -0.000 [-0.010, +0.010]
- conv (3 seeds): seed means 0.3647, 0.3627, 0.3607; mean 0.3627 (spread 0.0040); seed-averaged minus stock +0.006 [-0.005, +0.017]
- pconvL (3 seeds): seed means 0.3567, 0.3667, 0.3587; mean 0.3607 (spread 0.0100); seed-averaged minus stock +0.004 [-0.009, +0.017]
- pconv (3 seeds): seed means 0.3620, 0.3607, 0.3560; mean 0.3596 (spread 0.0060); seed-averaged minus stock +0.003 [-0.008, +0.014]
- pconv minus conv (seed-averaged, paired): -0.003 [-0.010, +0.003]
- pconvL minus conv (seed-averaged, paired): -0.002 [-0.008, +0.004]
- convL minus conv (seed-averaged, paired): -0.006 [-0.013, +0.001]
- pconvL minus convL (seed-averaged, paired): +0.004 [-0.004, +0.012]
- pconvL minus pconv (seed-averaged, paired): +0.001 [-0.006, +0.009]

### POPE (unseen), n = 1800; stock-280 0.8556

| Row | score | minus stock [paired 95% CI] | wins / losses | F1 |
|---|---|---|---|---|
| stock | 0.8556 | - | - | 0.8471 |
| convL:0 | 0.8578 | +0.002 [-0.007, +0.011] | 36 / 32 | 0.8517 |
| convL:1 | 0.8656 | +0.010 [-0.001, +0.021] | 53 / 35 | 0.8591 |
| convL:2 | 0.8667 | +0.011 [+0.003, +0.019] | 37 / 17 | 0.8621 |
| conv:0:-docvqa | 0.8656 | +0.010 [+0.001, +0.019] | 43 / 25 | 0.8606 |
| conv:0:-infographic_vqa | 0.8594 | +0.004 [-0.006, +0.013] | 38 / 31 | 0.8506 |
| conv:0 | 0.8678 | +0.012 [+0.003, +0.021] | 43 / 21 | 0.8611 |
| conv:1 | 0.8672 | +0.012 [+0.002, +0.021] | 46 / 25 | 0.8616 |
| conv:2 | 0.8600 | +0.004 [-0.005, +0.013] | 37 / 29 | 0.8526 |
| pconvL:0 | 0.8606 | +0.005 [-0.005, +0.014] | 42 / 33 | 0.8542 |
| pconvL:1 | 0.8622 | +0.007 [-0.003, +0.016] | 44 / 32 | 0.8556 |
| pconvL:2 | 0.8694 | +0.014 [+0.004, +0.024] | 53 / 28 | 0.8631 |
| pconv:0:-docvqa | 0.8650 | +0.009 [-0.000, +0.018] | 45 / 28 | 0.8591 |
| pconv:0:-infographic_vqa | 0.8589 | +0.003 [-0.006, +0.012] | 37 / 31 | 0.8511 |
| pconv:0 | 0.8672 | +0.012 [+0.002, +0.021] | 46 / 25 | 0.8626 |
| pconv:1 | 0.8694 | +0.014 [+0.004, +0.023] | 50 / 25 | 0.8646 |
| pconv:2 | 0.8550 | -0.001 [-0.011, +0.009] | 37 / 38 | 0.8487 |

- convL (3 seeds): seed means 0.8578, 0.8656, 0.8667; mean 0.8633 (spread 0.0089); seed-averaged minus stock +0.008 [-0.000, +0.015]
- conv (3 seeds): seed means 0.8678, 0.8672, 0.8600; mean 0.8650 (spread 0.0078); seed-averaged minus stock +0.009 [+0.001, +0.017]
- pconvL (3 seeds): seed means 0.8606, 0.8622, 0.8694; mean 0.8641 (spread 0.0089); seed-averaged minus stock +0.009 [-0.000, +0.017]
- pconv (3 seeds): seed means 0.8672, 0.8694, 0.8550; mean 0.8639 (spread 0.0144); seed-averaged minus stock +0.008 [-0.001, +0.016]
- pconv minus conv (seed-averaged, paired): -0.001 [-0.005, +0.003]
- pconvL minus conv (seed-averaged, paired): -0.001 [-0.005, +0.003]
- convL minus conv (seed-averaged, paired): -0.002 [-0.007, +0.003]
- pconvL minus convL (seed-averaged, paired): +0.001 [-0.004, +0.006]
- pconvL minus pconv (seed-averaged, paired): +0.000 [-0.004, +0.005]

## transfer_old/rung140 (rung 140; git 0434e91; NVIDIA RTX PRO 4500 Blackwell Server Edition)

Teacher budgets: 560

Module time (median ms, n): attn:0 0.58 (8761), attn:1 0.38 (8761), attn:2 0.35 (8761), conv:0 0.31 (8761), conv:1 0.17 (8761), conv:2 0.16 (8761), mlp:0 0.14 (8761), mlp:1 0.12 (8761), mlp:2 0.12 (8761)

fast_check.json: {"ChartQA": {"n": 10, "rows": 100, "same": 97, "same_score": 100, "s_fast": 1.5274668466299772, "s_plain": 2.0027153128758073}, "TextVQA": {"n": 10, "rows": 100, "same": 100, "same_score": 100, "s_fast": 1.9631985374726355, "s_plain": 2.4141982095316052}, "OCRBench": {"n": 10, "rows": 100, "same": 100, "same_score": 100, "s_fast": 4.447161338292062, "s_plain": 4.7482988820411265}, "AI2D": {"n": 10, "rows": 100, "same": 99, "same_score": 99, "s_fast": 1.3154110279865563, "s_plain": 1.9255465976893902}, "MMStar": {"n": 10, "rows": 100, "same": 100, "same_score": 100, "s_fast": 1.355980459600687, "s_plain": 2.0063838050700724}, "POPE": {"n": 10, "rows": 100, "same": 100, "same_score": 100, "s_fast": 1.2436063829809427, "s_plain": 1.7493328666314483}}

### ChartQA (in-family (test split)), n = 1250; stock-140 0.4672

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.4672 | - | - |
| attn:0 | 0.5256 | +0.058 [+0.038, +0.077] | 121 / 48 |
| attn:1 | 0.5064 | +0.039 [+0.022, +0.057] | 91 / 42 |
| attn:2 | 0.5104 | +0.043 [+0.026, +0.060] | 91 / 37 |
| conv:0 | 0.5064 | +0.039 [+0.026, +0.053] | 62 / 13 |
| conv:1 | 0.5152 | +0.048 [+0.033, +0.063] | 82 / 22 |
| conv:2 | 0.5104 | +0.043 [+0.028, +0.058] | 74 / 20 |
| mlp:0 | 0.5160 | +0.049 [+0.033, +0.065] | 92 / 31 |
| mlp:1 | 0.5096 | +0.042 [+0.026, +0.058] | 87 / 34 |
| mlp:2 | 0.5128 | +0.046 [+0.027, +0.064] | 97 / 40 |

- attn (3 seeds): seed means 0.5256, 0.5064, 0.5104; mean 0.5141 (spread 0.0192); seed-averaged minus stock +0.047 [+0.031, +0.062]
- conv (3 seeds): seed means 0.5064, 0.5152, 0.5104; mean 0.5107 (spread 0.0088); seed-averaged minus stock +0.043 [+0.030, +0.057]
- mlp (3 seeds): seed means 0.5160, 0.5096, 0.5128; mean 0.5128 (spread 0.0064); seed-averaged minus stock +0.046 [+0.030, +0.060]
- mlp minus conv (seed-averaged, paired): +0.002 [-0.007, +0.011]
- attn minus conv (seed-averaged, paired): +0.003 [-0.008, +0.014]
- attn minus mlp (seed-averaged, paired): +0.001 [-0.007, +0.010]

### TextVQA (in-family (val split)), n = 1667; stock-140 0.6361

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.6361 | - | - |
| attn:0 | 0.6248 | -0.011 [-0.028, +0.004] | 91 / 116 |
| attn:1 | 0.6286 | -0.007 [-0.023, +0.009] | 95 / 107 |
| attn:2 | 0.6286 | -0.007 [-0.023, +0.008] | 98 / 112 |
| conv:0 | 0.6516 | +0.016 [+0.003, +0.028] | 75 / 51 |
| conv:1 | 0.6476 | +0.012 [-0.002, +0.026] | 84 / 64 |
| conv:2 | 0.6514 | +0.015 [+0.003, +0.029] | 82 / 58 |
| mlp:0 | 0.6380 | +0.002 [-0.013, +0.017] | 93 / 93 |
| mlp:1 | 0.6474 | +0.011 [-0.004, +0.027] | 99 / 84 |
| mlp:2 | 0.6446 | +0.009 [-0.007, +0.025] | 99 / 90 |

- attn (3 seeds): seed means 0.6248, 0.6286, 0.6286; mean 0.6273 (spread 0.0038); seed-averaged minus stock -0.009 [-0.022, +0.005]
- conv (3 seeds): seed means 0.6516, 0.6476, 0.6514; mean 0.6502 (spread 0.0040); seed-averaged minus stock +0.014 [+0.003, +0.027]
- mlp (3 seeds): seed means 0.6380, 0.6474, 0.6446; mean 0.6434 (spread 0.0094); seed-averaged minus stock +0.007 [-0.005, +0.021]
- mlp minus conv (seed-averaged, paired): -0.007 [-0.016, +0.002]
- attn minus conv (seed-averaged, paired): -0.023 [-0.033, -0.013]
- attn minus mlp (seed-averaged, paired): -0.016 [-0.025, -0.008]

### OCRBench (unseen), n = 1000; stock-140 0.6970

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.6970 | - | - |
| attn:0 | 0.6910 | -0.006 [-0.026, +0.014] | 51 / 57 |
| attn:1 | 0.6850 | -0.012 [-0.030, +0.007] | 41 / 53 |
| attn:2 | 0.6890 | -0.008 [-0.028, +0.013] | 49 / 57 |
| conv:0 | 0.7140 | +0.017 [+0.001, +0.034] | 46 / 29 |
| conv:1 | 0.7230 | +0.026 [+0.009, +0.044] | 54 / 28 |
| conv:2 | 0.7130 | +0.016 [-0.002, +0.033] | 51 / 35 |
| mlp:0 | 0.7080 | +0.011 [-0.007, +0.029] | 49 / 38 |
| mlp:1 | 0.7120 | +0.015 [-0.004, +0.034] | 55 / 40 |
| mlp:2 | 0.7050 | +0.008 [-0.011, +0.028] | 56 / 48 |

- attn (3 seeds): seed means 0.6910, 0.6850, 0.6890; mean 0.6883 (spread 0.0060); seed-averaged minus stock -0.009 [-0.025, +0.008]
- conv (3 seeds): seed means 0.7140, 0.7230, 0.7130; mean 0.7167 (spread 0.0100); seed-averaged minus stock +0.020 [+0.005, +0.036]
- mlp (3 seeds): seed means 0.7080, 0.7120, 0.7050; mean 0.7083 (spread 0.0070); seed-averaged minus stock +0.011 [-0.005, +0.028]
- mlp minus conv (seed-averaged, paired): -0.008 [-0.019, +0.003]
- attn minus conv (seed-averaged, paired): -0.028 [-0.040, -0.016]
- attn minus mlp (seed-averaged, paired): -0.020 [-0.030, -0.010]

### AI2D (unseen), n = 1544; stock-140 0.7163

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.7163 | - | - |
| attn:0 | 0.6975 | -0.019 [-0.035, -0.003] | 60 / 89 |
| attn:1 | 0.7222 | +0.006 [-0.008, +0.020] | 65 / 56 |
| attn:2 | 0.6924 | -0.024 [-0.041, -0.008] | 65 / 102 |
| conv:0 | 0.7137 | -0.003 [-0.015, +0.009] | 45 / 49 |
| conv:1 | 0.7137 | -0.003 [-0.016, +0.011] | 51 / 55 |
| conv:2 | 0.7118 | -0.005 [-0.017, +0.008] | 48 / 55 |
| mlp:0 | 0.7066 | -0.010 [-0.025, +0.006] | 72 / 87 |
| mlp:1 | 0.7066 | -0.010 [-0.024, +0.005] | 57 / 72 |
| mlp:2 | 0.7092 | -0.007 [-0.022, +0.007] | 60 / 71 |

- attn (3 seeds): seed means 0.6975, 0.7222, 0.6924; mean 0.7040 (spread 0.0298); seed-averaged minus stock -0.012 [-0.025, +0.000]
- conv (3 seeds): seed means 0.7137, 0.7137, 0.7118; mean 0.7131 (spread 0.0019); seed-averaged minus stock -0.003 [-0.014, +0.008]
- mlp (3 seeds): seed means 0.7066, 0.7066, 0.7092; mean 0.7075 (spread 0.0026); seed-averaged minus stock -0.009 [-0.021, +0.004]
- mlp minus conv (seed-averaged, paired): -0.006 [-0.014, +0.003]
- attn minus conv (seed-averaged, paired): -0.009 [-0.018, +0.000]
- attn minus mlp (seed-averaged, paired): -0.003 [-0.012, +0.005]

### MMStar (unseen), n = 1500; stock-140 0.3293

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.3293 | - | - |
| attn:0 | 0.3260 | -0.003 [-0.021, +0.015] | 94 / 99 |
| attn:1 | 0.3247 | -0.005 [-0.021, +0.012] | 78 / 85 |
| attn:2 | 0.3173 | -0.012 [-0.029, +0.005] | 85 / 103 |
| conv:0 | 0.3427 | +0.013 [-0.002, +0.029] | 78 / 58 |
| conv:1 | 0.3340 | +0.005 [-0.011, +0.021] | 73 / 66 |
| conv:2 | 0.3333 | +0.004 [-0.011, +0.019] | 75 / 69 |
| mlp:0 | 0.3267 | -0.003 [-0.021, +0.015] | 91 / 95 |
| mlp:1 | 0.3307 | +0.001 [-0.015, +0.019] | 84 / 82 |
| mlp:2 | 0.3240 | -0.005 [-0.023, +0.013] | 88 / 96 |

- attn (3 seeds): seed means 0.3260, 0.3247, 0.3173; mean 0.3227 (spread 0.0087); seed-averaged minus stock -0.007 [-0.021, +0.008]
- conv (3 seeds): seed means 0.3427, 0.3340, 0.3333; mean 0.3367 (spread 0.0093); seed-averaged minus stock +0.007 [-0.006, +0.022]
- mlp (3 seeds): seed means 0.3267, 0.3307, 0.3240; mean 0.3271 (spread 0.0067); seed-averaged minus stock -0.002 [-0.017, +0.013]
- mlp minus conv (seed-averaged, paired): -0.010 [-0.018, +0.000]
- attn minus conv (seed-averaged, paired): -0.014 [-0.025, -0.003]
- attn minus mlp (seed-averaged, paired): -0.004 [-0.014, +0.005]

### POPE (unseen), n = 1800; stock-140 0.8483

| Row | score | minus stock [paired 95% CI] | wins / losses | F1 |
|---|---|---|---|---|
| stock | 0.8483 | - | - | 0.8395 |
| attn:0 | 0.8411 | -0.007 [-0.019, +0.004] | 51 / 64 | 0.8330 |
| attn:1 | 0.8439 | -0.004 [-0.017, +0.008] | 60 / 68 | 0.8370 |
| attn:2 | 0.8350 | -0.013 [-0.028, +0.001] | 70 / 94 | 0.8313 |
| conv:0 | 0.8406 | -0.008 [-0.017, +0.002] | 29 / 43 | 0.8361 |
| conv:1 | 0.8367 | -0.012 [-0.021, -0.002] | 30 / 51 | 0.8304 |
| conv:2 | 0.8389 | -0.009 [-0.020, +0.001] | 41 / 58 | 0.8349 |
| mlp:0 | 0.8350 | -0.013 [-0.025, -0.002] | 50 / 74 | 0.8290 |
| mlp:1 | 0.8400 | -0.008 [-0.021, +0.004] | 60 / 75 | 0.8324 |
| mlp:2 | 0.8294 | -0.019 [-0.031, -0.007] | 44 / 78 | 0.8165 |

- attn (3 seeds): seed means 0.8411, 0.8439, 0.8350; mean 0.8400 (spread 0.0089); seed-averaged minus stock -0.008 [-0.019, +0.003]
- conv (3 seeds): seed means 0.8406, 0.8367, 0.8389; mean 0.8387 (spread 0.0039); seed-averaged minus stock -0.010 [-0.019, -0.001]
- mlp (3 seeds): seed means 0.8350, 0.8400, 0.8294; mean 0.8348 (spread 0.0106); seed-averaged minus stock -0.014 [-0.024, -0.003]
- mlp minus conv (seed-averaged, paired): -0.004 [-0.012, +0.004]
- attn minus conv (seed-averaged, paired): +0.001 [-0.008, +0.011]
- attn minus mlp (seed-averaged, paired): +0.005 [-0.002, +0.012]

## transfer_old/rung280 (rung 280; git 0434e91; NVIDIA RTX PRO 4500 Blackwell Server Edition)

Teacher budgets: 1120

Module time (median ms, n): attn:0 0.70 (8761), attn:1 0.43 (8761), attn:2 0.40 (8761), conv:0 0.40 (8761), conv:1 0.26 (8761), conv:2 0.25 (8761), mlp:0 0.20 (8761), mlp:1 0.18 (8761), mlp:2 0.18 (8761)

fast_check.json: {"ChartQA": {"n": 10, "rows": 100, "same": 98, "same_score": 99, "s_fast": 2.275880022905767, "s_plain": 3.2609652685932815}, "TextVQA": {"n": 10, "rows": 100, "same": 98, "same_score": 100, "s_fast": 3.2792928921990097, "s_plain": 4.19951688637957}, "OCRBench": {"n": 10, "rows": 100, "same": 100, "same_score": 100, "s_fast": 7.279732428491116, "s_plain": 8.189759153872728}, "AI2D": {"n": 10, "rows": 100, "same": 100, "same_score": 100, "s_fast": 2.224846804048866, "s_plain": 3.372081696521491}, "MMStar": {"n": 10, "rows": 100, "same": 100, "same_score": 100, "s_fast": 2.2636804901994765, "s_plain": 3.4443960185162723}, "POPE": {"n": 10, "rows": 100, "same": 100, "same_score": 100, "s_fast": 1.9993643322959542, "s_plain": 3.0379262338392437}}

### ChartQA (in-family (test split)), n = 1250; stock-280 0.5512

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.5512 | - | - |
| attn:0 | 0.5408 | -0.010 [-0.024, +0.003] | 32 / 45 |
| attn:1 | 0.5600 | +0.009 [-0.005, +0.022] | 40 / 29 |
| attn:2 | 0.5536 | +0.002 [-0.012, +0.017] | 45 / 42 |
| conv:0 | 0.5520 | +0.001 [-0.010, +0.011] | 25 / 24 |
| conv:1 | 0.5576 | +0.006 [-0.004, +0.016] | 26 / 18 |
| conv:2 | 0.5512 | +0.000 [-0.011, +0.010] | 23 / 23 |
| mlp:0 | 0.5464 | -0.005 [-0.018, +0.009] | 35 / 41 |
| mlp:1 | 0.5432 | -0.008 [-0.021, +0.004] | 27 / 37 |
| mlp:2 | 0.5552 | +0.004 [-0.010, +0.018] | 39 / 34 |

- attn (3 seeds): seed means 0.5408, 0.5600, 0.5536; mean 0.5515 (spread 0.0192); seed-averaged minus stock +0.000 [-0.011, +0.011]
- conv (3 seeds): seed means 0.5520, 0.5576, 0.5512; mean 0.5536 (spread 0.0064); seed-averaged minus stock +0.002 [-0.008, +0.012]
- mlp (3 seeds): seed means 0.5464, 0.5432, 0.5552; mean 0.5483 (spread 0.0120); seed-averaged minus stock -0.003 [-0.014, +0.007]
- mlp minus conv (seed-averaged, paired): -0.005 [-0.015, +0.004]
- attn minus conv (seed-averaged, paired): -0.002 [-0.012, +0.008]
- attn minus mlp (seed-averaged, paired): +0.003 [-0.004, +0.011]

### TextVQA (in-family (val split)), n = 1667; stock-280 0.6905

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.6905 | - | - |
| attn:0 | 0.6869 | -0.004 [-0.019, +0.011] | 83 / 92 |
| attn:1 | 0.6901 | -0.000 [-0.015, +0.013] | 82 / 84 |
| attn:2 | 0.6944 | +0.004 [-0.010, +0.018] | 97 / 91 |
| conv:0 | 0.7009 | +0.010 [-0.003, +0.024] | 78 / 63 |
| conv:1 | 0.7051 | +0.015 [+0.003, +0.026] | 71 / 50 |
| conv:2 | 0.7010 | +0.010 [-0.000, +0.022] | 61 / 47 |
| mlp:0 | 0.6758 | -0.015 [-0.030, -0.001] | 70 / 103 |
| mlp:1 | 0.6884 | -0.002 [-0.017, +0.011] | 79 / 87 |
| mlp:2 | 0.6823 | -0.008 [-0.023, +0.006] | 69 / 87 |

- attn (3 seeds): seed means 0.6869, 0.6901, 0.6944; mean 0.6905 (spread 0.0076); seed-averaged minus stock -0.000 [-0.012, +0.012]
- conv (3 seeds): seed means 0.7009, 0.7051, 0.7010; mean 0.7023 (spread 0.0042); seed-averaged minus stock +0.012 [+0.002, +0.022]
- mlp (3 seeds): seed means 0.6758, 0.6884, 0.6823; mean 0.6822 (spread 0.0127); seed-averaged minus stock -0.008 [-0.021, +0.003]
- mlp minus conv (seed-averaged, paired): -0.020 [-0.029, -0.012]
- attn minus conv (seed-averaged, paired): -0.012 [-0.021, -0.003]
- attn minus mlp (seed-averaged, paired): +0.008 [-0.000, +0.017]

### OCRBench (unseen), n = 1000; stock-280 0.7580

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.7580 | - | - |
| attn:0 | 0.7330 | -0.025 [-0.042, -0.009] | 27 / 52 |
| attn:1 | 0.7260 | -0.032 [-0.051, -0.014] | 30 / 62 |
| attn:2 | 0.7200 | -0.038 [-0.057, -0.021] | 23 / 61 |
| conv:0 | 0.7540 | -0.004 [-0.016, +0.008] | 17 / 21 |
| conv:1 | 0.7610 | +0.003 [-0.010, +0.015] | 22 / 19 |
| conv:2 | 0.7560 | -0.002 [-0.015, +0.011] | 21 / 23 |
| mlp:0 | 0.7490 | -0.009 [-0.025, +0.006] | 28 / 37 |
| mlp:1 | 0.7360 | -0.022 [-0.039, -0.005] | 27 / 49 |
| mlp:2 | 0.7450 | -0.013 [-0.030, +0.004] | 30 / 43 |

- attn (3 seeds): seed means 0.7330, 0.7260, 0.7200; mean 0.7263 (spread 0.0130); seed-averaged minus stock -0.032 [-0.047, -0.018]
- conv (3 seeds): seed means 0.7540, 0.7610, 0.7560; mean 0.7570 (spread 0.0070); seed-averaged minus stock -0.001 [-0.012, +0.011]
- mlp (3 seeds): seed means 0.7490, 0.7360, 0.7450; mean 0.7433 (spread 0.0130); seed-averaged minus stock -0.015 [-0.028, -0.001]
- mlp minus conv (seed-averaged, paired): -0.014 [-0.023, -0.004]
- attn minus conv (seed-averaged, paired): -0.031 [-0.043, -0.020]
- attn minus mlp (seed-averaged, paired): -0.017 [-0.028, -0.006]

### AI2D (unseen), n = 1544; stock-280 0.7299

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.7299 | - | - |
| attn:0 | 0.7241 | -0.006 [-0.021, +0.009] | 67 / 76 |
| attn:1 | 0.7111 | -0.019 [-0.035, -0.003] | 65 / 94 |
| attn:2 | 0.7053 | -0.025 [-0.040, -0.009] | 63 / 101 |
| conv:0 | 0.7273 | -0.003 [-0.016, +0.010] | 49 / 53 |
| conv:1 | 0.7332 | +0.003 [-0.008, +0.015] | 44 / 39 |
| conv:2 | 0.7299 | +0.000 [-0.012, +0.012] | 44 / 44 |
| mlp:0 | 0.7222 | -0.008 [-0.023, +0.008] | 62 / 74 |
| mlp:1 | 0.7254 | -0.005 [-0.019, +0.010] | 63 / 70 |
| mlp:2 | 0.7111 | -0.019 [-0.034, -0.005] | 53 / 82 |

- attn (3 seeds): seed means 0.7241, 0.7111, 0.7053; mean 0.7135 (spread 0.0188); seed-averaged minus stock -0.016 [-0.028, -0.004]
- conv (3 seeds): seed means 0.7273, 0.7332, 0.7299; mean 0.7301 (spread 0.0058); seed-averaged minus stock +0.000 [-0.010, +0.011]
- mlp (3 seeds): seed means 0.7222, 0.7254, 0.7111; mean 0.7196 (spread 0.0142); seed-averaged minus stock -0.010 [-0.022, +0.002]
- mlp minus conv (seed-averaged, paired): -0.011 [-0.020, -0.001]
- attn minus conv (seed-averaged, paired): -0.017 [-0.027, -0.006]
- attn minus mlp (seed-averaged, paired): -0.006 [-0.014, +0.003]

### MMStar (unseen), n = 1500; stock-280 0.3580

| Row | score | minus stock [paired 95% CI] | wins / losses |
|---|---|---|---|
| stock | 0.3580 | - | - |
| attn:0 | 0.3307 | -0.027 [-0.043, -0.011] | 55 / 96 |
| attn:1 | 0.3393 | -0.019 [-0.035, -0.003] | 67 / 95 |
| attn:2 | 0.3213 | -0.037 [-0.054, -0.021] | 52 / 107 |
| conv:0 | 0.3533 | -0.005 [-0.017, +0.009] | 49 / 56 |
| conv:1 | 0.3627 | +0.005 [-0.009, +0.018] | 61 / 54 |
| conv:2 | 0.3587 | +0.001 [-0.012, +0.014] | 53 / 52 |
| mlp:0 | 0.3420 | -0.016 [-0.032, -0.001] | 64 / 88 |
| mlp:1 | 0.3407 | -0.017 [-0.034, -0.001] | 67 / 93 |
| mlp:2 | 0.3427 | -0.015 [-0.031, -0.001] | 56 / 79 |

- attn (3 seeds): seed means 0.3307, 0.3393, 0.3213; mean 0.3304 (spread 0.0180); seed-averaged minus stock -0.028 [-0.041, -0.015]
- conv (3 seeds): seed means 0.3533, 0.3627, 0.3587; mean 0.3582 (spread 0.0093); seed-averaged minus stock +0.000 [-0.012, +0.013]
- mlp (3 seeds): seed means 0.3420, 0.3407, 0.3427; mean 0.3418 (spread 0.0020); seed-averaged minus stock -0.016 [-0.029, -0.004]
- mlp minus conv (seed-averaged, paired): -0.016 [-0.027, -0.007]
- attn minus conv (seed-averaged, paired): -0.028 [-0.039, -0.017]
- attn minus mlp (seed-averaged, paired): -0.011 [-0.021, -0.002]

### POPE (unseen), n = 1800; stock-280 0.8556

| Row | score | minus stock [paired 95% CI] | wins / losses | F1 |
|---|---|---|---|---|
| stock | 0.8556 | - | - | 0.8471 |
| attn:0 | 0.8422 | -0.013 [-0.026, -0.001] | 49 / 73 | 0.8302 |
| attn:1 | 0.8594 | +0.004 [-0.007, +0.016] | 63 / 56 | 0.8526 |
| attn:2 | 0.8528 | -0.003 [-0.014, +0.008] | 50 / 55 | 0.8451 |
| conv:0 | 0.8644 | +0.009 [-0.001, +0.019] | 51 / 35 | 0.8581 |
| conv:1 | 0.8606 | +0.005 [-0.004, +0.014] | 45 / 36 | 0.8547 |
| conv:2 | 0.8700 | +0.014 [+0.004, +0.024] | 52 / 26 | 0.8636 |
| mlp:0 | 0.8539 | -0.002 [-0.012, +0.008] | 40 / 43 | 0.8455 |
| mlp:1 | 0.8528 | -0.003 [-0.014, +0.008] | 51 / 56 | 0.8435 |
| mlp:2 | 0.8672 | +0.012 [+0.001, +0.023] | 66 / 45 | 0.8645 |

- attn (3 seeds): seed means 0.8422, 0.8594, 0.8528; mean 0.8515 (spread 0.0172); seed-averaged minus stock -0.004 [-0.014, +0.005]
- conv (3 seeds): seed means 0.8644, 0.8606, 0.8700; mean 0.8650 (spread 0.0094); seed-averaged minus stock +0.009 [+0.001, +0.018]
- mlp (3 seeds): seed means 0.8539, 0.8528, 0.8672; mean 0.8580 (spread 0.0144); seed-averaged minus stock +0.002 [-0.006, +0.011]
- mlp minus conv (seed-averaged, paired): -0.007 [-0.014, -0.000]
- attn minus conv (seed-averaged, paired): -0.014 [-0.020, -0.006]
- attn minus mlp (seed-averaged, paired): -0.006 [-0.014, +0.001]

- train runA/train_summary_rung140.json: rung 140, teacher 560, 3998 samples, 1.805 samples/s, 2215 s, peak 22.3 GB, mix sha 878b43aaa028, git 0434e91; params conv:0 1,414,528, conv:1 1,414,528, conv:2 1,414,528, pconv:0 1,420,928, pconv:1 1,420,928, pconv:2 1,420,928, pconvL:0 4,985,104, pconvL:1 4,985,104, pconvL:2 4,985,104, convL:0 4,990,064, convL:1 4,990,064, convL:2 4,990,064, pconv:0:-docvqa 1,420,928, pconv:0:-infographic_vqa 1,420,928, conv:0:-docvqa 1,414,528, conv:0:-infographic_vqa 1,414,528; checks {"patch_reconstruction": {"max_rel_l2": 0.004568262957036495, "min_cos": 0.9999948740005493, "grid_tokens": [13, 10], "grid_patches": [39, 30]}, "suffix_vs_full": {"teacher_kl": 5.835223419126123e-06, "teacher_argmax_agree": 1.0, "student_kl": 0.0001245470339199528, "student_argmax_agree": 1.0, "teacher_max_abs_dlogit": 0.4375, "student_max_abs_dlogit": 0.375}, "step0": {"arms_vs_stock_tokens_max_abs": 0.0, "arms_vs_stock_logits_max_abs": 0.0, "batched_injected_vs_untouched_max_abs_dlogit": 0.375, "same_argmax": true}}
- train runA/train_summary_rung280.json: rung 280, teacher 1120, 3998 samples, 0.907 samples/s, 4407 s, peak 20.8 GB, mix sha 878b43aaa028, git 0434e91; params conv:0 1,414,528, conv:1 1,414,528, conv:2 1,414,528, pconv:0 1,420,928, pconv:1 1,420,928, pconv:2 1,420,928, pconvL:0 4,985,104, pconvL:1 4,985,104, pconvL:2 4,985,104, convL:0 4,990,064, convL:1 4,990,064, convL:2 4,990,064, pconv:0:-docvqa 1,420,928, pconv:0:-infographic_vqa 1,420,928, conv:0:-docvqa 1,414,528, conv:0:-infographic_vqa 1,414,528; checks {"patch_reconstruction": {"max_rel_l2": 0.0051114605739712715, "min_cos": 0.9999956488609314, "grid_tokens": [19, 14], "grid_patches": [57, 42]}, "suffix_vs_full": {"teacher_kl": 2.341677372896811e-06, "teacher_argmax_agree": 1.0, "student_kl": 0.0003533563867677003, "student_argmax_agree": 1.0, "teacher_max_abs_dlogit": 0.4375, "student_max_abs_dlogit": 0.5}, "step0": {"arms_vs_stock_tokens_max_abs": 0.0, "arms_vs_stock_logits_max_abs": 0.0, "batched_injected_vs_untouched_max_abs_dlogit": 0.4375, "same_argmax": true}}
