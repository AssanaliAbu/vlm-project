# Paper P10 phase 1: think longer or look closer (validation)

Rule: `notes/decisions.md`, entry "2026-11-18: P10 'think longer or look closer' (merged run ...)"; implementation entry of the same date. Gate file sha256 `8518d20eacaf307a03efbe94fa814a759fd0b327a3e40e95bf7eae3200dc216d` (committed before this summary). Binding CIs: paired image-cluster bootstrap, 2000 resamples. Time = PIL image to the last answer token, batch 1, composed per timed question from the stages it ran.

## Verdicts (mechanical)

- **Overall, G-ent: NO** (strict reading; MATCH and GATE on the same dataset: 0; MATCH on 1, GATE on 1 datasets; looser reading, information only: NO)
- **Overall, G-trn (None, seed-averaged): NOT RUN (discarded by user decision before any gate was trained or scored)** (strict; same set None; MATCH None, GATE None; looser reading, information only: None)
- **TRAINED GATE HELPS: NOT RUN (discarded by user decision before any gate was trained or scored; thresholds-only gate file)** (datasets with >= 2 rates passing: None)
- **Timing inversion: SUBSTITUTION ONLY** (SUBSTITUTION on 3, INVERSION on 1 datasets)

| Dataset | G-ent MATCH | G-ent HULL | G-ent GATE | G-trn MATCH | G-trn HULL | G-trn GATE | SUBSTITUTION | INVERSION |
|---|---|---|---|---|---|---|---|---|
| InfographicVQA | no | yes | yes | not run | not run | not run | yes | yes |
| DocVQA | no | yes | no | not run | not run | not run | yes | no |
| ChartQA | yes | yes | no | not run | not run | not run | yes | no |

## InfographicVQA (n = 2801, 500 images; 100 timed questions)

| Setting | Score | 95% CI (c) | Thinking rate | Generated tokens / q | Time (ms) | % of t1120 time |
|---|---|---|---|---|---|---|
| stock280 | 0.4703 | [0.443, 0.498] | 0.0% | 4.2 | 158 | 2% |
| stock560 | 0.5585 | [0.531, 0.587] | 0.0% | 4.4 | 192 | 2% |
| stock1120 | 0.6198 | [0.594, 0.647] | 0.0% | 4.4 | 301 | 4% |
| t280 | 0.5829 | [0.554, 0.613] | 92.0% | 361.1 | 10248 | 122% |
| t560 | 0.6648 | [0.637, 0.691] | 86.7% | 309.9 | 8119 | 97% |
| t1120 | 0.7129 | [0.688, 0.739] | 86.4% | 289.0 | 8380 | 100% |
| zt_p1120 | 0.7147 | [0.689, 0.739] | 47.1% | 193.2 | 5047 | 60% |
| mt_p560 | 0.6366 | [0.609, 0.664] | 0.0% | 4.6 | 261 | 3% |
| lbt25_gent | 0.6942 | [0.667, 0.720] | 34.6% | 127.6 | 2768 | 33% |
| lbt25_b2 | 0.6865 | [0.661, 0.712] | 37.0% | 149.2 | 4090 | 49% |
| lbt50_gent | 0.7119 | [0.687, 0.736] | 62.0% | 176.1 | 4434 | 53% |
| lbt50_b2 | 0.7082 | [0.683, 0.733] | 65.3% | 225.4 | 5745 | 69% |
| lbt75_gent | 0.7150 | [0.690, 0.740] | 88.5% | 190.9 | 5162 | 62% |
| lbt75_b2 | 0.7133 | [0.688, 0.739] | 86.9% | 270.8 | 7366 | 88% |

B1 frontier vertices: [('stock280', 158, 0.4703), ('stock560', 192, 0.5585), ('stock1120', 301, 0.6198), ('t1120', 8380, 0.7129)]; B2 line: [('stock1120', 301, 0.6198), ('lbt25_b2', 4090, 0.6865), ('lbt50_b2', 5745, 0.7082), ('lbt75_b2', 7366, 0.7133), ('t1120', 8380, 0.7129)]

**G-ent**: MATCH False (point None, time ratio None), HULL True, GATE True

| Point | Score | − t1120 [CI] | − B1 [CI] | − B2 [CI] | Time ms (% t1120) | time − t1120 ms [CI] | think rate (timed) |
|---|---|---|---|---|---|---|---|
| lbt25 | 0.6942 | -0.019 [-0.036, -0.003] | +0.046 [+0.032, +0.059] | +0.031 [+0.019, +0.044] | 2768 (33%) | -5612 [-7000, -4333] | 34.6% (26%) |
| lbt50 | 0.7119 | -0.001 [-0.017, +0.012] | +0.044 [+0.032, +0.055] | +0.021 [+0.009, +0.033] | 4434 (53%) | -3946 [-5018, -2859] | 62.0% (55%) |
| lbt75 | 0.7150 | +0.002 [-0.013, +0.015] | +0.039 [+0.027, +0.050] | +0.014 [+0.002, +0.027] | 5162 (62%) | -3217 [-4276, -2133] | 88.5% (86%) |

Trained component (G-trn seed-avg − G-ent): not run

Arm pairs (seed-averaged, per-seed means): 

AUROC (thinking beats a2), stage-2 questions: G-ent e2 0.707;  (label rate 0.158)

Timing inversion: think tokens t280 − t1120 +72.0 [+62.2, +82.5], t560 − t1120 +20.8 [+12.9, +28.4]; time t280 − t1120 +1869 [+531, +3340] ms, t560 − t1120 -261 [-1414, +902] ms

| Thinking row | Score | think tokens (full rows) | timed think tokens | ms / decoded token | prefill ms | decode ms | time ms |
|---|---|---|---|---|---|---|---|
| t280 | 0.5829 | 357 | 382 | 26.1 | 36 | 10182 | 10248 |
| t560 | 0.6648 | 305 | 294 | 26.9 | 51 | 8012 | 8119 |
| t1120 | 0.7129 | 285 | 298 | 27.0 | 83 | 8167 | 8380 |
| t1120pool6 | 0.3444 | 448 | 462 | 26.2 | 37 | 12300 | 12457 |
| zt_p1120 | nan | nan | 169 | 27.4 | 103 | 4706 | 5047 |

t1120pool6 on its 700: score 0.3444 vs t1120 0.7141, − t1120 -0.370 [-0.407, -0.331]; think tokens − t1120 +154.6 [+130.1, +179.9]; time − t1120 +4077 [+2604, +5639] ms

Stage 2 settles (G-ent): {"lbt25": {"unsure_after_stage1": 2513, "stop_at_stage2": 1543, "stop_at_stage2_and_a2_right": 1227, "share_of_unsure_settled": 0.4882610425785913}, "lbt50": {"unsure_after_stage1": 2513, "stop_at_stage2": 775, "stop_at_stage2_and_a2_right": 699, "share_of_unsure_settled": 0.27815360127337846}, "lbt75": {"unsure_after_stage1": 2513, "stop_at_stage2": 33, "stop_at_stage2_and_a2_right": 29, "share_of_unsure_settled": 0.011539992041384799}}

Real lbt50 G-ent execution: null

Stage-1/2 features vs stored rows (equal of n): {"eq_a1": 2801, "eq_e1": 2801, "eq_band": 2801, "eq_a2": 2801}; timed batch-1 answers equal to the accuracy rows: {"t280": 76, "t560": 83, "t1120": 87, "zt_p1120": 95}

Generation stats: {"t280": {"no_thought_channel": 223, "unfinished": 1, "hit_cap": 1, "answers_over_8_words": 44, "empty": 1, "mean_think_tokens": 356.5173152445555}, "t560": {"no_thought_channel": 373, "unfinished": 1, "hit_cap": 1, "answers_over_8_words": 33, "empty": 1, "mean_think_tokens": 305.36915387361654}, "t1120": {"no_thought_channel": 381, "unfinished": 1, "hit_cap": 1, "answers_over_8_words": 30, "empty": 1, "mean_think_tokens": 284.527311674402}, "zt_p1120": {"no_thought_channel": 1483, "unfinished": 2, "hit_cap": 3, "answers_over_8_words": 32, "empty": 2, "mean_think_tokens": 188.76401285255267}}

## DocVQA (n = 1502, 356 images; 100 timed questions)

| Setting | Score | 95% CI (c) | Thinking rate | Generated tokens / q | Time (ms) | % of t1120 time |
|---|---|---|---|---|---|---|
| stock280 | 0.7858 | [0.760, 0.811] | 0.0% | 5.6 | 192 | 4% |
| stock560 | 0.8471 | [0.825, 0.870] | 0.0% | 5.8 | 254 | 5% |
| stock1120 | 0.8745 | [0.854, 0.894] | 0.0% | 5.8 | 361 | 7% |
| t280 | 0.8405 | [0.818, 0.862] | 73.1% | 200.1 | 5299 | 106% |
| t560 | 0.8820 | [0.863, 0.901] | 68.4% | 177.5 | 5010 | 101% |
| t1120 | 0.8948 | [0.876, 0.913] | 74.5% | 176.7 | 4980 | 100% |
| zt_p1120 | 0.9007 | [0.883, 0.917] | 14.1% | 51.2 | 1871 | 38% |
| mt_p560 | 0.8798 | [0.860, 0.898] | 0.0% | 5.8 | 312 | 6% |
| lbt25_gent | 0.8924 | [0.875, 0.909] | 18.3% | 30.4 | 949 | 19% |
| lbt25_b2 | 0.8904 | [0.872, 0.908] | 18.0% | 50.5 | 1167 | 23% |
| lbt50_gent | 0.8952 | [0.879, 0.912] | 39.5% | 42.5 | 1524 | 31% |
| lbt50_b2 | 0.8970 | [0.878, 0.915] | 42.0% | 97.9 | 2609 | 52% |
| lbt75_gent | 0.8971 | [0.879, 0.914] | 69.4% | 49.1 | 1870 | 38% |
| lbt75_b2 | 0.8942 | [0.875, 0.912] | 69.7% | 139.2 | 3506 | 70% |

B1 frontier vertices: [('stock280', 192, 0.7858), ('stock560', 254, 0.8471), ('stock1120', 361, 0.8745), ('t1120', 4980, 0.8948)]; B2 line: [('stock1120', 361, 0.8745), ('lbt25_b2', 1167, 0.8904), ('lbt50_b2', 2609, 0.897), ('lbt75_b2', 3506, 0.8942), ('t1120', 4980, 0.8948)]

**G-ent**: MATCH False (point None, time ratio None), HULL True, GATE False

| Point | Score | − t1120 [CI] | − B1 [CI] | − B2 [CI] | Time ms (% t1120) | time − t1120 ms [CI] | think rate (timed) |
|---|---|---|---|---|---|---|---|
| lbt25 | 0.8924 | -0.002 [-0.017, +0.012] | +0.015 [+0.000, +0.030] | +0.006 [-0.008, +0.021] | 949 (19%) | -4031 [-4634, -3347] | 18.3% (15%) |
| lbt50 | 0.8952 | +0.000 [-0.014, +0.013] | +0.016 [+0.001, +0.029] | +0.003 [-0.011, +0.016] | 1524 (31%) | -3456 [-4039, -2753] | 39.5% (31%) |
| lbt75 | 0.8971 | +0.002 [-0.011, +0.015] | +0.016 [+0.002, +0.029] | +0.003 [-0.010, +0.017] | 1870 (38%) | -3110 [-3720, -2413] | 69.4% (66%) |

Trained component (G-trn seed-avg − G-ent): not run

Arm pairs (seed-averaged, per-seed means): 

AUROC (thinking beats a2), stage-2 questions: G-ent e2 0.758;  (label rate 0.082)

Timing inversion: think tokens t280 − t1120 +23.5 [+15.1, +32.3], t560 − t1120 +0.9 [-6.7, +8.5]; time t280 − t1120 +319 [-576, +1508] ms, t560 − t1120 +30 [-659, +880] ms

| Thinking row | Score | think tokens (full rows) | timed think tokens | ms / decoded token | prefill ms | decode ms | time ms |
|---|---|---|---|---|---|---|---|
| t280 | 0.8405 | 194 | 191 | 26.4 | 36 | 5231 | 5299 |
| t560 | 0.8820 | 172 | 175 | 27.5 | 51 | 4903 | 5010 |
| t1120 | 0.8948 | 171 | 169 | 27.5 | 83 | 4759 | 4980 |
| t1120pool6 | 0.4663 | 337 | 378 | 26.5 | 37 | 10200 | 10358 |
| zt_p1120 | nan | nan | 49 | 28.0 | 103 | 1522 | 1871 |

t1120pool6 on its 700: score 0.4663 vs t1120 0.9058, − t1120 -0.439 [-0.478, -0.400]; think tokens − t1120 +164.8 [+144.5, +185.4]; time − t1120 +5378 [+3942, +6832] ms

Stage 2 settles (G-ent): {"lbt25": {"unsure_after_stage1": 1082, "stop_at_stage2": 807, "stop_at_stage2_and_a2_right": 739, "share_of_unsure_settled": 0.6829944547134935}, "lbt50": {"unsure_after_stage1": 1082, "stop_at_stage2": 488, "stop_at_stage2_and_a2_right": 460, "share_of_unsure_settled": 0.42513863216266173}, "lbt75": {"unsure_after_stage1": 1082, "stop_at_stage2": 40, "stop_at_stage2_and_a2_right": 38, "share_of_unsure_settled": 0.03512014787430684}}

Real lbt50 G-ent execution: null

Stage-1/2 features vs stored rows (equal of n): {"eq_a1": 1502, "eq_e1": 1502, "eq_band": 1502, "eq_a2": 1502}; timed batch-1 answers equal to the accuracy rows: {"t280": 88, "t560": 97, "t1120": 95, "zt_p1120": 96}

Generation stats: {"t280": {"no_thought_channel": 404, "unfinished": 0, "hit_cap": 0, "answers_over_8_words": 16, "empty": 0, "mean_think_tokens": 194.36284953395472}, "t560": {"no_thought_channel": 474, "unfinished": 1, "hit_cap": 1, "answers_over_8_words": 14, "empty": 1, "mean_think_tokens": 171.74633821571237}, "t1120": {"no_thought_channel": 383, "unfinished": 1, "hit_cap": 1, "answers_over_8_words": 16, "empty": 1, "mean_think_tokens": 170.88082556591212}, "zt_p1120": {"no_thought_channel": 1290, "unfinished": 0, "hit_cap": 0, "answers_over_8_words": 19, "empty": 0, "mean_think_tokens": 45.22769640479361}}

## ChartQA (n = 1500, 911 images; 100 timed questions)

| Setting | Score | 95% CI (c) | Thinking rate | Generated tokens / q | Time (ms) | % of t1120 time |
|---|---|---|---|---|---|---|
| stock280 | 0.5393 | [0.513, 0.567] | 0.0% | 5.6 | 167 | 1% |
| stock560 | 0.5513 | [0.524, 0.579] | 0.0% | 5.4 | 200 | 1% |
| stock1120 | 0.5560 | [0.530, 0.583] | 0.0% | 5.2 | 295 | 2% |
| t280 | 0.6120 | [0.586, 0.640] | 99.1% | 550.6 | 14675 | 98% |
| t560 | 0.6253 | [0.601, 0.652] | 98.3% | 532.2 | 15386 | 103% |
| t1120 | 0.6193 | [0.593, 0.644] | 98.2% | 535.0 | 14902 | 100% |
| zt_p1120 | 0.6333 | [0.606, 0.660] | 91.5% | 481.4 | 13331 | 89% |
| mt_p560 | 0.5700 | [0.543, 0.598] | 0.0% | 5.0 | 255 | 2% |
| lbt25_gent | 0.6100 | [0.583, 0.638] | 24.5% | 148.1 | 5483 | 37% |
| lbt25_b2 | 0.5953 | [0.568, 0.621] | 23.6% | 151.8 | 5257 | 35% |
| lbt50_gent | 0.6313 | [0.605, 0.658] | 51.9% | 291.5 | 9189 | 62% |
| lbt50_b2 | 0.6187 | [0.592, 0.645] | 46.8% | 282.4 | 8472 | 57% |
| lbt75_gent | 0.6327 | [0.607, 0.660] | 76.1% | 403.5 | 11148 | 75% |
| lbt75_b2 | 0.6213 | [0.594, 0.647] | 75.2% | 434.8 | 12236 | 82% |

B1 frontier vertices: [('stock280', 167, 0.5393), ('stock560', 200, 0.5513), ('stock1120', 295, 0.556), ('t560', 15386, 0.6253)]; B2 line: [('stock1120', 295, 0.556), ('lbt25_b2', 5257, 0.5953), ('lbt50_b2', 8472, 0.6187), ('lbt75_b2', 12236, 0.6213), ('t1120', 14902, 0.6193)]

**G-ent**: MATCH True (point lbt50, time ratio 0.617), HULL True, GATE False

| Point | Score | − t1120 [CI] | − B1 [CI] | − B2 [CI] | Time ms (% t1120) | time − t1120 ms [CI] | think rate (timed) |
|---|---|---|---|---|---|---|---|
| lbt25 | 0.6100 | -0.009 [-0.029, +0.012] | +0.030 [+0.016, +0.045] | +0.013 [-0.002, +0.029] | 5483 (37%) | -9419 [-11278, -7653] | 24.5% (30%) |
| lbt50 | 0.6313 | +0.012 [-0.007, +0.034] | +0.034 [+0.019, +0.052] | +0.012 [-0.005, +0.030] | 9189 (62%) | -5713 [-7381, -4005] | 51.9% (57%) |
| lbt75 | 0.6327 | +0.013 [-0.006, +0.034] | +0.027 [+0.010, +0.044] | +0.012 [-0.006, +0.031] | 11148 (75%) | -3755 [-5281, -2283] | 76.1% (73%) |

Trained component (G-trn seed-avg − G-ent): not run

Arm pairs (seed-averaged, per-seed means): 

AUROC (thinking beats a2), stage-2 questions: G-ent e2 0.669;  (label rate 0.139)

Timing inversion: think tokens t280 − t1120 +15.5 [+4.2, +26.5], t560 − t1120 -2.9 [-13.6, +7.1]; time t280 − t1120 -227 [-1252, +816] ms, t560 − t1120 +484 [-517, +1492] ms

| Thinking row | Score | think tokens (full rows) | timed think tokens | ms / decoded token | prefill ms | decode ms | time ms |
|---|---|---|---|---|---|---|---|
| t280 | 0.6120 | 546 | 541 | 26.7 | 36 | 14615 | 14675 |
| t560 | 0.6253 | 528 | 552 | 27.5 | 51 | 15289 | 15386 |
| t1120 | 0.6193 | 531 | 527 | 27.6 | 82 | 14699 | 14902 |
| t1120pool6 | 0.4900 | 579 | 613 | 26.8 | 37 | 16663 | 16815 |
| zt_p1120 | nan | nan | 465 | 27.7 | 102 | 13002 | 13331 |

t1120pool6 on its 700: score 0.4900 vs t1120 0.6029, − t1120 -0.113 [-0.151, -0.073]; think tokens − t1120 +35.8 [+14.8, +56.1]; time − t1120 +1913 [+271, +3604] ms

Stage 2 settles (G-ent): {"lbt25": {"unsure_after_stage1": 1145, "stop_at_stage2": 777, "stop_at_stage2_and_a2_right": 467, "share_of_unsure_settled": 0.4078602620087336}, "lbt50": {"unsure_after_stage1": 1145, "stop_at_stage2": 366, "stop_at_stage2_and_a2_right": 239, "share_of_unsure_settled": 0.20873362445414848}, "lbt75": {"unsure_after_stage1": 1145, "stop_at_stage2": 4, "stop_at_stage2_and_a2_right": 3, "share_of_unsure_settled": 0.0026200873362445414}}

Real lbt50 G-ent execution: null

Stage-1/2 features vs stored rows (equal of n): {"eq_a1": 1500, "eq_e1": 1500, "eq_band": 1500, "eq_a2": 1500}; timed batch-1 answers equal to the accuracy rows: {"t280": 76, "t560": 75, "t1120": 80, "zt_p1120": 83}

Generation stats: {"t280": {"no_thought_channel": 14, "unfinished": 1, "hit_cap": 1, "answers_over_8_words": 10, "empty": 1, "mean_think_tokens": 546.4406666666666}, "t560": {"no_thought_channel": 25, "unfinished": 0, "hit_cap": 0, "answers_over_8_words": 6, "empty": 0, "mean_think_tokens": 528.1006666666667}, "t1120": {"no_thought_channel": 27, "unfinished": 0, "hit_cap": 0, "answers_over_8_words": 3, "empty": 0, "mean_think_tokens": 530.9586666666667}, "zt_p1120": {"no_thought_channel": 127, "unfinished": 1, "hit_cap": 1, "answers_over_8_words": 9, "empty": 1, "mean_think_tokens": 477.3086666666667}}

## Gate arms

Not run (discarded by user decision before any gate was trained or scored; thresholds-only gate file: G-ent, B2 and T1 thresholds only).

### All gate arms as cascades, InfographicVQA (seed-averaged; MATCH / HULL / GATE per arm)

| Arm | lbt25 | lbt50 | lbt75 | MATCH | HULL | GATE |
|---|---|---|---|---|---|---|
| gent | 0.6942 (33%) | 0.7119 (53%) | 0.7150 (62%) | False | True | True |

### All gate arms as cascades, DocVQA (seed-averaged; MATCH / HULL / GATE per arm)

| Arm | lbt25 | lbt50 | lbt75 | MATCH | HULL | GATE |
|---|---|---|---|---|---|---|
| gent | 0.8924 (19%) | 0.8952 (31%) | 0.8971 (38%) | False | True | False |

### All gate arms as cascades, ChartQA (seed-averaged; MATCH / HULL / GATE per arm)

| Arm | lbt25 | lbt50 | lbt75 | MATCH | HULL | GATE |
|---|---|---|---|---|---|---|
| gent | 0.6100 (37%) | 0.6313 (62%) | 0.6327 (75%) | True | True | False |

## Thinking-skip control (InfographicVQA, 700 questions; reported, no verdict)

| Row | Thought channel | Think tokens | Score |
|---|---|---|---|
| t1120 | 85.7% | 294 | 0.7141 |
| ctl_rep | 42.7% | 175 | 0.7009 |
| zt_p1120 | 45.4% | 180 | 0.7133 |
| ctl_rand | 63.4% | 250 | 0.7107 |

## Refiner and thinking at budget 280 (InfographicVQA, 700 questions; reported only, 2026-11-21 entry)

```
{
 "n": 700,
 "t280inj": {
  "score": 0.6002248522148467,
  "think_tokens": 365.55285714285714,
  "skip_rate": 0.08714285714285719
 },
 "t280ref": {
  "score": 0.5964304844483781,
  "think_tokens": 347.72,
  "skip_rate": 0.07857142857142863
 },
 "ref_minus_inj": {
  "think_tokens": [
   -17.832857142857144,
   -34.885799221928046,
   -1.9213168357948762
  ],
  "skip_rate": [
   -0.008571428571428572,
   -0.023352451365690707,
   0.0056421479343179105
  ],
  "score": [
   -0.003794367766468521,
   -0.028977042863730606,
   0.022109414107940074
  ]
 }
}
```

Check before the rows (thinking off, this path vs stored F19 predictions): {"refcheck_b.json": {"n": 20, "f19_file_sha256": "7d5ae57a5f02e6d2cde480da4c3a9a92d9a4c570144f18bf43f9401d2788ecfa", "n280inj_eq_f19_stock": 18, "n280ref_eq_f19_conv:0": 20, "refiner": {"ckpt": "/workspace/ckpt/conv_0_final.pt", "sha256": "c5e28e3e40040b2b4da7964ab18993525bcaa8d71642656d864d79950bf7f356", "spec": "conv:0", "arch": "conv", "params": 1414528}}}

Rendered prompts:

```
{
 "t1120": "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n<|image|>What is the total?\nAnswer the question using a single word or phrase.<turn|>\n<|turn>model\n",
 "zt_p1120 (iii)": "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n<|image|>What is the total?\nAnswer the question using a single word or phrase.<turn|>\n<|turn>model\n<turn|>\n<|turn>user\n<|image|>What is the total?\nAnswer the question using a single word or phrase.<turn|>\n<|turn>model\n",
 "ctl_rep (ii)": "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n<|image|>What is the total?\nAnswer the question using a single word or phrase.<turn|>\n<|turn>model\n<turn|>\n<|turn>user\nWhat is the total?\nAnswer the question using a single word or phrase.<turn|>\n<|turn>model\n",
 "chartqa_text": "What is the total?\nAnswer the question with a single word."
}
```

## Missing rows

```
{"InfographicVQA": {"t280": 0, "t560": 0, "t1120": 0, "zt_p1120": 0, "feat": 0}, "DocVQA": {"t280": 0, "t560": 0, "t1120": 0, "zt_p1120": 0, "feat": 0}, "ChartQA": {"t280": 0, "t560": 0, "t1120": 0, "zt_p1120": 0, "feat": 0}}
```

## Inputs (sha256)

```
{
 "samples": "fe16888444b3086784c72495de938839b4cb1dc8ed81d2427ba7ce27e23e4976",
 "timing": "4b071c79823429deaa59c90d784722caadd16ca764c55520eef601bff63fdb58",
 "feat_a.jsonl": "c64d4b7750c679a2c4778aabe02feb9ec38d3a405420bcdafb0b681e993324de",
 "preds_b.jsonl": "259879a342ede446d42c4dea8dd68147916b479ee5024296ccfd9b15219c2333"
}
```