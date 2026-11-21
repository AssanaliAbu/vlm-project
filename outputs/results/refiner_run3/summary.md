# Verdicts (rules fixed before results)

- Second pass: not proposed (CNN val KL still falling at rung(s) none)
- Rung 140: DATA HELPS: more data and more optimiser steps help (about 3,400 steps vs 499) (CNN 28k best-val minus same-batch 4k final, CI lower bounds: InfographicVQA +0.0093, DocVQA +0.0064)
  - sensitivity (near-duplicate questions removed): same verdict (lower bounds +0.0093 / +0.0064)
  - follow-up to PROPOSE (not part of this run): a 4k multi-pass control with equal optimiser steps at rung 140
  - Transformer, reported without a verdict: 28k - 4k CI lower bounds -0.0032 / -0.0012
- Rung 280: more data does not help at this rung (CNN 28k best-val minus same-batch 4k final, CI lower bounds: InfographicVQA -0.0032, DocVQA +0.0031)
  - sensitivity (near-duplicate questions removed): same verdict (lower bounds -0.0032 / +0.0029)
  - Transformer, reported without a verdict: 28k - 4k CI lower bounds +0.0052 / -0.0071
- Gap closed, rung 140, CNN 28k best-val: InfographicVQA 27.9%, DocVQA 39.2%, gain CIs exclude 0: True -> small
- Gap closed, rung 140, Transformer 28k best-val: InfographicVQA 4.8%, DocVQA 14.8%, gain CIs exclude 0: False -> small
- Gap closed, rung 280, CNN 28k best-val: InfographicVQA 24.3%, DocVQA 39.5%, gain CIs exclude 0: True -> small
- Gap closed, rung 280, Transformer 28k best-val: InfographicVQA 1.8%, DocVQA 4.1%, gain CIs exclude 0: False -> small
- Gap-closed rule (run 2's, unchanged): neither STRONG nor MODERATE

# Refiner run 3 summary (28k mix)

Split: manifest sha256 `6fcbeda25418c17fb8221bb325c79ff067e838d88eaf707f1b34c64be4eed4bf`, 27272 training rows (sha `11658c4f309c5b5f`), 1000 held-out rows from 722 images (sha `89d757aeadb6a3d2`); dropped from training: 45 rows near an evaluation image, 5 near a held-out image; per source: infographic_vqa train 9563 / held-out 350 (quota 350); docvqa train 9559 / held-out 350 (quota 350); chartqa train 4052 / held-out 150 (quota 150); textvqa train 4098 / held-out 150 (quota 150)
Near-duplicate counts (rows within 4 / 8 / 12 bits): {"train_rows_vs_eval_file": {"Lin-Chen/MMStar:val:val": {"4": 0, "8": 0, "12": 0}, "lmms-lab/DocVQA:InfographicVQA:validation + lmms-lab/DocVQA:DocVQA:validation": {"4": 3, "8": 7, "12": 19}, "echo840/OCRBench:default:test": {"4": 0, "8": 8, "12": 44}, "lmms-lab-encoder/ChartQA:default:test": {"4": 4, "8": 139, "12": 367}, "lmms-lab-encoder/POPE:default:test": {"4": 0, "8": 0, "12": 0}, "lmms-lab-encoder/ai2d:default:test": {"4": 0, "8": 0, "12": 0}, "lmms-lab-encoder/textvqa:default:validation": {"4": 0, "8": 0, "12": 0}}, "base_rows_vs_eval_file": {"Lin-Chen/MMStar:val:val": {"4": 0, "8": 0, "12": 0}, "lmms-lab/DocVQA:InfographicVQA:validation + lmms-lab/DocVQA:DocVQA:validation": {"4": 3, "8": 3, "12": 5}, "echo840/OCRBench:default:test": {"4": 0, "8": 4, "12": 10}, "lmms-lab-encoder/ChartQA:default:test": {"4": 4, "8": 23, "12": 54}, "lmms-lab-encoder/POPE:default:test": {"4": 0, "8": 0, "12": 0}, "lmms-lab-encoder/ai2d:default:test": {"4": 0, "8": 0, "12": 0}, "lmms-lab-encoder/textvqa:default:validation": {"4": 0, "8": 0, "12": 0}}, "train_rows_vs_held_out": {"4": 0, "8": 18, "12": 67}}

## Training and held-out validation KL

- rung 140 (teacher 560): 27256 rows, 3407 steps, warm-up 136, 3.286 samples/s (last session, training only), peak 20.2 GB, git cb636fa, env {"torch": "2.8.0+cu128", "transformers": "5.15.0", "datasets": "5.2.0", "modeling_gemma4_sha256": "a0a5aaaeb61430bca1d13f3e8aed0bafb0d2ee9bef05135e16e7c84d7084db2c", "python": "3.12.3"}, resumed 0 time(s); params conv:0 1,414,528, conv:1 1,414,528, conv:2 1,414,528, attn:0 1,424,064, attn:1 1,424,064, attn:2 1,424,064; checks {"suffix_vs_full": {"teacher_kl": 5.835223419126123e-06, "teacher_argmax_agree": 1.0, "student_kl": 0.0001245470339199528, "student_argmax_agree": 1.0, "teacher_max_abs_dlogit": 0.4375, "student_max_abs_dlogit": 0.375}, "step0": {"arms_vs_stock_tokens_max_abs": 0.0, "arms_vs_stock_logits_max_abs": 0.0, "batched_injected_vs_untouched_max_abs_dlogit": 0.5, "same_argmax": true, "student_token_grid": [13, 10], "teacher_input_len": 550, "student_input_len": 160}}

| Arm (rung 140) | val KL step 0 | best step | best val KL | final val KL |
|---|---|---|---|---|
| conv:0 | 0.6569 | 3407 | 0.5098 | 0.5098 |
| conv:1 | 0.6569 | 3207 | 0.5063 | 0.5077 |
| conv:2 | 0.6569 | 2605 | 0.5054 | 0.5070 |
| attn:0 | 0.6569 | 3407 | 0.5766 | 0.5766 |
| attn:1 | 0.6569 | 3407 | 0.5867 | 0.5867 |
| attn:2 | 0.6569 | 3407 | 0.5392 | 0.5392 |
| 4k/attn:0 (4k final, reference) | | | | 0.6127 |
| 4k/attn:1 (4k final, reference) | | | | 0.5999 |
| 4k/attn:2 (4k final, reference) | | | | 0.5984 |
| 4k/conv:0 (4k final, reference) | | | | 0.5600 |
| 4k/conv:1 (4k final, reference) | | | | 0.5519 |
| 4k/conv:2 (4k final, reference) | | | | 0.5482 |

- CNN seed-mean val KL, last two points 0.5079 vs the two before 0.5129 (+0.97% relative): not falling by > 1%

- rung 280 (teacher 1120): 27256 rows, 3407 steps, warm-up 136, 1.571 samples/s (last session, training only), peak 19.0 GB, git cb636fa, env {"torch": "2.8.0+cu128", "transformers": "5.15.0", "datasets": "5.2.0", "modeling_gemma4_sha256": "a0a5aaaeb61430bca1d13f3e8aed0bafb0d2ee9bef05135e16e7c84d7084db2c", "python": "3.12.3"}, resumed 0 time(s); params conv:0 1,414,528, conv:1 1,414,528, conv:2 1,414,528, attn:0 1,424,064, attn:1 1,424,064, attn:2 1,424,064; checks {"suffix_vs_full": {"teacher_kl": 2.341677372896811e-06, "teacher_argmax_agree": 1.0, "student_kl": 0.0003533563867677003, "student_argmax_agree": 1.0, "teacher_max_abs_dlogit": 0.4375, "student_max_abs_dlogit": 0.5}, "step0": {"arms_vs_stock_tokens_max_abs": 0.0, "arms_vs_stock_logits_max_abs": 0.0, "batched_injected_vs_untouched_max_abs_dlogit": 0.5, "same_argmax": true, "student_token_grid": [19, 14], "teacher_input_len": 1132, "student_input_len": 296}}

| Arm (rung 280) | val KL step 0 | best step | best val KL | final val KL |
|---|---|---|---|---|
| conv:0 | 0.3397 | 3407 | 0.2624 | 0.2624 |
| conv:1 | 0.3397 | 3207 | 0.2546 | 0.2564 |
| conv:2 | 0.3397 | 3006 | 0.2624 | 0.2667 |
| attn:0 | 0.3397 | 3407 | 0.3389 | 0.3389 |
| attn:1 | 0.3397 | 3407 | 0.3290 | 0.3290 |
| attn:2 | 0.3397 | 0 | 0.3397 | 0.3504 |
| 4k/attn:0 (4k final, reference) | | | | 0.3221 |
| 4k/attn:1 (4k final, reference) | | | | 0.3335 |
| 4k/attn:2 (4k final, reference) | | | | 0.3552 |
| 4k/conv:0 (4k final, reference) | | | | 0.2814 |
| 4k/conv:1 (4k final, reference) | | | | 0.2836 |
| 4k/conv:2 (4k final, reference) | | | | 0.2814 |

- CNN seed-mean val KL, last two points 0.2611 vs the two before 0.2624 (+0.50% relative): not falling by > 1%

## Main evaluation (InfographicVQA val first 2,000; DocVQA val every 2nd, first 2,000)

### rung 140, InfographicVQA

- CNN 28k best-val (rung140, n = 2000, stock-140 0.3419, seeds used 3; source rung140): gain +0.0319 [+0.0197, +0.0445]; seed gains s0 +0.0281, s1 +0.0404, s2 +0.0272 (spread 0.0132); best steps [3407, 3207, 2605]
  - 28k final checkpoints (reported, no verdict): gain +0.0316 [+0.0194, +0.0442]; seed gains s0 +0.0281, s1 +0.0358, s2 +0.0310
  - 4k final, same batch (n seeds 3): gain +0.0147 [+0.0042, +0.0257]; seed gains s0 +0.0145, s1 +0.0114, s2 +0.0182
  - 28k minus 4k (same batch, paired): +0.0172 [+0.0093, +0.0253]; per-seed differences s0 +0.0136, s1 +0.0290, s2 +0.0090
  - sensitivity: without the 0 questions whose image is within 4 bits of a training image: +0.0172 [+0.0093, +0.0253]
  - (information only) run-2 predictions of the same 4k checkpoints, other batch: gain +0.0168 [+0.0063, +0.0278]; question sets identical; stored content differs on 0 questions; stock predictions agree on 98.2%
  - gap closed (stock-280 0.4565): 27.9% [18.0%, 38.5%]
- Transformer 28k best-val (rung140, n = 2000, stock-140 0.3419, seeds used 3; source rung140): gain +0.0055 [-0.0074, +0.0183]; seed gains s0 -0.0009, s1 +0.0047, s2 +0.0127 (spread 0.0135); best steps [3407, 3407, 3407]
  - 28k final checkpoints (reported, no verdict): gain +0.0055 [-0.0074, +0.0183]; seed gains s0 -0.0009, s1 +0.0047, s2 +0.0127
  - 4k final, same batch (n seeds 3): gain -0.0007 [-0.0127, +0.0112]; seed gains s0 -0.0168, s1 +0.0108, s2 +0.0040
  - 28k minus 4k (same batch, paired): +0.0062 [-0.0032, +0.0154]; per-seed differences s0 +0.0160, s1 -0.0061, s2 +0.0087
  - sensitivity: without the 0 questions whose image is within 4 bits of a training image: +0.0062 [-0.0032, +0.0154]
  - gap closed (stock-280 0.4565): 4.8% [-6.8%, 15.0%]
- CNN minus Transformer at 28k (two jobs, difference of gains (question sets identical; stored content differs on 0 questions; stock predictions agree on 100.0%)): +0.0264 [+0.0164, +0.0363]; larger seed spread 0.0135 -> difference holds (CI excludes 0, above the seed spread)

### rung 140, DocVQA

- CNN 28k best-val (rung140, n = 2000, stock-140 0.6398, seeds used 3; source rung140): gain +0.0537 [+0.0402, +0.0671]; seed gains s0 +0.0530, s1 +0.0614, s2 +0.0468 (spread 0.0145); best steps [3407, 3207, 2605]
  - 28k final checkpoints (reported, no verdict): gain +0.0535 [+0.0396, +0.0672]; seed gains s0 +0.0530, s1 +0.0564, s2 +0.0510
  - 4k final, same batch (n seeds 3): gain +0.0403 [+0.0285, +0.0525]; seed gains s0 +0.0403, s1 +0.0364, s2 +0.0441
  - 28k minus 4k (same batch, paired): +0.0135 [+0.0064, +0.0201]; per-seed differences s0 +0.0127, s1 +0.0249, s2 +0.0027
  - sensitivity: without the 2 questions whose image is within 4 bits of a training image: +0.0135 [+0.0064, +0.0206]
  - (information only) run-2 predictions of the same 4k checkpoints, other batch: gain +0.0421 [+0.0308, +0.0543]; question sets identical; stored content differs on 0 questions; stock predictions agree on 98.4%
  - gap closed (stock-280 0.7768): 39.2% [30.0%, 47.9%]
- Transformer 28k best-val (rung140, n = 2000, stock-140 0.6398, seeds used 3; source rung140): gain +0.0203 [+0.0067, +0.0344]; seed gains s0 +0.0154, s1 +0.0225, s2 +0.0230 (spread 0.0076); best steps [3407, 3407, 3407]
  - 28k final checkpoints (reported, no verdict): gain +0.0203 [+0.0067, +0.0344]; seed gains s0 +0.0154, s1 +0.0225, s2 +0.0230
  - 4k final, same batch (n seeds 3): gain +0.0129 [+0.0003, +0.0257]; seed gains s0 +0.0057, s1 +0.0140, s2 +0.0191
  - 28k minus 4k (same batch, paired): +0.0074 [-0.0012, +0.0164]; per-seed differences s0 +0.0097, s1 +0.0085, s2 +0.0039
  - sensitivity: without the 2 questions whose image is within 4 bits of a training image: +0.0072 [-0.0015, +0.0164]
  - gap closed (stock-280 0.7768): 14.8% [4.9%, 24.4%]
- CNN minus Transformer at 28k (two jobs, difference of gains (question sets identical; stored content differs on 0 questions; stock predictions agree on 100.0%)): +0.0334 [+0.0237, +0.0430]; larger seed spread 0.0145 -> difference holds (CI excludes 0, above the seed spread)

### rung 280, InfographicVQA

- CNN 28k best-val (rung280, n = 2000, stock-280 0.4584, seeds used 3; source rung280): gain +0.0224 [+0.0115, +0.0330]; seed gains s0 +0.0259, s1 +0.0245, s2 +0.0167 (spread 0.0092); best steps [3407, 3207, 3006]
  - 28k final checkpoints (reported, no verdict): gain +0.0244 [+0.0137, +0.0347]; seed gains s0 +0.0259, s1 +0.0251, s2 +0.0223
  - 4k final, same batch (n seeds 3): gain +0.0191 [+0.0089, +0.0295]; seed gains s0 +0.0196, s1 +0.0210, s2 +0.0168
  - 28k minus 4k (same batch, paired): +0.0032 [-0.0032, +0.0095]; per-seed differences s0 +0.0063, s1 +0.0035, s2 -0.0002
  - sensitivity: without the 0 questions whose image is within 4 bits of a training image: +0.0032 [-0.0032, +0.0095]
  - (information only) run-2 predictions of the same 4k checkpoints, other batch: gain +0.0191 [+0.0089, +0.0295]; question sets identical; stored content differs on 0 questions; stock predictions agree on 100.0%
  - gap closed (stock-560 0.5505): 24.3% [13.2%, 35.1%]
- Transformer 28k best-val (rung280, n = 2000, stock-280 0.4584, seeds used 3; source rung280): gain +0.0017 [-0.0070, +0.0105]; seed gains s0 +0.0014, s1 +0.0037, s2 +0.0000 (spread 0.0037); best steps [3407, 3407, 0]
  - 28k final checkpoints (reported, no verdict): gain +0.0034 [-0.0090, +0.0168]; seed gains s0 +0.0014, s1 +0.0037, s2 +0.0052
  - 4k final, same batch (n seeds 3): gain -0.0134 [-0.0258, -0.0007]; seed gains s0 -0.0153, s1 -0.0120, s2 -0.0128
  - 28k minus 4k (same batch, paired): +0.0151 [+0.0052, +0.0249]; per-seed differences s0 +0.0167, s1 +0.0156, s2 +0.0128
  - sensitivity: without the 0 questions whose image is within 4 bits of a training image: +0.0151 [+0.0052, +0.0249]
  - gap closed (stock-560 0.5505): 1.8% [-8.6%, 11.1%]
- CNN minus Transformer at 28k (two jobs, difference of gains (question sets identical; stored content differs on 0 questions; stock predictions agree on 100.0%)): +0.0207 [+0.0115, +0.0298]; larger seed spread 0.0092 -> difference holds (CI excludes 0, above the seed spread)

### rung 280, DocVQA

- CNN 28k best-val (rung280, n = 2000, stock-280 0.7763, seeds used 3; source rung280): gain +0.0273 [+0.0176, +0.0371]; seed gains s0 +0.0285, s1 +0.0257, s2 +0.0278 (spread 0.0027); best steps [3407, 3207, 3006]
  - 28k final checkpoints (reported, no verdict): gain +0.0303 [+0.0203, +0.0400]; seed gains s0 +0.0285, s1 +0.0294, s2 +0.0329
  - 4k final, same batch (n seeds 3): gain +0.0198 [+0.0103, +0.0291]; seed gains s0 +0.0254, s1 +0.0129, s2 +0.0211
  - 28k minus 4k (same batch, paired): +0.0075 [+0.0031, +0.0123]; per-seed differences s0 +0.0031, s1 +0.0129, s2 +0.0066
  - sensitivity: without the 2 questions whose image is within 4 bits of a training image: +0.0076 [+0.0029, +0.0122]
  - (information only) run-2 predictions of the same 4k checkpoints, other batch: gain +0.0198 [+0.0103, +0.0291]; question sets identical; stored content differs on 0 questions; stock predictions agree on 100.0%
  - gap closed (stock-560 0.8454): 39.5% [27.2%, 52.0%]
- Transformer 28k best-val (rung280, n = 2000, stock-280 0.7763, seeds used 3; source rung280): gain +0.0029 [-0.0055, +0.0105]; seed gains s0 +0.0014, s1 +0.0072, s2 +0.0000 (spread 0.0072); best steps [3407, 3407, 0]
  - 28k final checkpoints (reported, no verdict): gain +0.0049 [-0.0072, +0.0162]; seed gains s0 +0.0014, s1 +0.0072, s2 +0.0061
  - 4k final, same batch (n seeds 3): gain +0.0026 [-0.0086, +0.0131]; seed gains s0 -0.0041, s1 +0.0043, s2 +0.0076
  - 28k minus 4k (same batch, paired): +0.0003 [-0.0071, +0.0079]; per-seed differences s0 +0.0055, s1 +0.0029, s2 -0.0076
  - sensitivity: without the 2 questions whose image is within 4 bits of a training image: +0.0003 [-0.0074, +0.0076]
  - gap closed (stock-560 0.8454): 4.1% [-8.9%, 14.4%]
- CNN minus Transformer at 28k (two jobs, difference of gains (question sets identical; stored content differs on 0 questions; stock predictions agree on 100.0%)): +0.0245 [+0.0168, +0.0322]; larger seed spread 0.0072 -> difference holds (CI excludes 0, above the seed spread)

## Never trained on (OCRBench, AI2D, MMStar, POPE): reported without a verdict, evidence on the adaptation question only

### rung 140, OCRBench: n = 1000, stock-140 0.7000

- CNN 28k (seeds 3): gain +0.0170 [+0.0013, +0.0340]; seed gains s0 +0.0170, s1 +0.0240, s2 +0.0100 (spread 0.0140)
  - 4k (run 2 Run A, other batch): gain +0.0220 [+0.0070, +0.0377]; 28k minus 4k -0.0050 [-0.0157, +0.0063]; question sets identical; stored content differs on 0 questions; stock predictions agree on 87.8%
- Transformer 28k (seeds 3): gain -0.0350 [-0.0523, -0.0157]; seed gains s0 -0.0440, s1 -0.0340, s2 -0.0270 (spread 0.0170)
  - 4k (run-1 checkpoints, run 2 step 3a, other batch): gain -0.0087 [-0.0247, +0.0083]; 28k minus 4k -0.0263 [-0.0407, -0.0130]; question sets identical; stored content differs on 0 questions; stock predictions agree on 87.9%
- CNN minus Transformer at 28k: +0.0520 [+0.0383, +0.0657]

### rung 140, AI2D: n = 1544, stock-140 0.7189

- CNN 28k (seeds 3): gain -0.0039 [-0.0147, +0.0076]; seed gains s0 +0.0006, s1 -0.0039, s2 -0.0084 (spread 0.0091)
  - 4k (run 2 Run A, other batch): gain -0.0000 [-0.0101, +0.0106]; 28k minus 4k -0.0039 [-0.0117, +0.0045]; question sets identical; stored content differs on 0 questions; stock predictions agree on 98.6%
- Transformer 28k (seeds 3): gain -0.0175 [-0.0320, -0.0028]; seed gains s0 -0.0259, s1 -0.0104, s2 -0.0162 (spread 0.0155)
  - 4k (run-1 checkpoints, run 2 step 3a, other batch): gain -0.0123 [-0.0250, +0.0004]; 28k minus 4k -0.0052 [-0.0158, +0.0052]; question sets identical; stored content differs on 0 questions; stock predictions agree on 98.9%
- CNN minus Transformer at 28k: +0.0136 [+0.0017, +0.0257]

### rung 140, MMStar: n = 1500, stock-140 0.3313

- CNN 28k (seeds 3): gain -0.0000 [-0.0149, +0.0149]; seed gains s0 +0.0060, s1 +0.0000, s2 -0.0060 (spread 0.0120)
  - 4k (run 2 Run A, other batch): gain +0.0096 [-0.0033, +0.0238]; 28k minus 4k -0.0096 [-0.0187, -0.0007]; question sets identical; stored content differs on 0 questions; stock predictions agree on 94.1%
- Transformer 28k (seeds 3): gain -0.0136 [-0.0291, +0.0022]; seed gains s0 -0.0160, s1 -0.0167, s2 -0.0080 (spread 0.0087)
  - 4k (run-1 checkpoints, run 2 step 3a, other batch): gain -0.0067 [-0.0213, +0.0080]; 28k minus 4k -0.0069 [-0.0178, +0.0040]; question sets identical; stored content differs on 0 questions; stock predictions agree on 94.4%
- CNN minus Transformer at 28k: +0.0136 [+0.0013, +0.0258]

### rung 140, POPE: n = 1800, stock-140 0.8478

- CNN 28k (seeds 3): gain -0.0015 [-0.0109, +0.0087]; seed gains s0 +0.0033, s1 -0.0061, s2 -0.0017 (spread 0.0094)
  - 4k (run 2 Run A, other batch): gain -0.0156 [-0.0243, -0.0068]; 28k minus 4k +0.0141 [+0.0057, +0.0224]; question sets identical; stored content differs on 0 questions; stock predictions agree on 99.7%
- Transformer 28k (seeds 3): gain -0.0117 [-0.0226, -0.0007]; seed gains s0 -0.0206, s1 -0.0044, s2 -0.0100 (spread 0.0161)
  - 4k (run-1 checkpoints, run 2 step 3a, other batch): gain -0.0083 [-0.0191, +0.0028]; 28k minus 4k -0.0033 [-0.0119, +0.0050]; question sets identical; stored content differs on 0 questions; stock predictions agree on 99.9%
- CNN minus Transformer at 28k: +0.0102 [+0.0015, +0.0187]

### rung 280, OCRBench: n = 1000, stock-280 0.7580

- CNN 28k (seeds 3): gain -0.0017 [-0.0137, +0.0107]; seed gains s0 +0.0020, s1 +0.0010, s2 -0.0080 (spread 0.0100)
  - 4k (run 2 Run A, other batch): gain -0.0000 [-0.0123, +0.0120]; 28k minus 4k -0.0017 [-0.0100, +0.0067]; question sets identical; stored content differs on 0 questions; stock predictions agree on 88.9%
- Transformer 28k (seeds 3): gain -0.0300 [-0.0417, -0.0187]; seed gains s0 -0.0450, s1 -0.0450, s2 +0.0000 (spread 0.0450)
  - 4k (run-1 checkpoints, run 2 step 3a, other batch): gain -0.0317 [-0.0470, -0.0177]; 28k minus 4k +0.0017 [-0.0090, +0.0127]; question sets identical; stored content differs on 0 questions; stock predictions agree on 88.9%
- CNN minus Transformer at 28k: +0.0283 [+0.0173, +0.0397]

### rung 280, AI2D: n = 1544, stock-280 0.7293

- CNN 28k (seeds 3): gain -0.0030 [-0.0134, +0.0073]; seed gains s0 -0.0052, s1 -0.0006, s2 -0.0032 (spread 0.0045)
  - 4k (run 2 Run A, other batch): gain +0.0022 [-0.0078, +0.0123]; 28k minus 4k -0.0052 [-0.0127, +0.0026]; question sets identical; stored content differs on 0 questions; stock predictions agree on 99.2%
- Transformer 28k (seeds 3): gain -0.0199 [-0.0289, -0.0097]; seed gains s0 -0.0278, s1 -0.0317, s2 +0.0000 (spread 0.0317)
  - 4k (run-1 checkpoints, run 2 step 3a, other batch): gain -0.0164 [-0.0283, -0.0041]; 28k minus 4k -0.0035 [-0.0123, +0.0063]; question sets identical; stored content differs on 0 questions; stock predictions agree on 99.5%
- CNN minus Transformer at 28k: +0.0168 [+0.0071, +0.0276]

### rung 280, MMStar: n = 1500, stock-280 0.3580

- CNN 28k (seeds 3): gain -0.0033 [-0.0156, +0.0089]; seed gains s0 +0.0007, s1 -0.0080, s2 -0.0027 (spread 0.0087)
  - 4k (run 2 Run A, other batch): gain +0.0060 [-0.0051, +0.0173]; 28k minus 4k -0.0093 [-0.0176, -0.0013]; question sets identical; stored content differs on 0 questions; stock predictions agree on 95.1%
- Transformer 28k (seeds 3): gain -0.0244 [-0.0360, -0.0136]; seed gains s0 -0.0340, s1 -0.0393, s2 +0.0000 (spread 0.0393)
  - 4k (run-1 checkpoints, run 2 step 3a, other batch): gain -0.0276 [-0.0407, -0.0149]; 28k minus 4k +0.0031 [-0.0069, +0.0133]; question sets identical; stored content differs on 0 questions; stock predictions agree on 96.5%
- CNN minus Transformer at 28k: +0.0211 [+0.0098, +0.0331]

### rung 280, POPE: n = 1800, stock-280 0.8533

- CNN 28k (seeds 3): gain +0.0013 [-0.0076, +0.0102]; seed gains s0 -0.0011, s1 +0.0039, s2 +0.0011 (spread 0.0050)
  - 4k (run 2 Run A, other batch): gain +0.0094 [+0.0007, +0.0174]; 28k minus 4k -0.0081 [-0.0141, -0.0024]; question sets identical; stored content differs on 0 questions; stock predictions agree on 99.8%
- Transformer 28k (seeds 3): gain -0.0039 [-0.0115, +0.0039]; seed gains s0 -0.0111, s1 -0.0006, s2 +0.0000 (spread 0.0111)
  - 4k (run-1 checkpoints, run 2 step 3a, other batch): gain -0.0041 [-0.0135, +0.0052]; 28k minus 4k +0.0002 [-0.0070, +0.0083]; question sets identical; stored content differs on 0 questions; stock predictions agree on 99.8%
- CNN minus Transformer at 28k: +0.0052 [-0.0026, +0.0126]

Note: the 28k checkpoints are leak-checked only against the eight evaluation sets of this run; do not evaluate them on other benchmarks without a new check (rule amendment D2 v).

