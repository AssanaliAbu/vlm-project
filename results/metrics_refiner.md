# Refiner accuracy (report Table 1 and Section "Refiner Accuracy")

ANLS on the 2,000-question validation subsets (InfographicVQA first 2,000; DocVQA every second question, first 2,000), mean of three seeds, converged checkpoints (lowest held-out KL over both training phases). Recomputed from the tracked per-question prediction files with the statistics of `scripts/96_refiner4_summary.py` (paired bootstrap over questions, 2,000 resamples, `numpy.random.default_rng(0)`), and checked against the stored `outputs/results/refiner_run4/rung{140,280}/summary.md`. The next-budget row comes from a separate run on the same questions (`outputs/results/refiner_run2/stock_next/`).

## Table 1

| Row | Budget 140 InfoVQA | Budget 140 DocVQA | Budget 280 InfoVQA | Budget 280 DocVQA |
|---|---|---|---|---|
| Stock, same budget | 0.342 | 0.640 | 0.458 | 0.776 |
| CNN | 0.377 | 0.699 | 0.480 | 0.805 |
| Transformer | 0.357 | 0.679 | 0.475 | 0.791 |
| Stock, next budget | 0.457 | 0.777 | 0.551 | 0.845 |

## Gains, gap closed and CNN minus Transformer (points of ANLS x 100, 95% interval)

| Row | Budget 140 InfoVQA | Budget 140 DocVQA | Budget 280 InfoVQA | Budget 280 DocVQA |
|---|---|---|---|---|
| CNN minus stock | +3.5 [+2.3, +4.7] | +5.9 [+4.5, +7.2] | +2.2 [+1.1, +3.3] | +2.8 [+1.8, +3.9] |
| Transformer minus stock | +1.5 [+0.3, +2.8] | +3.9 [+2.6, +5.3] | +1.7 [+0.5, +2.9] | +1.5 [+0.4, +2.6] |
| CNN minus Transformer | +2.0 [+1.0, +2.9] | +2.0 [+1.1, +2.9] | +0.5 [-0.5, +1.4] | +1.3 [+0.6, +2.1] |
| CNN share of the gap closed (%) | 30.4 [21.1, 40.7] | 42.9 [33.9, 52.0] | 23.6 [12.1, 34.3] | 40.9 [29.0, 53.2] |
| Transformer share of the gap closed (%) | 13.3 [2.7, 23.7] | 28.5 [19.4, 37.8] | 18.1 [5.8, 30.0] | 21.8 [5.8, 35.2] |

Gap closed = (A_refiner - A_R) / (A_2R - A_R) on the same questions (mean of three seeds).

## Continued training (converged minus one-pass checkpoint, same batch, points)

| Row | Budget 140 InfoVQA | Budget 140 DocVQA | Budget 280 InfoVQA | Budget 280 DocVQA |
|---|---|---|---|---|
| CNN | +0.3 [-0.1, +0.6] | +0.5 [+0.2, +0.8] | +0.1 [-0.1, +0.3] | -0.0 [-0.2, +0.1] |
| Transformer | +1.0 [+0.2, +1.8] | +1.9 [+1.2, +2.6] | +1.5 [+0.7, +2.3] | +1.2 [+0.6, +1.8] |

## Refiner call time (median ms of the GPU-synchronised call, converged checkpoints, seeds 0 / 1 / 2)

| Budget | GPU | Refiner | median ms |
|---|---|---|---|
| 140 | NVIDIA RTX PRO 4500 Blackwell Server Edition | CNN | 0.28 / 0.17 / 0.16 |
| 140 | NVIDIA RTX PRO 4500 Blackwell Server Edition | Transformer | 0.52 / 0.34 / 0.32 |
| 280 | NVIDIA GeForce RTX 5090 | CNN | 0.33 / 0.25 / 0.24 |
| 280 | NVIDIA GeForce RTX 5090 | Transformer | 0.64 / 0.51 / 0.49 |

## More data: one pass on 27k rows minus one pass on 4k rows, CNN (refiner run 3, an earlier evaluation batch, points)

| Budget 140 InfoVQA | Budget 140 DocVQA | Budget 280 InfoVQA | Budget 280 DocVQA |
|---|---|---|---|
| +1.7 [+0.9, +2.5] | +1.3 [+0.6, +2.0] | +0.3 [-0.3, +0.9] | +0.8 [+0.3, +1.2] |

Source: `outputs/results/refiner_run3/eval/rung{140,280}/preds_*.jsonl` (rows `28k/conv:*` and `4k/conv:*`).

## Unseen datasets (report Section "Refiner on Unseen Datasets"; gain over stock, points)

Budget 140: converged checkpoints (run 4). Budget 280: one-pass checkpoints (run 3; one Transformer seed equals stock).

| Budget | Checkpoint | Dataset | Refiner | Stock | Gain [95% CI] | Significant |
|---|---|---|---|---|---|---|
| 140 | converged | OCRBench | CNN | 0.6950 | +2.8 [+1.2, +4.5] | yes |
| 140 | converged | OCRBench | Transformer | 0.6950 | -1.1 [-2.7, +0.6] | no |
| 140 | converged | AI2D | CNN | 0.7209 | -0.4 [-1.4, +0.7] | no |
| 140 | converged | AI2D | Transformer | 0.7209 | -1.2 [-2.5, +0.2] | no |
| 140 | converged | MMStar | CNN | 0.3327 | +0.3 [-1.2, +1.7] | no |
| 140 | converged | MMStar | Transformer | 0.3327 | -0.6 [-2.2, +0.9] | no |
| 140 | converged | POPE | CNN | 0.8511 | -0.8 [-1.8, +0.3] | no |
| 140 | converged | POPE | Transformer | 0.8511 | -1.6 [-2.7, -0.6] | yes |
| 280 | one pass | OCRBench | CNN | 0.7580 | -0.2 [-1.4, +1.1] | no |
| 280 | one pass | OCRBench | Transformer | 0.7580 | -3.0 [-4.2, -1.9] | yes |
| 280 | one pass | AI2D | CNN | 0.7293 | -0.3 [-1.3, +0.7] | no |
| 280 | one pass | AI2D | Transformer | 0.7293 | -2.0 [-2.9, -1.0] | yes |
| 280 | one pass | MMStar | CNN | 0.3580 | -0.3 [-1.6, +0.9] | no |
| 280 | one pass | MMStar | Transformer | 0.3580 | -2.4 [-3.6, -1.4] | yes |
| 280 | one pass | POPE | CNN | 0.8533 | +0.1 [-0.8, +1.0] | no |
| 280 | one pass | POPE | Transformer | 0.8533 | -0.4 [-1.1, +0.4] | no |

Sources: `outputs/results/refiner_run3/transfer/rung280`, `outputs/results/refiner_run4/rung140/transfer/rung140`
