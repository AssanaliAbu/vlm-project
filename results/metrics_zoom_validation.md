# Gated zoom on the full validation sets (report Fig. 2 and Section "Gated Zoom at Equal Time")

Source: `outputs/results/paper_p1/summary.json` (scheme c: bootstrap over images, binding). Times: mean over 300 timed questions per set of the median of 3 runs, time to first token as % of stock 1120 on the same device. Margin = ANLS minus the stock line interpolated at the point's time. Zoom points: thresholds set for zoom rates of 25, 50 and 75% on training questions, then zoom on every question. Device a = main GPU (Fig. 2), device b = RTX A4000.

## Device a: NVIDIA RTX PRO 4500 Blackwell Server Edition

### InfographicVQA (2,801 questions; stock 1120 = 208.7 ms)

| Point | zoom rate | ANLS | % time | stock line | margin, points [CI] | minus stock 1120, points [CI] | significantly above line |
|---|---|---|---|---|---|---|---|
| Stock 280 |  | 0.4703 | 30.5 |  |  |  |  |
| Stock 560 |  | 0.5585 | 48.4 |  |  |  |  |
| Stock 1120 |  | 0.6198 | 100.0 |  |  |  |  |
| Zoom from 560, 25% | 0.419 | 0.6146 | 61.0 | 0.5735 | +4.1 [+3.1, +5.1] | -0.5 [-1.7, +0.7] | yes |
| Zoom from 560, median (50%) | 0.673 | 0.6305 | 67.9 | 0.5817 | +4.9 [+3.7, +6.1] | +1.1 [-0.3, +2.4] | yes |
| Zoom from 560, 75% | 0.897 | 0.6369 | 75.8 | 0.5910 | +4.6 [+3.4, +5.7] | +1.7 [+0.4, +2.9] | yes |
| Zoom from 560, always | 1.000 | 0.6366 | 79.0 | 0.5949 | +4.2 [+3.0, +5.3] | +1.7 [+0.4, +2.9] | yes |
| Zoom from 280, 25% | 0.462 | 0.5536 | 44.6 | 0.5400 | +1.4 [-0.3, +3.0] | -6.6 [-8.2, -5.1] | no |
| Zoom from 280, median (50%) | 0.705 | 0.5855 | 51.4 | 0.5621 | +2.3 [+0.9, +3.8] | -3.4 [-4.9, -1.9] | yes |
| Zoom from 280, 75% | 0.900 | 0.6026 | 58.2 | 0.5701 | +3.2 [+1.9, +4.6] | -1.7 [-3.2, -0.3] | yes |
| Zoom from 280, always | 1.000 | 0.6037 | 61.1 | 0.5736 | +3.0 [+1.7, +4.3] | -1.6 [-3.1, -0.2] | yes |

### DocVQA (5,349 questions; stock 1120 = 210.6 ms)

| Point | zoom rate | ANLS | % time | stock line | margin, points [CI] | minus stock 1120, points [CI] | significantly above line |
|---|---|---|---|---|---|---|---|
| Stock 280 |  | 0.7837 | 30.0 |  |  |  |  |
| Stock 560 |  | 0.8508 | 46.7 |  |  |  |  |
| Stock 1120 |  | 0.8733 | 100.0 |  |  |  |  |
| Zoom from 560, 25% | 0.191 | 0.8706 | 51.9 | 0.8529 | +1.8 [+1.3, +2.3] | -0.3 [-0.9, +0.3] | yes |
| Zoom from 560, median (50%) | 0.427 | 0.8801 | 58.4 | 0.8557 | +2.4 [+1.9, +3.1] | +0.7 [+0.0, +1.4] | yes |
| Zoom from 560, 75% | 0.712 | 0.8836 | 67.2 | 0.8595 | +2.4 [+1.8, +3.0] | +1.0 [+0.4, +1.7] | yes |
| Zoom from 560, always | 1.000 | 0.8850 | 76.7 | 0.8634 | +2.2 [+1.5, +2.8] | +1.2 [+0.5, +1.9] | yes |
| Zoom from 280, 25% | 0.168 | 0.8234 | 34.7 | 0.8024 | +2.1 [+1.3, +2.9] | -5.0 [-5.9, -4.2] | yes |
| Zoom from 280, median (50%) | 0.435 | 0.8482 | 41.9 | 0.8315 | +1.7 [+0.7, +2.7] | -2.5 [-3.3, -1.7] | yes |
| Zoom from 280, 75% | 0.720 | 0.8604 | 51.3 | 0.8527 | +0.8 [+0.0, +1.5] | -1.3 [-2.1, -0.5] | yes |
| Zoom from 280, always | 1.000 | 0.8649 | 60.1 | 0.8564 | +0.8 [+0.1, +1.6] | -0.8 [-1.6, -0.1] | yes |

## Device b: NVIDIA RTX A4000

### InfographicVQA (2,801 questions; stock 1120 = 555.4 ms)

| Point | zoom rate | ANLS | % time | stock line | margin, points [CI] | minus stock 1120, points [CI] | significantly above line |
|---|---|---|---|---|---|---|---|
| Stock 280 |  | 0.4703 | 27.4 |  |  |  |  |
| Stock 560 |  | 0.5585 | 50.1 |  |  |  |  |
| Stock 1120 |  | 0.6198 | 100.0 |  |  |  |  |
| Zoom from 560, 25% | 0.419 | 0.6146 | 61.3 | 0.5723 | +4.2 [+3.2, +5.2] | -0.5 [-1.7, +0.7] | yes |
| Zoom from 560, median (50%) | 0.673 | 0.6305 | 67.6 | 0.5800 | +5.1 [+3.9, +6.2] | +1.1 [-0.3, +2.4] | yes |
| Zoom from 560, 75% | 0.897 | 0.6369 | 74.7 | 0.5887 | +4.8 [+3.6, +6.0] | +1.7 [+0.4, +2.9] | yes |
| Zoom from 560, always | 1.000 | 0.6366 | 77.6 | 0.5923 | +4.4 [+3.2, +5.6] | +1.7 [+0.4, +2.9] | yes |
| Zoom from 280, 25% | 0.462 | 0.5536 | 40.4 | 0.5209 | +3.3 [+1.9, +4.7] | -6.6 [-8.2, -5.1] | yes |
| Zoom from 280, median (50%) | 0.705 | 0.5855 | 46.7 | 0.5454 | +4.0 [+2.5, +5.5] | -3.4 [-4.9, -1.9] | yes |
| Zoom from 280, 75% | 0.900 | 0.6026 | 52.9 | 0.5620 | +4.1 [+2.6, +5.5] | -1.7 [-3.2, -0.3] | yes |
| Zoom from 280, always | 1.000 | 0.6037 | 55.6 | 0.5653 | +3.8 [+2.4, +5.2] | -1.6 [-3.1, -0.2] | yes |

### DocVQA (5,349 questions; stock 1120 = 552.4 ms)

| Point | zoom rate | ANLS | % time | stock line | margin, points [CI] | minus stock 1120, points [CI] | significantly above line |
|---|---|---|---|---|---|---|---|
| Stock 280 |  | 0.7837 | 27.1 |  |  |  |  |
| Stock 560 |  | 0.8508 | 49.1 |  |  |  |  |
| Stock 1120 |  | 0.8733 | 100.0 |  |  |  |  |
| Zoom from 560, 25% | 0.191 | 0.8706 | 53.9 | 0.8529 | +1.8 [+1.3, +2.3] | -0.3 [-0.9, +0.3] | yes |
| Zoom from 560, median (50%) | 0.427 | 0.8801 | 59.9 | 0.8555 | +2.5 [+1.9, +3.1] | +0.7 [+0.0, +1.4] | yes |
| Zoom from 560, 75% | 0.712 | 0.8836 | 68.2 | 0.8592 | +2.4 [+1.8, +3.0] | +1.0 [+0.4, +1.7] | yes |
| Zoom from 560, always | 1.000 | 0.8850 | 77.1 | 0.8632 | +2.2 [+1.6, +2.8] | +1.2 [+0.5, +1.9] | yes |
| Zoom from 280, 25% | 0.168 | 0.8234 | 31.5 | 0.7971 | +2.6 [+1.9, +3.4] | -5.0 [-5.9, -4.2] | yes |
| Zoom from 280, median (50%) | 0.435 | 0.8482 | 38.3 | 0.8176 | +3.1 [+2.2, +3.9] | -2.5 [-3.3, -1.7] | yes |
| Zoom from 280, 75% | 0.720 | 0.8604 | 47.0 | 0.8442 | +1.6 [+0.7, +2.5] | -1.3 [-2.1, -0.5] | yes |
| Zoom from 280, always | 1.000 | 0.8649 | 55.3 | 0.8535 | +1.1 [+0.4, +1.9] | -0.8 [-1.6, -0.1] | yes |

## Pre-registered rule (as stored)

- device a: CONFIRMED; points passing on both sets: g50_p280, g75_p280, g100_p280, g25_p560, g50_p560, g75_p560, g100_p560 (7 of 8)
- device b: CONFIRMED; points passing on both sets: g25_p280, g50_p280, g75_p280, g100_p280, g25_p560, g50_p560, g75_p560, g100_p560 (8 of 8)
- overall: CONFIRMED; passing on all devices: g50_p280, g75_p280, g100_p280, g25_p560, g50_p560, g75_p560, g100_p560
