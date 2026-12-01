# Hidden test sets (report Table 2 and Section "Gated Zoom on Hidden Test Sets")

Sources: `outputs/results/paper_p6_test/server_stats.json` (server scores, per-sample statistics with image-cluster bootstrap intervals), `outputs/results/paper_p6_test/summary.json` (test timing, zoom rates), `outputs/results/paper_p6_test/server_scores.md` (the scores as recorded from the server; cross-checked). Timing: measured on the test sample, device a (NVIDIA RTX PRO 4500 Blackwell Server Edition); 300 timed questions per set. Zoom: first look at 560. A gated point's time is (1 - r) t560 + r t_zoom, with t560 and t_zoom (always zoom) measured on the timed questions and r the zoom rate on the full test set (the r column).

## Table 2

| Row | DocVQA ANLS | DocVQA % time | DocVQA r | InfoVQA ANLS | InfoVQA % time | InfoVQA r |
|---|---|---|---|---|---|---|
| Stock 280 | 0.8059 | 29.9 | -- | 0.4939 | 30.5 | -- |
| Stock 560 | 0.8694 | 47.6 | -- | 0.5847 | 49.5 | -- |
| Zoom, 25% | 0.8801 | 53.4 | 0.18 | 0.6376 | 62.5 | 0.40 |
| Zoom, median | 0.8867 | 61.0 | 0.43 | 0.6574 | 71.2 | 0.68 |
| Zoom, 75% | 0.8905 | 69.7 | 0.70 | 0.6628 | 78.3 | 0.90 |
| Zoom, always | 0.8914 | 79.1 | 1.00 | 0.6629 | 81.5 | 1.00 |
| Stock 1120 | 0.8915 | 100.0 | -- | 0.6365 | 100.0 | -- |

- DocVQA: 5,188 test questions, 1,287 images; stock 1120 = 221.0 ms.
- InfographicVQA: 3,288 test questions, 579 images; stock 1120 = 216.7 ms.

## Margins over the stock line and differences from stock 1120 (points, 95% image-cluster interval)

Server-score margin: server ANLS minus (1 - w) x stock 560 + w x stock 1120, w fixed from the measured test time before any score. Interval columns: per-sample scores of the server (their mean differs from the server's overall score by a constant on DocVQA, so the differences agree).

| Set | Point | w (stock 1120) | stock line (server) | margin (server scores) | margin [CI] (per-sample) | significant | minus stock 1120 [CI] | significant |
|---|---|---|---|---|---|---|---|---|
| DocVQA | Zoom, 25% | 0.110 | 0.8718 | +0.8 | +0.8 [+0.4, +1.3] | yes | -1.1 [-1.7, -0.5] | yes |
| DocVQA | Zoom, median | 0.255 | 0.8750 | +1.2 | +1.2 [+0.6, +1.7] | yes | -0.5 [-1.1, +0.1] | no |
| DocVQA | Zoom, 75% | 0.422 | 0.8787 | +1.2 | +1.2 [+0.6, +1.7] | yes | -0.1 [-0.8, +0.5] | no |
| DocVQA | Zoom, always | 0.600 | 0.8827 | +0.9 | +0.9 [+0.3, +1.4] | yes | -0.0 [-0.7, +0.6] | no |
| InfographicVQA | Zoom, 25% | 0.257 | 0.5980 | +4.0 | +4.0 [+3.1, +4.9] | yes | +0.1 [-1.0, +1.3] | no |
| InfographicVQA | Zoom, median | 0.430 | 0.6070 | +5.0 | +5.0 [+4.0, +6.1] | yes | +2.1 [+1.0, +3.2] | yes |
| InfographicVQA | Zoom, 75% | 0.571 | 0.6143 | +4.9 | +4.9 [+3.8, +5.9] | yes | +2.6 [+1.5, +3.7] | yes |
| InfographicVQA | Zoom, always | 0.634 | 0.6175 | +4.5 | +4.5 [+3.5, +5.5] | yes | +2.6 [+1.5, +3.7] | yes |

## Time breakdown on the test timing sample (report Discussion; ms, main GPU)

| Set | stock 560 | stock 1120 | zoomed question | first look minus stock 560 | band preprocessing | band encoding | LLM on appended turn | elsewhere | real gated run, median point |
|---|---|---|---|---|---|---|---|---|---|
| InfographicVQA | 107.3 | 216.7 | 176.7 | +2.7 | 5.6 | 21.9 | 38.0 | 1.1 | 156.3 |
| DocVQA | 105.2 | 221.0 | 174.7 | +3.9 | 5.5 | 21.4 | 37.1 | 1.7 | 136.7 |

Gated-time rule (as stored): stock / g100: mean row time; g25-g75: (1 - test zoom rate) x Stock-560 + test zoom rate x mt_p560.
