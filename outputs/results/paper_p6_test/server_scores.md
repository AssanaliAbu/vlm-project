# P6: RRC server scores (hidden test sets), as read by the user from the website

Rule: `notes/decisions.md`, 2026-11-18 (P6, amended, and the upload-procedure entry). One upload per file; every score is recorded here whatever it is.
Server limit: 1 private submission per task (deleted automatically after 1 month), so files go up one at a time: upload → record → delete → next.
Source of each row: the user's screenshot of the Task results table (4 decimals).

## Task 1, Single Page Document VQA (DocVQA test, 5,188 questions), ANLS

| File | Submission id | Read on | Score | Figure/Diagram | Form | Table/List | Layout | Free_text | Image/Photo | further columns |
|---|---|---|---|---|---|---|---|---|---|---|
| `docvqa_g50_p560.json` | 139856 | 2026-11-18 | 0.8867 | 0.8176 | 0.9043 | 0.8959 | 0.8847 | 0.8744 | 0.7945 | cut off in the screenshot (table continues to the right) |
| `docvqa_stock1120_skip.json` | not noted | 2026-11-18 | 0.8915 | 0.8373 | 0.9201 | 0.8865 | 0.8996 | 0.8645 | 0.8002 | not given (user pasted the first seven columns) |
| `docvqa_stock560_skip.json` | not noted | 2026-11-18 | 0.8694 | 0.8005 | 0.8946 | 0.8706 | 0.8811 | 0.8410 | 0.8151 | not given |
| `docvqa_g100_p560.json` (server method name "g100_p560") | 140031 | 2026-12-01 | 0.8914 | 0.8303 | 0.9144 | 0.9026 | 0.8874 | 0.8763 | 0.7945 | not given |
| `docvqa_g25_p560.json` (server method name "g25_p560") | 140032 | 2026-12-01 | 0.8801 | 0.8009 | 0.9045 | 0.8884 | 0.8808 | 0.8634 | 0.7814 | not given |
| `docvqa_g75_p560.json` (server method name "g75_p560") | 140033 | 2026-12-01 | 0.8905 | 0.8294 | 0.9124 | 0.9016 | 0.8862 | 0.8771 | 0.7945 | not given |
| `docvqa_stock280_skip.json` (server method name "stock280_skip") | 140034 | 2026-12-01 | 0.8059 | 0.7526 | 0.8137 | 0.7940 | 0.8360 | 0.7769 | 0.7540 | not given |

Validation reference (F29, 5,349 questions): g50_p560 0.880, stock560 0.851, stock1120 0.873.

Stock line at the g50 point's measured test time (weight on Stock-1120 = 0.255, from `summary.md`): 0.8694 + 0.255 × (0.8915 − 0.8694) = 0.8750. g50_p560 − line = +0.0117 (validation, device a: +0.024). g50_p560 − Stock-1120 = −0.0048 (validation: +0.007).

## Task 3, Infographics VQA (InfographicVQA test, 3,288 questions), ANLS

Columns as on the server: answer type (image span, question span, multiple spans, non span), evidence (table/list, textual, visual object, figure, map), operation (comparison, arithmetic, counting).

| File | Read on | Score | Image span | Question span | Multiple spans | Non span | Table/List | Textual | Visual object | Figure | Map | Comparison | Arithmetic | Counting |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `infovqa_stock1120_skip.json` | 2026-11-18 | 0.6365 | 0.7414 | 0.6663 | 0.4490 | 0.2494 | 0.6243 | 0.7796 | 0.5240 | 0.6058 | 0.5230 | 0.5539 | 0.4369 | 0.0825 |
| `infovqa_g50_p560.json` (entered on the server under the title "Gemma4-E4b zoom p50") | 2026-11-18 | 0.6574 | 0.7574 | 0.7203 | 0.4608 | 0.2811 | 0.6247 | 0.7929 | 0.5658 | 0.6384 | 0.5821 | 0.5724 | 0.4948 | 0.0758 |
| `infovqa_stock560_skip.json` (title on the server "Gemma4 E4b 560 stock") | 2026-11-18 | 0.5847 | 0.6927 | 0.6212 | 0.3521 | 0.1951 | 0.5590 | 0.7200 | 0.4753 | 0.5578 | 0.4722 | 0.4896 | 0.3407 | 0.0618 |
| `infovqa_g100_p560.json` (server method name "g100_p560") | 2026-12-01 | 0.6629 | 0.7610 | 0.7241 | 0.4912 | 0.2859 | 0.6303 | 0.7997 | 0.5716 | 0.6447 | 0.5879 | 0.5776 | 0.5037 | 0.0758 |
| `infovqa_g25_p560.json` (server method name "g25_p560") | 2026-12-01 | 0.6376 | 0.7397 | 0.6912 | 0.4290 | 0.2552 | 0.6056 | 0.7715 | 0.5413 | 0.6170 | 0.5604 | 0.5542 | 0.4474 | 0.0688 |
| `infovqa_g75_p560.json` (server method name "g75_p560") | 2026-12-01 | 0.6628 | 0.7612 | 0.7241 | 0.4876 | 0.2859 | 0.6296 | 0.7990 | 0.5716 | 0.6447 | 0.5962 | 0.5771 | 0.5037 | 0.0758 |
| `infovqa_stock280_skip.json` (server method name "stock-280-skip") | 2026-12-01 | 0.4939 | 0.5756 | 0.6289 | 0.2837 | 0.1717 | 0.4725 | 0.6090 | 0.4540 | 0.4677 | 0.3860 | 0.4270 | 0.2962 | 0.0548 |

Validation reference (F29, 2,801 questions): stock560 0.559, stock1120 0.620, g50_p560 0.630, g100_p560 0.637. Stock-line weights on Stock-1120 from the measured test timing: g25 0.257, g50 0.430, g75 0.571, g100 0.634.


Stock line at the g50 point's measured test time (weight on Stock-1120 = 0.430): 0.5847 + 0.430 × (0.6365 − 0.5847) = 0.6070. g50_p560 − line = +0.0504 (validation, device a: +0.049). g50_p560 − Stock-1120 = +0.0209 (validation: +0.010).

### Task 3 update, 2026-12-01 (all seven InfographicVQA rows scored; scores as pasted by the user from the results table)

Stock line per gated point = 0.5847 + w × (0.6365 − 0.5847), w from the measured test timing (`summary.md`); scores only, no intervals (per-question files for the new rows are not at hand).

| Point | Zoom rate | Time ms | % Stock-1120 | Score | Stock line | Score − line | Score − Stock-1120 |
|---|---|---|---|---|---|---|---|
| g25_p560 | 0.405 | 135.4 | 62.5% | 0.6376 | 0.5980 | +0.0396 | +0.0011 |
| g50_p560 | 0.678 | 154.3 | 71.2% | 0.6574 | 0.6070 | +0.0504 | +0.0209 |
| g75_p560 | 0.900 | 169.8 | 78.3% | 0.6628 | 0.6143 | +0.0485 | +0.0263 |
| g100_p560 | 1.000 | 176.7 | 81.5% | 0.6629 | 0.6175 | +0.0454 | +0.0264 |

Stock-280 scores 0.4939 at 66.2 ms (30.5% of Stock-1120).

Rule (decisions.md, P6 amended, 2026-11-18): on InfographicVQA `g50_p560` ≥ `stock1120_skip` (0.6574 ≥ 0.6365) and 4 of 4 gated points are above the stock line, so this set meets both conditions. DocVQA fails the first condition (0.8867 < 0.8915) whatever its remaining rows score. **Verdict by the rule: PARTLY (met on one set), no longer provisional.** DocVQA rows `g100`, `g25`, `g75`, `stock280` are still not uploaded (4 of 14 files open).

### Task 1 update, 2026-12-01 (all seven DocVQA rows scored; all fourteen files are now scored)

Stock line per gated point = 0.8694 + w × (0.8915 − 0.8694), w from the measured test timing (`summary.md`). Intervals: `server_stats.md`.

| Point | Zoom rate | Time ms | % Stock-1120 | Score | Stock line | Score − line | Score − Stock-1120 |
|---|---|---|---|---|---|---|---|
| g25_p560 | 0.184 | 117.9 | 53.4% | 0.8801 | 0.8718 | +0.0083 | −0.0114 |
| g50_p560 | 0.425 | 134.7 | 61.0% | 0.8867 | 0.8750 | +0.0117 | −0.0048 |
| g75_p560 | 0.703 | 154.1 | 69.7% | 0.8905 | 0.8787 | +0.0118 | −0.0010 |
| g100_p560 | 1.000 | 174.7 | 79.1% | 0.8914 | 0.8827 | +0.0087 | −0.0001 |

Stock-280 scores 0.8059 at 66.1 ms (29.9% of Stock-1120).

Rule: on DocVQA 4 of 4 gated points are above the stock line, but `g50_p560` < `stock1120_skip` (0.8867 < 0.8915), so the first condition fails. InfographicVQA meets both. **Final verdict by the rule: PARTLY (met on one set). All planned rows are uploaded and reported.**

