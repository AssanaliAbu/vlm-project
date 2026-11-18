# Paper P6: hidden-test submission files (DocVQA Task 1, InfographicVQA Task 3): summary

Eval code ['92ed847'], GPU ['NVIDIA RTX PRO 4500 Blackwell Server Edition']; dataset lmms-lab/DocVQA rev 539088ef, split test; thresholds `outputs/results/paper_p1/thresholds.json` sha256 `90b2d899a97f6327c2f88c53c2c14a2e91927b7e6fb73aa776dce36ff6e46521`, B = 560, zoom iff entropy > T: {'g25': 0.5930431932210922, 'g50': 0.08972711116075516, 'g75': 0.004685547668486834}.
Rows: stock280_skip, stock560_skip, stock1120_skip, g25_p560, g50_p560, g75_p560, g100_p560. Non-thinking, greedy, 32 new tokens. Scores come from the RRC server only (no gold answers on test, no CIs).
Time source: **measured on the test sample, device a (NVIDIA RTX PRO 4500 Blackwell Server Edition)**.

## Test id checks (before any test row)

- DocVQA test: 5188 questions, 5188 distinct ids, id set equal to the RRC Task 1 example file: **True**; images 1287 (md5 of stored bytes), 1287 (ucsf doc|page).
- InfographicVQA test: 3288 questions, 3288 distinct ids; images 579 (md5 of stored bytes), 579 (image_url).

## Smoke gate (first 50 + 50 validation questions against P1's stored rows)

GPU NVIDIA RTX PRO 4500 Blackwell Server Edition; criterion: P1's card type: every answer of the four rows and every B = 560 entropy equal to P1; exact: True; passed: **True**.

| set | row | answers equal | first token equal | entropy equal (max abs diff) | band equal |
|---|---|---|---|---|---|
| InfographicVQA | stock280_skip | 50 / 50 | 50 / 50 | 50 / 50 (0.00e+00) | 50 / 50 |
| InfographicVQA | stock560_skip | 50 / 50 | 50 / 50 | 50 / 50 (0.00e+00) | 50 / 50 |
| InfographicVQA | mt_p560 | 50 / 50 | 50 / 50 | – | 50 / 50 |
| InfographicVQA | stock1120_skip | 50 / 50 | 50 / 50 | 50 / 50 (0.00e+00) | – |
| InfographicVQA | gate560 decisions equal | g25 50 / 50, g50 50 / 50, g75 50 / 50 | | | |
| DocVQA | stock280_skip | 50 / 50 | 50 / 50 | 50 / 50 (0.00e+00) | 50 / 50 |
| DocVQA | stock560_skip | 50 / 50 | 50 / 50 | 50 / 50 (0.00e+00) | 50 / 50 |
| DocVQA | mt_p560 | 50 / 50 | 50 / 50 | – | 50 / 50 |
| DocVQA | stock1120_skip | 50 / 50 | 50 / 50 | 50 / 50 (0.00e+00) | – |
| DocVQA | gate560 decisions equal | g25 50 / 50, g50 50 / 50, g75 50 / 50 | | | |

## InfographicVQA test (n = 3288)

| Row | zoom rate | mean tokens | time ms | % Stock-1120 | stock line for this row (weight of upper) | empty | > 8 words | 32-token cap | ≠ Stock-560 | ≠ Stock-1120 | server score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock280_skip | – | 261 | 66.2 | 30.5% | – | 0 | 51 | 9 | 46.9% | 49.7% |  |
| stock560_skip | – | 532 | 107.3 | 49.5% | – | 0 | 25 | 2 | – | 33.3% |  |
| stock1120_skip | – | 1083 | 216.7 | 100.0% | – | 0 | 16 | 0 | 33.3% | – |  |
| g25_p560 | 0.405 | 638 | 135.4 | 62.5% | Stock-560 / Stock-1120, w 0.257 | 0 | 55 | 22 | 25.6% | 32.8% |  |
| g50_p560 | 0.678 | 710 | 154.3 | 71.2% | Stock-560 / Stock-1120, w 0.430 | 0 | 57 | 25 | 33.9% | 33.0% |  |
| g75_p560 | 0.900 | 768 | 169.8 | 78.3% | Stock-560 / Stock-1120, w 0.571 | 0 | 55 | 25 | 36.3% | 33.6% |  |
| g100_p560 | 1.000 | 794 | 176.7 | 81.5% | Stock-560 / Stock-1120, w 0.634 | 0 | 55 | 25 | 36.8% | 33.6% |  |

Time rule: stock / g100: mean row time; g25-g75: (1 - test zoom rate) x Stock-560 + test zoom rate x mt_p560. P1 device-a validation means (ms, 300 questions): stock280 63.6, stock560 100.9, stock1120 208.7, mt_p560 164.9.
Measured on 300 test questions (ms): stock280 66.2, stock560 107.3, stock1120 216.7, mt_p560 176.7; per-question composition with the eval gate decisions on the timed questions: g25_p560 134.7, g50_p560 156.7, g75_p560 171.5; zoom rate on the timed questions: g25_p560 0.393, g50_p560 0.707, g75_p560 0.923.
Real execution of g50_p560: {"real_ms": 156.25975703987933, "composed_ms": 156.65884584346108, "ratio": 0.9974524974862861, "within_3pct": true, "gate_agree_with_eval": 300, "n": 300}
Stages (ms): {"stock280": {"pre": 10.2, "vision": 21.7, "llm": 33.6, "total": 66.2}, "stock560": {"pre": 17.9, "vision": 40.7, "llm": 48.6, "total": 107.3}, "stock1120": {"pre": 31.7, "vision": 104.4, "llm": 80.4, "total": 216.7}, "mt_p560": {"pre": 17.2, "vision": 40.4, "llm": 52.4, "band_pre": 5.6, "band_vision": 21.9, "llm2": 38.0, "total": 176.7}}

Stock line for a gated row once server scores exist: (1 − w) × score(lower stock row) + w × score(upper stock row), w as in the table.

## DocVQA test (n = 5188)

| Row | zoom rate | mean tokens | time ms | % Stock-1120 | stock line for this row (weight of upper) | empty | > 8 words | 32-token cap | ≠ Stock-560 | ≠ Stock-1120 | server score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock280_skip | – | 261 | 66.1 | 29.9% | – | 0 | 37 | 2 | 23.1% | 24.6% |  |
| stock560_skip | – | 529 | 105.2 | 47.6% | – | 0 | 37 | 4 | – | 13.6% |  |
| stock1120_skip | – | 1087 | 221.0 | 100.0% | – | 0 | 37 | 2 | 13.6% | – |  |
| g25_p560 | 0.184 | 577 | 117.9 | 53.4% | Stock-560 / Stock-1120, w 0.110 | 0 | 42 | 5 | 9.1% | 14.7% |  |
| g50_p560 | 0.425 | 640 | 134.7 | 61.0% | Stock-560 / Stock-1120, w 0.255 | 0 | 47 | 6 | 13.3% | 15.4% |  |
| g75_p560 | 0.703 | 712 | 154.1 | 69.7% | Stock-560 / Stock-1120, w 0.422 | 0 | 52 | 6 | 15.4% | 15.5% |  |
| g100_p560 | 1.000 | 790 | 174.7 | 79.1% | Stock-560 / Stock-1120, w 0.600 | 0 | 53 | 6 | 16.3% | 15.5% |  |

Time rule: stock / g100: mean row time; g25-g75: (1 - test zoom rate) x Stock-560 + test zoom rate x mt_p560. P1 device-a validation means (ms, 300 questions): stock280 63.1, stock560 98.4, stock1120 210.6, mt_p560 161.4.
Measured on 300 test questions (ms): stock280 66.1, stock560 105.2, stock1120 221.0, mt_p560 174.7; per-question composition with the eval gate decisions on the timed questions: g25_p560 118.4, g50_p560 136.0, g75_p560 154.0; zoom rate on the timed questions: g25_p560 0.187, g50_p560 0.437, g75_p560 0.697.
Real execution of g50_p560: {"real_ms": 136.7301237293092, "composed_ms": 135.95147438677182, "ratio": 1.005727406385621, "within_3pct": true, "gate_agree_with_eval": 300, "n": 300}
Stages (ms): {"stock280": {"pre": 9.9, "vision": 21.6, "llm": 33.7, "total": 66.1}, "stock560": {"pre": 16.5, "vision": 40.2, "llm": 48.3, "total": 105.2}, "stock1120": {"pre": 36.1, "vision": 104.7, "llm": 80.1, "total": 221.0}, "mt_p560": {"pre": 16.7, "vision": 39.9, "llm": 52.5, "band_pre": 5.5, "band_vision": 21.4, "llm2": 37.1, "total": 174.7}}

Stock line for a gated row once server scores exist: (1 − w) × score(lower stock row) + w × score(upper stock row), w as in the table.

## Submission files

| file | n | ids = test set | answers str | empty answers | sha256 | ok |
|---|---|---|---|---|---|---|
| `submit/infovqa_stock280_skip.json` | 3288 | True | True | 0 | `21183c06c491add24ba3262b446457872985c72cd8afc65a6305ad292df99d9a` | OK |
| `submit/infovqa_stock560_skip.json` | 3288 | True | True | 0 | `25de0060adb2e75c614c95ab372f0a2bf1dc263eaedf45bb506171bcce578f65` | OK |
| `submit/infovqa_stock1120_skip.json` | 3288 | True | True | 0 | `42aedfedda746e0dfa1396857ced82c2347a3cdbf6b3c34248a202486c3dd84d` | OK |
| `submit/infovqa_g25_p560.json` | 3288 | True | True | 0 | `a027aecb8cf3a4612ee49627e23c55027874a8a322e9be88323a93dcf81b89ef` | OK |
| `submit/infovqa_g50_p560.json` | 3288 | True | True | 0 | `b9ec185db91faedc1553e5405c5fb1e3798dd015e046dd6783de2016fb8970d8` | OK |
| `submit/infovqa_g75_p560.json` | 3288 | True | True | 0 | `9cb0997322031587c8297d782a8d7d1f98db69bc5d97211d02f7a64804a7389e` | OK |
| `submit/infovqa_g100_p560.json` | 3288 | True | True | 0 | `b3bf36af3f6e644e0d096498609dac854e230613cbdba5b16a18883bdc027be1` | OK |
| `submit/docvqa_stock280_skip.json` | 5188 | True | True | 0 | `94b59aacb6a6e85f07a64266b35570b60315fd1f47da116991074e39217c9cd4` | OK |
| `submit/docvqa_stock560_skip.json` | 5188 | True | True | 0 | `b569330ede963698e1ac29c08bb2940ad6afa72f2080d8a6ec0039b3895e663b` | OK |
| `submit/docvqa_stock1120_skip.json` | 5188 | True | True | 0 | `cb7d2ec9e12149a7585fa51a90c4e8f823112c06dbacffb3fa3da2ecb4b88ffa` | OK |
| `submit/docvqa_g25_p560.json` | 5188 | True | True | 0 | `45139c025f06df844c7df61f37c29859a6811081270b4ba40327a672522977c0` | OK |
| `submit/docvqa_g50_p560.json` | 5188 | True | True | 0 | `c8f7dda05e9aec715bfbcf3509b306882197188df27c905af91912fc57d857bf` | OK |
| `submit/docvqa_g75_p560.json` | 5188 | True | True | 0 | `281c56c9261bc62869834e0ffe68fa8bda43736dbc9dec1c3d022bd9301efff8` | OK |
| `submit/docvqa_g100_p560.json` | 5188 | True | True | 0 | `4cddaa6545f8270d86006730e8eb867358337ddcdf6c97d7de56d8571cad8227` | OK |

