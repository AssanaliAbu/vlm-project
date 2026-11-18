# Paper P7 "look and think": zoom with thinking mode on (InfographicVQA validation)

Rule: `notes/decisions.md`, entry "2026-11-18: budget rule changed by the user; P7 'look and think' rule written before any row". Thinking mode is ON for the three P7 rows by the user's decision for this run only. Greedy, 2,048 new-token cap, unfinished rows count as wrong. n = 2801 questions, 500 images. Binding CI: paired image-cluster bootstrap (2000 resamples); (q) = question-level, secondary.

**Verdict (mechanical, image-cluster CI): NO** (question-level read: NO)

Incomplete P7 rows (left out): {'t560': 384}

## Accuracy

| Row | Source | ANLS × 100 | ANLS | 95% CI (c) | 95% CI (q) |
|---|---|---|---|---|---|
| zt_p1120 | P7 | 71.5 | 0.7147 | [0.689, 0.739] | [0.699, 0.731] |
| zt_p560 | P7 | 70.4 | 0.7042 | [0.678, 0.729] | [0.688, 0.721] |
| t280 | P0 | 58.3 | 0.5829 | [0.554, 0.613] | [0.566, 0.600] |
| t1120 | P0 | 71.3 | 0.7129 | [0.688, 0.739] | [0.696, 0.728] |
| stock280_skip | P1 | 47.0 | 0.4703 | [0.443, 0.498] | [0.452, 0.487] |
| stock560_skip | P1 | 55.8 | 0.5585 | [0.531, 0.587] | [0.541, 0.576] |
| stock1120_skip | P1 | 62.0 | 0.6198 | [0.594, 0.647] | [0.603, 0.638] |
| mt_p280 | P1 | 60.4 | 0.6037 | [0.577, 0.633] | [0.587, 0.620] |
| mt_p560 | P1 | 63.7 | 0.6366 | [0.609, 0.664] | [0.620, 0.654] |

## Pre-written comparisons

| Comparison | Δ ANLS [95% CI], image clusters (binding) | Δ [95% CI], questions |
|---|---|---|
| zt_p1120 - t1120 | +0.002 [-0.013, +0.015] | +0.002 [-0.011, +0.015] |
| zt_p560 - t1120 | -0.009 [-0.024, +0.005] | -0.009 [-0.022, +0.005] |
| zt_p1120 - mt_p560 | +0.078 [+0.063, +0.092] | +0.078 [+0.065, +0.092] |

## Flips (right = ANLS ≥ 0.5)

| Pair | right → wrong | wrong → right | both right | both wrong |
|---|---|---|---|---|
| t1120 -> zt_p1120 | 173 | 176 | 1883 | 569 |
| t1120 -> zt_p560 | 217 | 185 | 1839 | 560 |

## Generation statistics

| Row | gen tokens / q | think tokens / q | answer tokens / q | no thought channel | > 8 words | empty | unfinished | cap hit | s / q (amortised) | mean batch | prompt tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| zt_p1120 | 193 | 189 | 3.5 | 1483 | 32 | 2 | 2 | 3 | 1.82 | 31.9 | 1423 |
| zt_p560 | 199 | 195 | 3.6 | 1470 | 32 | 0 | 0 | 0 | 1.44 | 63.7 | 872 |
| t280 | 361 | 357 | 3.6 | 223 | 44 | 1 | 1 | 1 | 2.05 | 63.7 | 304 |
| t1120 | 289 | 285 | 3.4 | 381 | 30 | 1 | 1 | 1 | 2.61 | 63.7 | 1125 |

P7 rows ran in batches sorted by P0's stored thinking length; P0's rows ran in stream order. Seconds per question are amortised over the batch and are not comparable across the two orderings; no batch-1 latency was taken.

## Gated ladders (stored rows; non-thinking `mt_p560` if P1's 560 first-look entropy ≤ T, else the zt row)

| Point | T | ANLS | think rate | mean generated tokens | − t1120 (c) | − t1120 (q) |
|---|---|---|---|---|---|---|
| g25_zt_p560 | 0.5930 | 0.6861 | 41.9% | 141 | -0.027 [-0.043, -0.012] | -0.027 [-0.040, -0.012] |
| g50_zt_p560 | 0.0897 | 0.7024 | 67.3% | 183 | -0.011 [-0.026, +0.003] | -0.011 [-0.024, +0.003] |
| g75_zt_p560 | 0.0047 | 0.7038 | 89.7% | 198 | -0.009 [-0.024, +0.004] | -0.009 [-0.022, +0.004] |
| g25_zt_p1120 | 0.5930 | 0.6927 | 41.9% | 134 | -0.020 [-0.037, -0.005] | -0.020 [-0.033, -0.006] |
| g50_zt_p1120 | 0.0897 | 0.7103 | 67.3% | 175 | -0.003 [-0.017, +0.010] | -0.003 [-0.016, +0.011] |
| g75_zt_p1120 | 0.0047 | 0.7150 | 89.7% | 191 | +0.002 [-0.013, +0.015] | +0.002 [-0.010, +0.015] |

## Best-of-two oracle

| | ANLS |
|---|---|
| max(mt_p560, t1120) | 0.7701 |
| zt_p560 | 0.7042 |
| zt_p1120 | 0.7147 |

## Gates

```
{
 "n_gate_n": 50,
 "n_gate_t": 20,
 "tokens_eq": 50,
 "band560_eq_p1": 50,
 "max_d_entropy560": 0.0,
 "first_tok1120_eq_p1": 50,
 "max_d_entropy1120": 0.0,
 "feature_path_diff": [
  {
   "j": 0,
   "B": 560,
   "shape_proc": [
    525,
    2560
   ],
   "shape_inject": [
    525,
    2560
   ],
   "maxdiff": 0.978515625
  },
  {
   "j": 0,
   "B": 1120,
   "shape_proc": [
    1100,
    2560
   ],
   "shape_inject": [
    1100,
    2560
   ],
   "maxdiff": 0.76953125
  },
  {
   "j": 1,
   "B": 560,
   "shape_proc": [
    525,
    2560
   ],
   "shape_inject": [
    525,
    2560
   ],
   "maxdiff": 0.978515625
  },
  {
   "j": 1,
   "B": 1120,
   "shape_proc": [
    1100,
    2560
   ],
   "shape_inject": [
    1100,
    2560
   ],
   "maxdiff": 0.76953125
  },
  {
   "j": 2,
   "B": 560,
   "shape_proc": [
    525,
    2560
   ],
   "shape_inject": [
    525,
    2560
   ],
   "maxdiff": 0.978515625
  },
  {
   "j": 2,
   "B": 1120,
   "shape_proc": [
    1100,
    2560
   ],
   "shape_inject": [
    1100,
    2560
   ],
   "maxdiff": 0.76953125
  }
 ],
 "n_mt_p560_eq_p1": 48,
 "n_s560_eq_p1": 50,
 "t1120_proc_eq_p0": 19,
 "t1120_proc_raw_eq_p0": 11,
 "t1120_inj_eq_p0": 20,
 "t1120_inj_raw_eq_p0": 11,
 "peak_gb": 23.119141101837158,
 "passed": true
}
```

Smoke inspection (first 20 smoke questions per zt row):

```
{
 "zt_p1120": {
  "n": 20,
  "thought_channel": 4,
  "answer_nonempty": 20,
  "unfinished": 0
 },
 "zt_p560": {
  "n": 20,
  "thought_channel": 4,
  "answer_nonempty": 20,
  "unfinished": 0
 }
}
```

## Inputs (sha256)

```
{
 "p7": "a81ffb3de5f178d5837a146d3490461efd9742a636c83abe08b3981252122125",
 "p1": "881aa01c3b776af838472e6653ef7bb122881aa315c289055c21f0052b3676b6",
 "p0": "88fff4f5dbd732975f56873e89635c3aa5111ac10333a5c0b10ccc36525e8bad",
 "image_keys": "01891088949bbc75e0702b696fb0e104345acd17251920948f7505faa935d04c",
 "thresholds": "90b2d899a97f6327c2f88c53c2c14a2e91927b7e6fb73aa776dce36ff6e46521"
}
```

## Appendix: 10 raw zt outputs (smoke, first 5 questions per zt row)

**zt_p1120 j=0** Q: Which social platform has heavy female audience? | gold ['pinterest'] | parsed `Pinterest` | ANLS 1.00 | 2 tokens

```
Pinterest<turn|>
```

**zt_p1120 j=1** Q: Which three business types is Pinterest good for? | gold ['restaurants, interior design, wedding venues'] | parsed `Restaurants, Interior design, Wedding venues` | ANLS 1.00 | 8 tokens

```
Restaurants, Interior design, Wedding venues<turn|>
```

**zt_p1120 j=2** Q: Which two platforms are good for B2B companies? | gold ['linkedin, facebook'] | parsed `LinkedIn, Facebook` | ANLS 1.00 | 4 tokens

```
LinkedIn, Facebook<turn|>
```

**zt_p1120 j=3** Q: Which is the profession driven platform? | gold ['linkedin'] | parsed `LinkedIn` | ANLS 1.00 | 2 tokens

```
LinkedIn<turn|>
```

**zt_p1120 j=4** Q: Which social media platforms require a low resource and expertise level? | gold ['twitter, facebook', 'facebook, twitter'] | parsed `Twitter, Facebook` | ANLS 1.00 | 4 tokens

```
Twitter, Facebook<turn|>
```

**zt_p560 j=0** Q: Which social platform has heavy female audience? | gold ['pinterest'] | parsed `Pinterest` | ANLS 1.00 | 2 tokens

```
Pinterest<turn|>
```

**zt_p560 j=1** Q: Which three business types is Pinterest good for? | gold ['restaurants, interior design, wedding venues'] | parsed `Restaurants, Interior design, Wedding venues` | ANLS 1.00 | 8 tokens

```
Restaurants, Interior design, Wedding venues<turn|>
```

**zt_p560 j=2** Q: Which two platforms are good for B2B companies? | gold ['linkedin, facebook'] | parsed `LinkedIn, Facebook` | ANLS 1.00 | 4 tokens

```
LinkedIn, Facebook<turn|>
```

**zt_p560 j=3** Q: Which is the profession driven platform? | gold ['linkedin'] | parsed `LinkedIn` | ANLS 1.00 | 2 tokens

```
LinkedIn<turn|>
```

**zt_p560 j=4** Q: Which social media platforms require a low resource and expertise level? | gold ['twitter, facebook', 'facebook, twitter'] | parsed `Twitter` | ANLS 0.00 | 2 tokens

```
Twitter<turn|>
```

## Run status (added by hand, 2026-11-18 ≈ 11:55 UTC; not script output)

- The pod `m5v2pf5b400lz7` was stopped by RunPod at 11:40:48 UTC (audit log: action `stop`, actor `runpod` / support@runpod.io); restart refused with HTTP 402 "Your account balance is too low to rent a pod". Not stopped by the pipeline or its safety timers.
- `zt_p1120` and `zt_p560` are complete (2,801 / 2,801 each). `t560` stopped at 384 / 2,801 (the 384 questions with the longest P0 thinking, by the sort order), so the three comparisons with `t560` (`zt_p560 − t560`, `t560 − t280`, `t1120 − t560`) are not computed. The rule (WIN / MATCH / NO) uses only `zt_p1120`, `zt_p560` and stored `t1120`, so the verdict above is unaffected.
- Descriptive only, the 384 hardest questions: `t560` 0.368, `t280` 0.267, `t1120` 0.384, `zt_p1120` 0.428, `zt_p560` 0.414.
- This summary was run on the laptop (CPU, numpy) from the last watcher copy (11:40:05 UTC); the pod's `/workspace` may hold a few more `t560` rows written in the last 43 s.
- Selftest gates were run by commit `f4c3c92`; smoke and eval by `d4c3fb6` (only the OOM handler and per-row batch size changed between them).
