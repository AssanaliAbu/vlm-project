# Verdicts (rules fixed before results)

- 28k converged conv:1: the reported checkpoint is its PHASE-ONE checkpoint (step 3207, run 3's own best-val file): the continuation never went below it; 28kc - 28k1p is exactly 0 for this seed (the same file in the same batch)
- 28k converged conv:2: the reported checkpoint is its PHASE-ONE checkpoint (step 3006, run 3's own best-val file): the continuation never went below it; 28kc - 28k1p is exactly 0 for this seed (the same file in the same batch)
- CONVERGED: 5 of 6 arms; not converged / diverged: 28kc/attn:2 NOT CONVERGED at cap
- Rung 280: training to convergence does not improve accuracy over one pass at this rung (CNN 28k converged minus 28k one pass, same batch, CI lower bounds: InfographicVQA -0.0011, DocVQA -0.0016); every arm used converged
  - sensitivity (near-duplicate questions removed): same verdict (lower bounds -0.0011 / -0.0016)
  - Transformer, reported without a verdict: 28k converged - 28k one pass CI lower bounds +0.0072 / +0.0062 (not converged: ['attn:2 (NOT CONVERGED at cap)'])
- (no verdict) Transformer 28k converged minus 4k one pass, DocVQA (more data and training to convergence versus the original 4k recipe): +0.0131 [+0.0057, +0.0209]
- (no verdict) Transformer 28k converged minus 4k one pass, InfographicVQA (more data and training to convergence versus the original 4k recipe): +0.0314 [+0.0217, +0.0405]
- (no verdict) CNN 28k converged minus 4k one pass, DocVQA (more data and training to convergence versus the original 4k recipe): +0.0098 [+0.0050, +0.0148]
- (no verdict) CNN 28k converged minus 4k one pass, InfographicVQA (more data and training to convergence versus the original 4k recipe): +0.0019 [-0.0047, +0.0083]
- Rung 280: DATA HELPS (converged, data-only) NOT EVALUABLE: no 4k control in this launch
- CNN vs Transformer at 28k converged, InfographicVQA: +0.0051 [-0.0045, +0.0145], seed spread 0.0099 -> no difference claimed
- CNN vs Transformer at 28k converged, DocVQA: +0.0132 [+0.0057, +0.0209], seed spread 0.0096 -> difference holds (CI excludes 0 and exceeds the seed spread)
- Gap closed, CNN 28k converged: InfographicVQA 23.6%, DocVQA 40.9%, gain CIs exclude 0: True -> small
- Gap closed, Transformer 28k converged: InfographicVQA 18.1%, DocVQA 21.8%, gain CIs exclude 0: True -> small
- Gap closed, CNN 28k one pass, cosine (run 3) (information): InfographicVQA 22.7%, DocVQA 41.0%, gain CIs exclude 0: True -> small
- Gap closed, Transformer 28k one pass, cosine (run 3) (information): InfographicVQA 2.1%, DocVQA 3.9%, gain CIs exclude 0: False -> small
- Gap closed, CNN 4k one pass (run-2 Run A CNN / run-1 Transformer finals) (information): InfographicVQA 21.5%, DocVQA 26.7%, gain CIs exclude 0: True -> small
- Gap closed, Transformer 4k one pass (run-2 Run A CNN / run-1 Transformer finals) (information): InfographicVQA -15.8%, DocVQA 2.8%, gain CIs exclude 0: False -> small
- Gap-closed rule (run 2's, unchanged; 28k converged families): neither STRONG nor MODERATE
- Run 3's one-pass rows (28k1p) are reported as 'one pass, cosine'; their verdicts are run 3's (its own rule, its own summary).

# Refiner run 4 summary, rung 280 (two-phase procedure: one cosine pass, then continued with halving on plateau)

## Convergence (per arm)

- 28k converged: phase one 3407 cosine steps (27272 rows listed, warm-up 136, git cb636fa); continuation from step 3407 (init sha256 `40e789006f9e1ab0`, hash OK True), lr ramp 0.0001 -> 0.0001 over 50 steps, cap 6814 steps (step cap), ended at step 10221 (step cap); 3407 steps per pass; 2.47 samples/s (last session); git 2379464c574af505ae03ddda1fb56a87e5ec2f79; resumed 0 time(s), all hashes OK True

| 28k converged arm | status | stop step | halvings (steps) | passes seen | best val KL (step, phase) | last four val KL |
|---|---|---|---|---|---|---|
| conv:0 | CONVERGED | 7407 | 3 (4207, 5607, 6407) | 1.17 | 0.2580 (6807, 2) | 0.2580, 0.2591, 0.2584, 0.2594 |
| conv:1 | CONVERGED | 6607 | 3 (4207, 5007, 5807) | 0.94 | 0.2546 (3207, 1) | 0.2585, 0.2581, 0.2585, 0.2578 |
| conv:2 | CONVERGED | 6607 | 3 (4207, 5007, 5807) | 0.94 | 0.2624 (3006, 1) | 0.2649, 0.2660, 0.2652, 0.2638 |
| attn:0 | CONVERGED | 10007 | 3 (5407, 7607, 9207) | 1.94 | 0.3001 (8407, 2) | 0.3038, 0.3048, 0.3045, 0.3050 |
| attn:1 | CONVERGED | 10007 | 3 (6807, 8007, 9207) | 1.94 | 0.2918 (8407, 2) | 0.2953, 0.2966, 0.2951, 0.2935 |
| attn:2 | NOT CONVERGED at cap | 10221 | 3 (7607, 9007, 9807) | 2.00 | 0.3056 (8207, 2) | 0.3113, 0.3111, 0.3090, 0.3094 |
- 28k converged conv:1: the reported checkpoint is its PHASE-ONE checkpoint (step 3207, run 3's own best-val file): the continuation never went below it; 28kc - 28k1p is exactly 0 for this seed (the same file in the same batch)
- 28k converged conv:2: the reported checkpoint is its PHASE-ONE checkpoint (step 3006, run 3's own best-val file): the continuation never went below it; 28kc - 28k1p is exactly 0 for this seed (the same file in the same batch)

- 4k converged: not trained / not copied here

## Main evaluation (InfographicVQA val first 2,000; DocVQA val every 2nd, first 2,000; one batch)

### InfographicVQA: n = 2000, stock-280 0.4581

- CNN 28k converged (seeds 3): gain +0.0218 [+0.0109, +0.0326]; seed gains s0 +0.0266, s1 +0.0221, s2 +0.0167 (spread 0.0099)
  - gap closed (stock-560 0.5505): 23.6% [12.1%, 34.3%]
- CNN 28k one pass, cosine (run 3) (seeds 3): gain +0.0210 [+0.0101, +0.0314]; seed gains s0 +0.0240, s1 +0.0221, s2 +0.0167 (spread 0.0073)
  - gap closed (stock-560 0.5505): 22.7% [11.3%, 33.0%]
- CNN 4k one pass (run-2 Run A CNN / run-1 Transformer finals) (seeds 3): gain +0.0199 [+0.0099, +0.0305]; seed gains s0 +0.0200, s1 +0.0205, s2 +0.0192 (spread 0.0014)
  - gap closed (stock-560 0.5505): 21.5% [11.4%, 32.1%]
  - CNN 28k converged minus 28k one pass (same batch, paired): +0.0009 [-0.0011, +0.0028]; per-seed differences s0 +0.0026, s1 +0.0000, s2 +0.0000
  - sensitivity: without the 0 near-duplicate questions: +0.0009 [-0.0011, +0.0028]
  - CNN 28k converged minus 4k one pass (more data and training to convergence versus the original 4k recipe; reported without a verdict; same batch, paired): +0.0019 [-0.0047, +0.0083]
- Transformer 28k converged (seeds 3, NOT CONVERGED: ['attn:2 (NOT CONVERGED at cap)']): gain +0.0167 [+0.0050, +0.0290]; seed gains s0 +0.0213, s1 +0.0141, s2 +0.0148 (spread 0.0072)
  - gap closed (stock-560 0.5505): 18.1% [5.8%, 30.0%]
- Transformer 28k one pass, cosine (run 3) (seeds 3): gain +0.0020 [-0.0067, +0.0107]; seed gains s0 +0.0026, s1 +0.0032, s2 +0.0000 (spread 0.0032)
  - gap closed (stock-560 0.5505): 2.1% [-7.9%, 11.3%]
- Transformer 4k one pass (run-2 Run A CNN / run-1 Transformer finals) (seeds 3): gain -0.0146 [-0.0271, -0.0022]; seed gains s0 -0.0171, s1 -0.0129, s2 -0.0139 (spread 0.0041)
  - gap closed (stock-560 0.5505): -15.8% [-32.4%, -2.2%]
  - Transformer 28k converged minus 28k one pass (same batch, paired): +0.0148 [+0.0072, +0.0225]; per-seed differences s0 +0.0186, s1 +0.0109, s2 +0.0148
  - sensitivity: without the 0 near-duplicate questions: +0.0148 [+0.0072, +0.0225]
  - Transformer 28k converged minus 4k one pass (more data and training to convergence versus the original 4k recipe; reported without a verdict; same batch, paired): +0.0314 [+0.0217, +0.0405]
- CNN minus Transformer at 28k converged (same batch): +0.0051 [-0.0045, +0.0145]; larger seed spread 0.0099 -> no difference claimed (CI includes 0)

### DocVQA: n = 2000, stock-280 0.7764

- CNN 28k converged (seeds 3): gain +0.0282 [+0.0183, +0.0388]; seed gains s0 +0.0280, s1 +0.0271, s2 +0.0295 (spread 0.0025)
  - gap closed (stock-560 0.8454): 40.9% [29.0%, 53.2%]
- CNN 28k one pass, cosine (run 3) (seeds 3): gain +0.0283 [+0.0183, +0.0383]; seed gains s0 +0.0284, s1 +0.0271, s2 +0.0295 (spread 0.0025)
  - gap closed (stock-560 0.8454): 41.0% [28.8%, 53.5%]
- CNN 4k one pass (run-2 Run A CNN / run-1 Transformer finals) (seeds 3): gain +0.0184 [+0.0085, +0.0279]; seed gains s0 +0.0249, s1 +0.0120, s2 +0.0184 (spread 0.0130)
  - gap closed (stock-560 0.8454): 26.7% [13.2%, 39.1%]
  - CNN 28k converged minus 28k one pass (same batch, paired): -0.0001 [-0.0016, +0.0013]; per-seed differences s0 -0.0004, s1 +0.0000, s2 +0.0000
  - sensitivity: without the 2 near-duplicate questions: -0.0001 [-0.0016, +0.0014]
  - CNN 28k converged minus 4k one pass (more data and training to convergence versus the original 4k recipe; reported without a verdict; same batch, paired): +0.0098 [+0.0050, +0.0148]
- Transformer 28k converged (seeds 3, NOT CONVERGED: ['attn:2 (NOT CONVERGED at cap)']): gain +0.0150 [+0.0037, +0.0261]; seed gains s0 +0.0191, s1 +0.0165, s2 +0.0095 (spread 0.0096)
  - gap closed (stock-560 0.8454): 21.8% [5.8%, 35.2%]
- Transformer 28k one pass, cosine (run 3) (seeds 3): gain +0.0027 [-0.0056, +0.0105]; seed gains s0 +0.0012, s1 +0.0070, s2 +0.0000 (spread 0.0070)
  - gap closed (stock-560 0.8454): 3.9% [-9.0%, 14.2%]
- Transformer 4k one pass (run-2 Run A CNN / run-1 Transformer finals) (seeds 3): gain +0.0019 [-0.0092, +0.0126]; seed gains s0 -0.0044, s1 +0.0041, s2 +0.0061 (spread 0.0106)
  - gap closed (stock-560 0.8454): 2.8% [-15.0%, 17.3%]
  - Transformer 28k converged minus 28k one pass (same batch, paired): +0.0123 [+0.0062, +0.0183]; per-seed differences s0 +0.0179, s1 +0.0096, s2 +0.0095
  - sensitivity: without the 2 near-duplicate questions: +0.0125 [+0.0065, +0.0187]
  - Transformer 28k converged minus 4k one pass (more data and training to convergence versus the original 4k recipe; reported without a verdict; same batch, paired): +0.0131 [+0.0057, +0.0209]
- CNN minus Transformer at 28k converged (same batch): +0.0132 [+0.0057, +0.0209]; larger seed spread 0.0096 -> difference holds (CI excludes 0, above the seed spread)

Leakage: same split as run 3 (scripts/88, held-out by image, 4-bit near-duplicate guard against the eight evaluation sets and the held-out images); the 28k checkpoints are leak-checked only against the eight evaluation sets of this run; do not evaluate them on other benchmarks without a new check.

