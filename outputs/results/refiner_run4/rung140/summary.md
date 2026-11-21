# Verdicts (rules fixed before results)

- 28k converged conv:1: the reported checkpoint is its PHASE-ONE checkpoint (step 3207, run 3's own best-val file): the continuation never went below it; 28kc - 28k1p is exactly 0 for this seed (the same file in the same batch)
- CONVERGED: 6 of 6 arms; every arm converged
- Rung 140: training to convergence does not improve accuracy over one pass at this rung (CNN 28k converged minus 28k one pass, same batch, CI lower bounds: InfographicVQA -0.0007, DocVQA +0.0020); every arm used converged
  - sensitivity (near-duplicate questions removed): same verdict (lower bounds -0.0007 / +0.0021)
  - Transformer, reported without a verdict: 28k converged - 28k one pass CI lower bounds +0.0024 / +0.0117
- (no verdict) Transformer 28k converged minus 4k one pass, DocVQA (more data and training to convergence versus the original 4k recipe): +0.0261 [+0.0171, +0.0354]
- (no verdict) Transformer 28k converged minus 4k one pass, InfographicVQA (more data and training to convergence versus the original 4k recipe): +0.0159 [+0.0067, +0.0248]
- (no verdict) CNN 28k converged minus 4k one pass, DocVQA (more data and training to convergence versus the original 4k recipe): +0.0185 [+0.0114, +0.0252]
- (no verdict) CNN 28k converged minus 4k one pass, InfographicVQA (more data and training to convergence versus the original 4k recipe): +0.0201 [+0.0122, +0.0286]
- Rung 140: DATA HELPS (converged, data-only) NOT EVALUABLE: no 4k control in this launch
- CNN vs Transformer at 28k converged, InfographicVQA: +0.0197 [+0.0104, +0.0286], seed spread 0.0121 -> difference holds (CI excludes 0 and exceeds the seed spread)
- CNN vs Transformer at 28k converged, DocVQA: +0.0197 [+0.0106, +0.0290], seed spread 0.0114 -> difference holds (CI excludes 0 and exceeds the seed spread)
- Gap closed, CNN 28k converged: InfographicVQA 30.4%, DocVQA 42.9%, gain CIs exclude 0: True -> small
- Gap closed, Transformer 28k converged: InfographicVQA 13.3%, DocVQA 28.5%, gain CIs exclude 0: True -> small
- Gap closed, CNN 28k one pass, cosine (run 3) (information): InfographicVQA 27.9%, DocVQA 39.2%, gain CIs exclude 0: True -> small
- Gap closed, Transformer 28k one pass, cosine (run 3) (information): InfographicVQA 4.8%, DocVQA 14.8%, gain CIs exclude 0: False -> small
- Gap closed, CNN 4k one pass (run-2 Run A CNN / run-1 Transformer finals) (information): InfographicVQA 12.9%, DocVQA 29.4%, gain CIs exclude 0: True -> small
- Gap closed, Transformer 4k one pass (run-2 Run A CNN / run-1 Transformer finals) (information): InfographicVQA -0.6%, DocVQA 9.4%, gain CIs exclude 0: False -> small
- Gap-closed rule (run 2's, unchanged; 28k converged families): neither STRONG nor MODERATE
- Run 3's one-pass rows (28k1p) are reported as 'one pass, cosine'; their verdicts are run 3's (its own rule, its own summary).

# Refiner run 4 summary, rung 140 (two-phase procedure: one cosine pass, then continued with halving on plateau)

## Convergence (per arm)

- 28k converged: phase one 3407 cosine steps (27272 rows listed, warm-up 136, git cb636fa); continuation from step 3407 (init sha256 `e846638deb4abf5f`, hash OK True), lr ramp 0.0001 -> 0.0003 over 50 steps, cap 10221 steps (step cap), ended at step 10407 (all arms stopped); 3407 steps per pass; 3.841 samples/s (last session); git e3bb6ed3afd8a9838ba4f20dfe05e197b222f846; resumed 0 time(s), all hashes OK True

| 28k converged arm | status | stop step | halvings (steps) | passes seen | best val KL (step, phase) | last four val KL |
|---|---|---|---|---|---|---|
| conv:0 | CONVERGED | 6607 | 3 (4207, 5007, 5807) | 0.94 | 0.5081 (6407, 2) | 0.5105, 0.5118, 0.5081, 0.5104 |
| conv:1 | CONVERGED | 6607 | 3 (4207, 5007, 5807) | 0.94 | 0.5063 (3207, 1) | 0.5124, 0.5125, 0.5103, 0.5102 |
| conv:2 | CONVERGED | 6607 | 3 (4207, 5007, 5807) | 0.94 | 0.5045 (6407, 2) | 0.5051, 0.5065, 0.5045, 0.5045 |
| attn:0 | CONVERGED | 10407 | 3 (4207, 8207, 9607) | 2.05 | 0.5206 (10207, 2) | 0.5213, 0.5220, 0.5206, 0.5241 |
| attn:1 | CONVERGED | 9407 | 3 (4207, 6807, 8607) | 1.76 | 0.5364 (9007, 2) | 0.5376, 0.5364, 0.5376, 0.5401 |
| attn:2 | CONVERGED | 8207 | 3 (4207, 5007, 7407) | 1.41 | 0.5108 (6607, 2) | 0.5215, 0.5182, 0.5240, 0.5216 |
- 28k converged conv:1: the reported checkpoint is its PHASE-ONE checkpoint (step 3207, run 3's own best-val file): the continuation never went below it; 28kc - 28k1p is exactly 0 for this seed (the same file in the same batch)

- 4k converged: not trained / not copied here

## Main evaluation (InfographicVQA val first 2,000; DocVQA val every 2nd, first 2,000; one batch)

### InfographicVQA: n = 2000, stock-140 0.3419

- CNN 28k converged (seeds 3): gain +0.0348 [+0.0230, +0.0471]; seed gains s0 +0.0284, s1 +0.0404, s2 +0.0357 (spread 0.0121)
  - gap closed (stock-280 0.4565): 30.4% [21.1%, 40.7%]
- CNN 28k one pass, cosine (run 3) (seeds 3): gain +0.0319 [+0.0197, +0.0445]; seed gains s0 +0.0281, s1 +0.0404, s2 +0.0272 (spread 0.0132)
  - gap closed (stock-280 0.4565): 27.9% [18.0%, 38.5%]
- CNN 4k one pass (run-2 Run A CNN / run-1 Transformer finals) (seeds 3): gain +0.0147 [+0.0042, +0.0257]; seed gains s0 +0.0145, s1 +0.0114, s2 +0.0182 (spread 0.0068)
  - gap closed (stock-280 0.4565): 12.9% [3.7%, 21.7%]
  - CNN 28k converged minus 28k one pass (same batch, paired): +0.0029 [-0.0007, +0.0065]; per-seed differences s0 +0.0002, s1 +0.0000, s2 +0.0085
  - sensitivity: without the 0 near-duplicate questions: +0.0029 [-0.0007, +0.0065]
  - CNN 28k converged minus 4k one pass (more data and training to convergence versus the original 4k recipe; reported without a verdict; same batch, paired): +0.0201 [+0.0122, +0.0286]
- Transformer 28k converged (seeds 3): gain +0.0152 [+0.0029, +0.0282]; seed gains s0 +0.0208, s1 +0.0119, s2 +0.0129 (spread 0.0089)
  - gap closed (stock-280 0.4565): 13.3% [2.7%, 23.7%]
- Transformer 28k one pass, cosine (run 3) (seeds 3): gain +0.0055 [-0.0074, +0.0183]; seed gains s0 -0.0009, s1 +0.0047, s2 +0.0127 (spread 0.0135)
  - gap closed (stock-280 0.4565): 4.8% [-6.8%, 15.0%]
- Transformer 4k one pass (run-2 Run A CNN / run-1 Transformer finals) (seeds 3): gain -0.0007 [-0.0127, +0.0112]; seed gains s0 -0.0168, s1 +0.0108, s2 +0.0040 (spread 0.0277)
  - gap closed (stock-280 0.4565): -0.6% [-11.8%, 9.5%]
  - Transformer 28k converged minus 28k one pass (same batch, paired): +0.0097 [+0.0024, +0.0176]; per-seed differences s0 +0.0217, s1 +0.0072, s2 +0.0002
  - sensitivity: without the 0 near-duplicate questions: +0.0097 [+0.0024, +0.0176]
  - Transformer 28k converged minus 4k one pass (more data and training to convergence versus the original 4k recipe; reported without a verdict; same batch, paired): +0.0159 [+0.0067, +0.0248]
- CNN minus Transformer at 28k converged (same batch): +0.0197 [+0.0104, +0.0286]; larger seed spread 0.0121 -> difference holds (CI excludes 0, above the seed spread)

### DocVQA: n = 2000, stock-140 0.6398

- CNN 28k converged (seeds 3): gain +0.0587 [+0.0454, +0.0723]; seed gains s0 +0.0578, s1 +0.0614, s2 +0.0571 (spread 0.0043)
  - gap closed (stock-280 0.7768): 42.9% [33.9%, 52.0%]
- CNN 28k one pass, cosine (run 3) (seeds 3): gain +0.0537 [+0.0402, +0.0671]; seed gains s0 +0.0530, s1 +0.0614, s2 +0.0468 (spread 0.0145)
  - gap closed (stock-280 0.7768): 39.2% [30.0%, 47.9%]
- CNN 4k one pass (run-2 Run A CNN / run-1 Transformer finals) (seeds 3): gain +0.0403 [+0.0285, +0.0525]; seed gains s0 +0.0403, s1 +0.0364, s2 +0.0441 (spread 0.0077)
  - gap closed (stock-280 0.7768): 29.4% [21.5%, 37.5%]
  - CNN 28k converged minus 28k one pass (same batch, paired): +0.0050 [+0.0020, +0.0082]; per-seed differences s0 +0.0048, s1 +0.0000, s2 +0.0103
  - sensitivity: without the 2 near-duplicate questions: +0.0050 [+0.0021, +0.0082]
  - CNN 28k converged minus 4k one pass (more data and training to convergence versus the original 4k recipe; reported without a verdict; same batch, paired): +0.0185 [+0.0114, +0.0252]
- Transformer 28k converged (seeds 3): gain +0.0390 [+0.0255, +0.0535]; seed gains s0 +0.0459, s1 +0.0367, s2 +0.0345 (spread 0.0114)
  - gap closed (stock-280 0.7768): 28.5% [19.4%, 37.8%]
- Transformer 28k one pass, cosine (run 3) (seeds 3): gain +0.0203 [+0.0067, +0.0344]; seed gains s0 +0.0154, s1 +0.0225, s2 +0.0230 (spread 0.0076)
  - gap closed (stock-280 0.7768): 14.8% [4.9%, 24.4%]
- Transformer 4k one pass (run-2 Run A CNN / run-1 Transformer finals) (seeds 3): gain +0.0129 [+0.0003, +0.0257]; seed gains s0 +0.0057, s1 +0.0140, s2 +0.0191 (spread 0.0134)
  - gap closed (stock-280 0.7768): 9.4% [0.2%, 18.3%]
  - Transformer 28k converged minus 28k one pass (same batch, paired): +0.0187 [+0.0117, +0.0261]; per-seed differences s0 +0.0305, s1 +0.0142, s2 +0.0115
  - sensitivity: without the 2 near-duplicate questions: +0.0187 [+0.0118, +0.0260]
  - Transformer 28k converged minus 4k one pass (more data and training to convergence versus the original 4k recipe; reported without a verdict; same batch, paired): +0.0261 [+0.0171, +0.0354]
- CNN minus Transformer at 28k converged (same batch): +0.0197 [+0.0106, +0.0290]; larger seed spread 0.0114 -> difference holds (CI excludes 0, above the seed spread)

## Never trained on (OCRBench, AI2D, MMStar, POPE): reported without a verdict

### OCRBench: n = 1000, stock-140 0.6950

- CNN 28k converged (seeds 3): gain +0.0277 [+0.0117, +0.0453]; seed gains s0 +0.0290, s1 +0.0260, s2 +0.0280 (spread 0.0030)
- CNN 28k one pass, cosine (run 3) (seeds 3): gain +0.0230 [+0.0067, +0.0403]; seed gains s0 +0.0250, s1 +0.0260, s2 +0.0180 (spread 0.0080)
  - 28k converged minus 28k one pass (same batch): +0.0047 [-0.0010, +0.0100]
- Transformer 28k converged (seeds 3): gain -0.0107 [-0.0270, +0.0063]; seed gains s0 -0.0120, s1 -0.0130, s2 -0.0070 (spread 0.0060)
- Transformer 28k one pass, cosine (run 3) (seeds 3): gain -0.0300 [-0.0480, -0.0107]; seed gains s0 -0.0390, s1 -0.0320, s2 -0.0190 (spread 0.0200)
  - 28k converged minus 28k one pass (same batch): +0.0193 [+0.0090, +0.0297]

### AI2D: n = 1544, stock-140 0.7209

- CNN 28k converged (seeds 3): gain -0.0039 [-0.0145, +0.0073]; seed gains s0 -0.0013, s1 -0.0065, s2 -0.0039 (spread 0.0052)
- CNN 28k one pass, cosine (run 3) (seeds 3): gain -0.0073 [-0.0186, +0.0043]; seed gains s0 -0.0026, s1 -0.0065, s2 -0.0130 (spread 0.0104)
  - 28k converged minus 28k one pass (same batch): +0.0035 [-0.0013, +0.0080]
- Transformer 28k converged (seeds 3): gain -0.0119 [-0.0255, +0.0019]; seed gains s0 -0.0194, s1 -0.0052, s2 -0.0110 (spread 0.0142)
- Transformer 28k one pass, cosine (run 3) (seeds 3): gain -0.0164 [-0.0313, -0.0022]; seed gains s0 -0.0220, s1 -0.0110, s2 -0.0162 (spread 0.0110)
  - 28k converged minus 28k one pass (same batch): +0.0045 [-0.0035, +0.0127]

### MMStar: n = 1500, stock-140 0.3327

- CNN 28k converged (seeds 3): gain +0.0031 [-0.0118, +0.0173]; seed gains s0 +0.0080, s1 +0.0033, s2 -0.0020 (spread 0.0100)
- CNN 28k one pass, cosine (run 3) (seeds 3): gain +0.0013 [-0.0140, +0.0158]; seed gains s0 +0.0073, s1 +0.0033, s2 -0.0067 (spread 0.0140)
  - 28k converged minus 28k one pass (same batch): +0.0018 [-0.0029, +0.0067]
- Transformer 28k converged (seeds 3): gain -0.0062 [-0.0218, +0.0091]; seed gains s0 -0.0047, s1 -0.0100, s2 -0.0040 (spread 0.0060)
- Transformer 28k one pass, cosine (run 3) (seeds 3): gain -0.0158 [-0.0318, -0.0004]; seed gains s0 -0.0173, s1 -0.0200, s2 -0.0100 (spread 0.0100)
  - 28k converged minus 28k one pass (same batch): +0.0096 [+0.0007, +0.0184]

### POPE: n = 1800, stock-140 0.8511

- CNN 28k converged (seeds 3): gain -0.0081 [-0.0183, +0.0026]; seed gains s0 -0.0089, s1 -0.0067, s2 -0.0089 (spread 0.0022)
- CNN 28k one pass, cosine (run 3) (seeds 3): gain -0.0026 [-0.0124, +0.0074]; seed gains s0 +0.0011, s1 -0.0067, s2 -0.0022 (spread 0.0078)
  - 28k converged minus 28k one pass (same batch): -0.0056 [-0.0096, -0.0022]
- Transformer 28k converged (seeds 3): gain -0.0163 [-0.0269, -0.0056]; seed gains s0 -0.0233, s1 -0.0178, s2 -0.0078 (spread 0.0156)
- Transformer 28k one pass, cosine (run 3) (seeds 3): gain -0.0150 [-0.0256, -0.0037]; seed gains s0 -0.0228, s1 -0.0083, s2 -0.0139 (spread 0.0144)
  - 28k converged minus 28k one pass (same batch): -0.0013 [-0.0076, +0.0048]

Leakage: same split as run 3 (scripts/88, held-out by image, 4-bit near-duplicate guard against the eight evaluation sets and the held-out images); the 28k checkpoints are leak-checked only against the eight evaluation sets of this run; do not evaluate them on other benchmarks without a new check.

