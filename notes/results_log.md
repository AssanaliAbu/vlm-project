# Results log

One row per run. Unless noted: `google/gemma-4-E4B-it`, transformers 5.15.0, bf16, non-thinking, greedy decoding (`max_new_tokens=32`), prompt = image + question + "\nAnswer the question using a single word or phrase.", ANLS (τ = 0.5), full val splits from `lmms-lab/DocVQA`. 95% CIs are bootstrap over items. No git repo yet, so runs are identified by script and checkpoint path.

## 2026-11-05: Arm A vs stock budgets (untrained)

Script: `smoke_armA.py` (pod: `/workspace/results/smoke_armA/`, per-item preds in `preds.jsonl`). RTX A5000, 1.7 s per question for all 4 settings, 15,451 s total.

| Setting | Image tokens (median, InfoVQA) | InfographicVQA val (n=2,801) | DocVQA val (n=5,349) |
|---|---|---|---|
| Stock-140 | 126 | 0.351 [0.334, 0.368] | 0.653 [0.641, 0.665] |
| Stock-280 | — | 0.467 [0.450, 0.485] | 0.783 [0.773, 0.793] |
| Stock-560 | 532 | 0.561 [0.544, 0.578] | 0.851 [0.842, 0.860] |
| **Arm A (6×6 at 560-budget res)** | 126 | **0.261** [0.245, 0.276] | **0.326** [0.315, 0.339] |

Paired: Arm A − Stock-140 = −0.090 [−0.106, −0.075] (InfoVQA), −0.327 [−0.340, −0.314] (DocVQA).

**Reading:** at the same token count, 6×6 pooling of the full-resolution patches is much **worse** than 3×3 pooling of a downscaled image. The failures are wrong readings (wrong digits and names, more "Not provided"), not format or parsing errors. So averaging 36 high-res ViT patch features destroys glyph information that the ViT keeps when it sees a smaller image. The merger has a large gap to recover: first target is Stock-140, stretch target is Stock-280/560.

## 2026-11-06: Arm B, quick pilot (post-pool MLP, 6×6, 140 tokens)

Train: `scripts/08_train.py --arm B --mix /workspace/data/mix_quick --max_samples 4000`, seed 0, lr 1e-3 (20-step warmup, cosine to 10%), accum 8, 499 steps, 3,998 samples (2 skipped: answer > 24 tokens), 2,106 s on RTX A5000 (1.90 samples/s, ~$0.16). 492,608 trainable params, Gemma frozen. Loss = KL(teacher 3×3 pool of the same patches ‖ student 6×6 + merger) on teacher-forced answer tokens; KL 1.22 → 0.64. Mix manifest sha256 `878b43aa…99b3` (4,000 Cauldron train-split images: InfoVQA 1,400 · DocVQA 1,400 · ChartQA 600 · TextVQA 600; dedup removed 2 DocVQA-val matches). Checkpoint: `outputs/ckpt/armB_quick_s0/merger_final.pt` (also on pod). Eval: `scripts/09_eval_quick.py`, same prompt/decoding/ANLS as the Arm A run, preds in `preds_armB-6x6.jsonl`.

| | InfographicVQA val (n=2,801) | DocVQA val (n=5,349) |
|---|---|---|
| Arm A (untrained 6×6) | 0.261 | 0.326 |
| **Arm B** | **0.307** [0.292, 0.322] | **0.466** [0.453, 0.477] |
| Stock-140 | 0.351 | 0.653 |
| Arm B − Arm A (paired) | **+0.046** [+0.033, +0.060] | **+0.139** [+0.129, +0.150] |
| Arm B − Stock-140 (paired) | −0.044 [−0.059, −0.029] | −0.187 [−0.201, −0.174] |
| Share of the A → Stock-140 gap closed | ~51% | ~43% |

**Reading:** a 0.5M MLP that sees only the averaged token, trained 35 min on 4K samples, recovers about half the gap to Stock-140. It still stays clearly below Stock-140. Caveat: the mix includes InfoVQA/DocVQA *train* splits, so part of the gain may be in-domain adaptation. Arm B is the capacity control the window-aware mergers (CA/Conv/Attn) must beat on the same mix.

## 2026-11-06: Arm P, quick pilot (no merger, 6×6 + trained projector, VisionZip‡-style)

Train: `scripts/08_train.py --arm none --train_projector --mix /workspace/data/mix_quick --max_samples 4000`, **code = commit `7a47506`** (pod checkout predates `git archive`, so `summary.json` says `"git": "no git repo"`; sha256 of `08_train.py`, `09_eval_quick.py`, `modules.py` on the pod in `/workspace/ckpt/armP_code_sha256.txt` match `git show 7a47506:<file>` exactly). Seed 0, projector lr 1e-4 (20-step warmup, cosine to 10%), accum 8, 499 steps, 3,998 samples, 2,098 s on RTX A5000 (1.91 samples/s). Trainable: `model.embed_vision.weight` only, 1,966,080 params (vision tower + LLM frozen; rule 1 amendment). Teacher used the frozen original projector. KL 1.30 → 0.57 (Arm B ended at 0.64). Same mix sha `878b43aa…99b3`. Eval: `scripts/09_eval_quick.py` at **commit `16c43c8`**, preds in `preds_armP-6x6.jsonl`.

| | InfographicVQA val (n=2,801) | DocVQA val (n=5,349) |
|---|---|---|
| Arm A (untrained 6×6) | 0.261 | 0.326 |
| Arm B (0.49M merger) | 0.307 | 0.466 |
| **Arm P (1.97M projector)** | **0.314** [0.298, 0.330] | **0.470** [0.457, 0.482] |
| Stock-140 | 0.351 | 0.653 |
| Arm P − Arm A (paired) | +0.053 [+0.041, +0.066] | +0.143 [+0.133, +0.154] |
| **Arm P − Arm B (paired)** | **+0.007 [−0.002, +0.017]** | **+0.004 [−0.003, +0.011]** |
| Arm P − Stock-140 (paired) | −0.037 [−0.052, −0.022] | −0.183 [−0.197, −0.171] |

**Reading:** retuning the projector (4× the parameters, VisionZip‡'s recipe) and a 0.5M post-pool MLP land in the same place; the difference is not significant on either set. Its lower train KL (0.57 vs 0.64) does not transfer to eval. Both mechanisms only re-map the *averaged* token, and both plateau about 0.04 (InfoVQA) / 0.18 (DocVQA) below Stock-140. This is consistent with the bottleneck being **information destroyed by the 6×6 average**, not a distribution mismatch the LLM can't read: anything that sees only the average hits the same ceiling. The test is whether a merger that reads the unpooled window (CA / S2D / Attn) breaks through it.

## 2026-11-06: Arm B re-run on committed code (reproducibility check)

Train + eval from **commit `16c43c8`** (`git archive` checkout `/workspace/code/16c43c8…/`, `"git"` recorded in `summary.json`). Identical arguments, seed 0, mix sha `878b43aa…99b3`, 499 steps, 3,998 samples, 2,044 s. Final logged KL 0.627 (original run: 0.641; the same LR at every logged step). Checkpoint `/workspace/ckpt_rerun/armB_quick_s0/merger_final.pt`, preds `preds_armB-6x6-rerun.jsonl`. **This run replaces the original Arm B as the reference** (the original's exact code is unrecoverable; equivalent by inspection only).

| | InfographicVQA val | DocVQA val |
|---|---|---|
| Arm B (original, pre-git code) | 0.307 | 0.466 |
| **Arm B re-run (`16c43c8`)** | **0.313** [0.297, 0.327] | **0.473** [0.461, 0.486] |
| Re-run − original (paired) | +0.006 [−0.003, +0.015] | +0.007 [+0.001, +0.015] |
| Re-run − Stock-140 (paired) | −0.038 [−0.053, −0.024] | −0.180 [−0.193, −0.167] |
| Arm P − Arm B re-run | +0.001 | −0.003 |

**Reading:** two nominally identical runs differ by about 0.006–0.007 ANLS, and on DocVQA the paired CI even excludes 0. Possible causes are non-deterministic CUDA kernels (bf16 attention/matmul reductions, not seeded away) and any untracked difference in the original code. The paired bootstrap resamples *items*, not *training runs*, so it does not cover this variance. **Consequence:** differences between trained arms below about 0.01 are within run-to-run noise. Key comparisons need ≥3 seeds per arm, with the seed variance reported next to the item-level CI. P vs B is a tie under either reference.

## 2026-11-10: Resolution-sensitive subset (analysis of stored predictions, no new runs)

Script: `scripts/14_resolution_sensitive_subset.py`; output in `outputs/results/smoke_armA/summary_resolution_sensitive_subset.txt`. Right = ANLS ≥ 0.5. Subset = Stock-140 wrong and Stock-560 right (the questions that need resolution; logic from VTC-Bench, arXiv 2510.07143).

| | InfographicVQA val | DocVQA val |
|---|---|---|
| Subset size | 708 of 2,801 (25.3%) | 1,063 of 5,349 (19.9%) |
| Arm A right on the subset | 20.1% | 15.0% |
| Arm B (re-run) right on the subset | 23.7% | 26.5% |
| Arm P right on the subset | 24.0% | 26.5% |
| Stock-280 right on the subset | 56.6% | 69.7% |
| Arm B vs Stock-140 over all questions: wins / losses | 230 / 315 | 336 / 1,202 |
| Accuracy: Stock-140 | 0.386 | 0.689 |
| Accuracy: oracle max(Stock-140, Arm B) | 0.468 | 0.752 |
| Accuracy: Stock-280 | 0.500 | 0.807 |

**Reading:** the high-res 6×6 path answers some questions the downscaled path cannot, even untrained (Arm A). An oracle combining Stock-140 with Arm B gains 0.06–0.08 accuracy over Stock-140, but stays below Stock-280. The oracle is an upper bound (any two different models inflate it). This motivated the hybrid pilot: Stock-140 tokens as the base, high-res residual on top (`notes/decisions.md`, 2026-11-10).

## 2026-11-10: Latency go/no-go (first measurement; `latency_v2` will confirm)

`scripts/13_latency.py`, commit `199cebb`, pod `9yaespnw20v7jv` (NVIDIA A40), bs 1, 60 items (30 InfoVQA + 30 DocVQA val), 5 warm-ups, medians, non-thinking, bf16, HF `generate(max_new_tokens=1)`. Files: `outputs/results/latency/`. Caveats: the vision time comes from a separate pass before the TTFT pass (fixed in `scripts/15_latency_hooks.py`, queued to run after the pipeline); a test process overlapped this run for about 15 s. TTFT excludes CPU preprocessing.

| Setting | Image tokens | ViT patches | TTFT ms | Vision ms | TTFT − vision ms | TTFT vs Stock-560 |
|---|---|---|---|---|---|---|
| Stock-140 | 123 | 1,107 | 105.4 | 32.0 | 71.9 | 0.46× |
| Stock-280 | 266 | 2,394 | 124.9 | 48.0 | 76.2 | 0.55× |
| Stock-560 | 530 | 4,770 | 227.5 | 114.0 | 113.2 | 1.00× |
| Arm A (6×6 at 560-budget resolution) | 123 | 4,428 | 186.9 | 113.8 | 71.5 | 0.82× |
| Hybrid (Stock-140 + high-res ViT pass) | 123 | 5,535 | 218.9 | 146.1 | 70.3 | 0.97× |

Ratios are medians of per-item ratios. Arm A / Stock-280 = 1.49×.

**Reading:**
- **The vision encoder is about half of TTFT at high resolution** (114 of 228 ms for Stock-560). Cutting 530 → 123 tokens while keeping the ViT at high resolution (Arm A) saves only 41 ms (18%). Downscaling saves 103 ms (Stock-280, 45%) or 122 ms (Stock-140, 54%), because it shrinks the ViT input too.
- **The 6×6 design is dominated on TTFT.** Any 6×6 arm costs 187 ms, 1.49× Stock-280 (125 ms), and Stock-280 scores 0.467 / 0.783 against Arm B's 0.313 / 0.473. README RQ4 ("keep resolution and merge smarter beats downscale and pool on accuracy vs measured latency") is answered **no** on this GPU.
- **The hybrid costs the same as Stock-560** (219 vs 228 ms). It cannot win on TTFT, since its training teacher is about Stock-560. Its only possible advantage is token count (context length, KV-cache memory, many images).
- **The same bound applies to every post-encoder token reducer** (FastV, VisionZip, SparseVLM, learned mergers) run at high resolution on this model: at most about 18% TTFT saving at 140 tokens, whatever the method. On Gemma 4 E4B, resolution is the efficient lever, not token count.
- Scope: one GPU (A40), bf16, HF `generate` with its fixed overhead, batch size 1. Ratios may differ on phone-class hardware.

## 2026-11-10: Hybrid pilot (Stock-140 base + residual), arm H and control Bwide

Pod `9yaespnw20v7jv` (A40), commit `199cebb`, pipeline `scripts/run_hybrid_pilot.sh` (04:26–about 09:00 UTC). Step 0 passed for both arms (`outputs/logs_hybrid/step0_*.log`). Both arms: 499 steps, 3,998 samples, seed 0, lr 1e-3, mix sha `878b43aa…99b3`, 0 misaligned samples, Gemma fully frozen. Student input = stock-140 (max_soft_tokens 140, 3×3 pool); teacher = high-res patches pooled 3×3. Arm `H` (`HiResConv`, 1,402,656 params, reads the 5,040 high-res patches): 1.53 samples/s, mean train KL over the last 100 steps 0.524. Control `Bwide` (MLP on the stock-140 token only, 1,402,512 params, no high-res input): 1.54 samples/s, last-100 KL 0.553. Eval: `scripts/12_eval_hybrid.py`, full val; preds `preds_hybH.jsonl`, `preds_hybBwide.jsonl`.

**Status of the control's eval when this was written (2026-11-12):** InfoVQA complete; DocVQA only the first 876 of 5,349 items had been copied off the pod before the local watcher died. The full file is being fetched; the DocVQA control numbers below are partial and will be replaced.

| | InfographicVQA val (n=2,801) | DocVQA val |
|---|---|---|
| Stock-140 | 0.351 | 0.653 (n=5,349) |
| **Arm H** | **0.367** [0.350, 0.384] | **0.685** [0.673, 0.696] (n=5,349) |
| H − Stock-140 (paired) | **+0.016** [+0.006, +0.027] | **+0.032** [+0.024, +0.039] |
| H − Stock-280 (paired) | −0.100 [−0.116, −0.084] | −0.099 [−0.109, −0.089] |
| H − Arm B re-run (paired) | +0.055 [+0.040, +0.069] | +0.212 [+0.199, +0.225] |
| **Control Bwide** | **0.376** | 0.673 (first 876 items only) |
| Bwide − Stock-140 (paired) | **+0.024** [+0.013, +0.035] | +0.017 [−0.003, +0.038] (876 items) |
| **H − Bwide (paired)** | **−0.008** [−0.018, +0.002] | +0.012 [−0.005, +0.029] (876 items) |

Resolution-sensitive subset (Stock-140 wrong, Stock-560 right; right = ANLS ≥ 0.5), InfoVQA, 708 items: Stock-280 right on 56.6%, Arm B 23.7%, Bwide 23.0%, H 19.2%. Wins/losses vs Stock-140 over all InfoVQA items: Bwide 214/137, H 168/118. DocVQA (H, full): right on 29.4% of 1,063; wins/losses 360/190.

**Reading (preliminary until the control's DocVQA eval is complete):**
- **First result that beats Stock-140 at the same token count.** Both arms are above Stock-140 with paired CIs excluding zero on InfoVQA, and H on DocVQA (+0.032, above the 0.02 bar and the ~0.007 noise floor).
- **On InfoVQA the gain does not come from the high-res patches.** The control, which never sees them, gains as much or more (+0.024 vs +0.016; H − Bwide = −0.008, CI includes 0), and recovers more of the resolution-sensitive questions (23.0% vs 19.2%). So that gain is what a small MLP on the Stock-140 tokens learns from being distilled toward Stock-560 on in-domain training images.
- **On DocVQA, H may add something beyond the control** (+0.012 on 876 items, CI includes 0). The full control eval decides.
- **Practical note:** the control costs nothing extra at inference (Stock-140 latency, 105 ms, plus a 1.4M MLP), while H costs as much as Stock-560 (219 ms). A gain that the control also gets should be claimed for the control.
- **Caveats:** one seed; the training mix contains the *train* splits of InfoVQA and DocVQA, so the gain may be in-domain adaptation and needs an out-of-domain check; both arms stay 0.10 below Stock-280.

## 2026-11-12: Oracle budget routing among Gemma's native budgets (analysis of stored predictions)

Script: `scripts/16_oracle_budget_router.py`; output `outputs/results/smoke_armA/summary_oracle_budget_router.txt`. Uses per-item predictions of Stock-140/280/560 and the measured TTFT (A40: 105 / 125 / 228 ms). Right = ANLS ≥ 0.5. Oracles are upper bounds (they also exploit chance disagreement between budgets).

| | InfographicVQA val | DocVQA val |
|---|---|---|
| Stock-140 / 280 / 560 (fixed) | 0.351 / 0.467 / 0.561 | 0.653 / 0.783 / 0.851 |
| **Oracle router** (picks the cheapest sufficient budget, pays once) | **0.602 at 122 ms** | **0.850 at 116 ms** |
| Budget picked: 140 / 280 / 560 | 73% / 16% / 11% | 79% / 15% / 6% |
| Random mixture of Stock-140/560 at the same mean latency | 0.380 | 0.669 |
| Oracle cascade (tries 140 → 280 → 560, pays for each attempt) | 0.602 at 284 ms | 0.850 at 181 ms |
| Right at a lower budget but wrong at 560 | 7.0% of questions | 2.8% |
| Right at no budget | 34.0% | 10.3% |

**Reading:** most questions do not need the high budget (73–79% are as well served by 140 tokens), so choosing the budget per question has large headroom: Stock-560 accuracy or better at about half its latency. A **cascade is the wrong design**: on InfoVQA it costs more than always running Stock-560, because a third of the questions fail at every budget and pay for all three attempts. The headroom is in deciding **up front**, before the expensive pass. A learned router must beat the random-mixture line, which is the right control. Prior work exists for the general idea (CARES, VisionThink, AwaRes; see `notes/STATE.md` section 3).

## 2026-11-12: G1 oracle test of adaptive tokenization (frozen Gemma, no training)

Pod `sl1cuffq015q1g` (L40S), commit `d417b84` (scripts `17`, `18`, `19`, `run_mixed_oracle.sh`); self-tests passed on 3 of 3 items in both passes (injected coarse == stock-140 answers; injected fine == stock high-res answers; sparse encoding of all patches == full ViT pass in fp32, max rel L2 about 2e-5). Non-thinking, greedy, same prompt and ANLS as all earlier runs. **Located subset only**: validation questions whose gold answer OCR found on the page in 1–5 places (DocVQA 250 of 295 scanned, 85%; InfographicVQA 236 of 400 scanned, 59%); biased toward extractive, readable answers. The oracle region is derived from the answer's position, so it is an upper bound for any selector. "box" = answer cells + 1 cell around (median 15 of 130 cells); "row" = the answer's token rows ± 1, full width (median 36 cells). Files: `outputs/results/mixed_oracle/`, `outputs/answer_locs/`.

**DocVQA, n = 250 (complete).** Est. TTFT is interpolated from the A40 latency table, not measured.

| Setting | ANLS | vs coarse (paired 95% CI) | Gap recovered | Image tokens | Est. TTFT ms |
|---|---|---|---|---|---|
| coarse (= Stock-140) | 0.667 | – | – | 129 | 105 |
| fine_all (Stock-560 level) | 0.824 | +0.157 [+0.111, +0.209] | – | 516 | 222 |
| append_box (coarse page + sharp tokens of the box, as image 2) | 0.794 | +0.127 [+0.079, +0.174] | 81% | 200 | 221 |
| inplace_box | 0.749 | +0.082 [+0.031, +0.135] | 52% | 182 | 220 |
| sparse_append_box (sharp tokens from a ViT pass over the box only) | 0.771 | +0.104 [+0.056, +0.156] | 66% | 200 | 125 |
| crop_box (coarse page + zoomed pixel crop as image 2, stock path) | 0.848 | +0.181 [+0.134, +0.230] | 115% | 257 | 141 |
| only_box (sharp tokens of the box, nothing else) | 0.678 | +0.011 [−0.053, +0.072] | 7% | 71 | 219 |
| append_shift_box (control: same shape, wrong place) | 0.656 | −0.011 [−0.050, +0.025] | −7% | 200 | 221 |
| append_qk_box (raw q·k picks the cells) | 0.645 | −0.022 [−0.067, +0.024] | −14% | 200 | 221 |
| append_row | 0.849 | +0.182 [+0.135, +0.231] | 116% | 284 | 227 |
| inplace_row | 0.841 | +0.174 [+0.123, +0.224] | 111% | 246 | 223 |
| **sparse_append_row** | **0.857** | +0.190 [+0.143, +0.240] | 121% | 284 | 148 |
| crop_row | 0.835 | +0.168 [+0.121, +0.218] | 107% | 254 | 141 |
| only_row | 0.817 | +0.150 [+0.099, +0.203] | 96% | 156 | 220 |
| append_shift_row (control) | 0.659 | −0.008 [−0.043, +0.024] | −5% | 284 | 227 |
| append_qk_row | 0.656 | −0.012 [−0.060, +0.038] | −7% | 284 | 227 |
| Stock-140 / 280 / 560 (stored runs, same questions) | 0.668 / 0.778 / 0.826 | | | 126 / 266 / 530 | 105 / 125 / 228 (measured) |

Paired comparisons (95% CI): append_box − shifted control +0.137 [+0.093, +0.186]; append_row − shifted control +0.190 [+0.145, +0.242]; sparse_append_box − append_box −0.022 [−0.058, +0.013]; sparse_append_row − append_row +0.008 [−0.020, +0.038]; crop_box − append_box +0.054 [+0.020, +0.090]; only_row − append_row −0.032 [−0.073, +0.010]; only_box − append_box −0.115 [−0.170, −0.063]; append_row − fine_all +0.025 [−0.013, +0.062]. Raw q·k AUROC against the oracle box cells: mean 0.54 (0.5 = chance).

**InfographicVQA, n = 236 (final; pass 2 finished 19:13 UTC).** Same pattern, with a larger gain for the zoomed crop.

| Setting | ANLS | vs coarse (paired 95% CI) | Gap recovered | Image tokens | Est. TTFT ms |
|---|---|---|---|---|---|
| coarse | 0.437 | – | – | 126 | 104 |
| fine_all | 0.601 | +0.164 [+0.104, +0.229] | – | 503 | 217 |
| append_box | 0.599 | +0.162 [+0.109, +0.220] | 99% | 184 | 220 |
| sparse_append_box | 0.586 | +0.149 [+0.100, +0.203] | 91% | 184 | 121 |
| crop_box | 0.662 | +0.225 [+0.164, +0.286] | 137% | 253 | 140 |
| only_box | 0.518 | +0.081 [+0.017, +0.146] | 49% | 58 | 218 |
| append_shift_box (control) | 0.423 | −0.014 [−0.051, +0.023] | −9% | 184 | 220 |
| append_row | 0.608 | +0.172 [+0.115, +0.230] | 104% | 252 | 224 |
| sparse_append_row | 0.608 | +0.171 [+0.116, +0.227] | 104% | 252 | 139 |
| crop_row | 0.646 | +0.209 [+0.152, +0.267] | 127% | 253 | 140 |
| only_row | 0.545 | +0.109 [+0.042, +0.171] | 66% | 126 | 219 |
| append_shift_row (control) | 0.397 | −0.039 [−0.085, +0.005] | −24% | 252 | 224 |
| append_qk_row (raw q·k) | 0.471 | +0.034 [−0.009, +0.078] | 21% | 252 | 224 |
| Stock-140 / 280 / 560 (stored, same questions) | 0.422 / 0.530 / 0.610 | | | | 105 / 125 / 228 (measured) |

Paired: append_box − shifted +0.176 [+0.121, +0.234]; append_row − shifted +0.211 [+0.155, +0.269]; sparse_append_box − append_box −0.013 [−0.052, +0.025]; sparse_append_row − append_row −0.001 [−0.035, +0.033]; crop_box − append_box +0.063 [+0.013, +0.117]; raw q·k: append_qk_row − shifted +0.073 [+0.026, +0.121], AUROC 0.54. Sparse encoding passes the 0.02 rule on InfoVQA for both regions.

Run facts: pass 1 (304 questions) 18:21–18:54 UTC at about 6.5 s/question, pass 2 (182 questions) 18:54–19:13 UTC at about 5.7 s/question; pipeline exit code 0 at 19:13:37 UTC; 486 questions × 16 settings = 7,776 predictions; summary in `outputs/results/mixed_oracle/summary.md`.

**Decision rule (fixed in `notes/decisions.md` before the run), applied to DocVQA:**
- *Mixed tokens readable:* **GO.** append_box recovers 81% and append_row 116% of the gap; both beat their shifted control by far more than 0.03 with CIs excluding 0.
- *Sparse encoding usable (within 0.02 of full-context tokens):* **yes for row** (+0.008), **marginal miss for box** (−0.022, CI includes 0).
- *Crop fallback:* also works (107–115% of the gap), with no token surgery.
- *Raw q·k:* no better than a wrong region on DocVQA, slightly better on InfoVQA; AUROC about 0.54. The selector has to be trained.

**Reading:**
- **Frozen Gemma can use a few sharp tokens when they come from the right place, and only then.** The same number of sharp tokens from a wrong place gives nothing (−0.01), so the gain is information from the answer region, not extra tokens.
- **With a perfect selector the frontier moves:** sparse_append_row reaches 0.857 at 284 tokens and an estimated 148 ms, against Stock-280's 0.778 at 125 ms and Stock-560's 0.826 at 228 ms (measured) on the same questions. The box oracle at Stock-280's cost only equals Stock-280 (0.771 vs 0.778): a tight box is too little context; a band of rows is the useful unit.
- **"Pass only the relevant tokens" works for a row band** (only_row: 96% of the gap at 156 tokens) and fails for a tight box (7%).
- **A zoomed crop as a second image is as good or better** (crop_box 0.848 > fine_all 0.824), probably because the processor upscales the crop beyond Stock-560 detail; it needs no custom token handling.
- **Order matters less than expected:** appending the sharp tokens as a second image is at least as good as weaving them into the page.
- **Limits:** oracle regions use the answer's position; one run; located subset; TTFT estimated, not measured; the trained selector does not exist yet, and the untrained q·k score does not find the region.

## 2026-11-12: G2, Gemma's own attention as the row selector (no training)

Pod `rlk1vxmd416i7j` (RTX 5090, Community, $0.69/hr), commit `6404bba` (`scripts/20`, `21`, `run_attention.sh`), 19:42–20:12 UTC, 3.6 s/question, exit code 0; eager attention; self-tests passed. 486 located questions × 10 settings; files in `outputs/results/attn_selector/` (commit `c97d4ea`). Selector: row attention at the last question token, relative to the token right after the image, **layer 29 of 42**, chosen on the calibration half (first 125 DocVQA located questions; row AUROC there: raw best layer 0.776, relative best layer 0.809, all layers averaged 0.583 / 0.701). All claims below use the held-out questions: 125 DocVQA + 236 InfographicVQA.

**Localization (row AUROC of the chosen attention against the oracle rows; 0.5 = chance):** DocVQA 0.826, InfoVQA 0.658, pooled 0.716. Share of the oracle rows inside the 3-row attention band: DocVQA 0.79 (random band 0.36), InfoVQA 0.53 (0.28). Per layer on the held-out set, attention read at the last prompt token localizes better than at the last question token (layer 29: 0.785 vs 0.707 raw / 0.716 relative); layers 23, 29, 35, 41 stand out, the rest are near chance.

| Setting (held out) | DocVQA n=125 | InfoVQA n=236 | Pooled n=361 | vs coarse, pooled (paired 95% CI) | Image tokens |
|---|---|---|---|---|---|
| coarse (blurry page) | 0.621 | 0.428 | 0.495 | – | 127 |
| before_row_oracle (oracle band before the question) | 0.829 | 0.612 | 0.687 | +0.193 [+0.147, +0.239] | 267 |
| after_row_oracle (oracle band after the question) | 0.745 | 0.544 | 0.614 | +0.119 [+0.081, +0.158] | 267 |
| after_row_shift (control: wrong place) | 0.652 | 0.396 | 0.484 | −0.010 [−0.041, +0.018] | 267 |
| after_attn_topK | 0.721 | 0.462 | 0.552 | +0.057 [+0.025, +0.092] | 267 |
| after_attn_top3 | 0.705 | 0.461 | 0.545 | +0.051 [+0.017, +0.086] | 239 |
| after_attn_band3 | 0.702 | 0.455 | 0.540 | +0.046 [+0.008, +0.084] | 239 |
| **before_attn_band3** | **0.758** | **0.518** | **0.601** | **+0.107 [+0.068, +0.148]** | 239 |
| after_random_band3 (control) | 0.617 | 0.448 | 0.507 | +0.012 [−0.021, +0.045] | 239 |
| after_attn_mass50 (adaptive rows) | 0.678 | 0.456 | 0.533 | +0.038 [+0.005, +0.074] | 239 |

Paired, pooled: after_row_oracle − before_row_oracle −0.074 [−0.116, −0.033]; after_attn_band3 − after_random_band3 +0.034 [−0.002, +0.072] (DocVQA +0.084 [+0.022, +0.153]; InfoVQA +0.007 [−0.036, +0.052]); after_attn_band3 − before_attn_band3 −0.061 [−0.097, −0.026].

**Decision rule (fixed before the run), pooled held-out set:**
1. *Placement after the question:* **fails.** Sharp rows after the question are read 0.07 worse than before it, for the oracle and for the attention band, on both datasets.
2. *Localization:* **moderate** pooled (0.716); strong on DocVQA (0.826), weak on InfoVQA (0.658).
3. *Training-free selector, one streaming pass (after placement):* **fails** (39% of the oracle gain, below the 50% bar; margin over a random band not significant pooled, significant on DocVQA only).

**Reading:**
- The model's attention does carry the location, mainly in a few late layers, and best on plain documents. On infographics (17 rows, text everywhere) it is much less precise.
- The single-pass idea (append the sharp rows after the question) costs accuracy: the model uses sharp tokens better when they come before the question. This was not expected and holds in every comparison.
- Post hoc, not covered by the rule: the same attention band placed **before** the question reaches 0.601 pooled, +0.107 over the blurry page and 55% of the before-placed oracle gain (DocVQA 66%, InfoVQA 49%). G2 had no random control for this placement; G2b (`scripts/24`) adds it, a better read-out position and a question-repeat layout.
- Limits: located subset; one run; calibration and test come from the same dataset family; latency not measured.

## 2026-11-12: G2b, attention-selected rows placed before the question (no training)

Same pod and questions as G2, commit `ab634e5` (`scripts/24`, `25`, `run_placement.sh`), 20:20–20:50 UTC, 3.6 s/question, exit code 0; files in `outputs/results/attn_placement/` (commit `8753007`). Calibration half chose layer 29 for both read-outs: relative attention at the last question token (row AUROC 0.809 on calibration) and raw attention at the last prompt token (0.868). Held-out localization: last question token 0.826 DocVQA / 0.658 InfoVQA; last prompt token 0.864 / 0.743 (pooled 0.716 vs 0.785).

| Setting (held out) | DocVQA n=125 | InfoVQA n=236 | Pooled n=361 | vs coarse, pooled (paired 95% CI) | Share of oracle gain | Image tokens |
|---|---|---|---|---|---|---|
| coarse (blurry page) | 0.621 | 0.428 | 0.495 | – | – | 127 |
| before_row_oracle | 0.829 | 0.612 | 0.687 | +0.193 [+0.147, +0.239] | 100% | 267 |
| before_random_band3 (control) | 0.673 | 0.484 | 0.550 | +0.055 [+0.018, +0.090] | 29% | 239 |
| before_qend_band3 (attention at last question token) | 0.758 | 0.518 | 0.601 | +0.107 [+0.068, +0.148] | 56% | 239 |
| **before_gen_band3 (primary: attention at last prompt token)** | **0.780** | **0.530** | **0.617** | **+0.122 [+0.083, +0.164]** | **63%** | 239 |
| before_gen_top3 | 0.790 | 0.512 | 0.608 | +0.114 [+0.077, +0.157] | 59% | 239 |
| before_gen_mass50 (adaptive; 2.3 rows) | 0.702 | 0.500 | 0.569 | +0.075 [+0.041, +0.110] | 39% | 204 |
| before_gen_band5 | 0.813 | 0.528 | 0.627 | +0.132 [+0.091, +0.173] | 69% | 313 |
| repeatq_row_oracle (page, question, band, question again) | 0.778 | 0.614 | 0.671 | +0.176 [+0.134, +0.219] | 92% | 267 |
| repeatq_qend_band3 (one streaming pass) | 0.750 | 0.509 | 0.593 | +0.098 [+0.059, +0.138] | 51% | 239 |

Paired, pooled: before_gen_band3 − before_random_band3 +0.067 [+0.024, +0.112] (DocVQA +0.107 [+0.036, +0.178]; InfoVQA +0.046 [−0.010, +0.103]); before_gen_band3 − before_qend_band3 +0.015 [−0.013, +0.045]; before_gen_band3 − before_row_oracle −0.071 [−0.103, −0.039]; repeatq_row_oracle − before_row_oracle −0.016 [−0.049, +0.015] (DocVQA −0.051 [−0.102, −0.004], InfoVQA +0.002); repeatq_qend_band3 − before_qend_band3 −0.009 [−0.036, +0.017]; before_gen_mass50 − before_gen_band3 −0.047 [−0.083, −0.013].

**Decision rule (fixed before the run): GO.** The primary selector gains 63% of the oracle's gain (bar 50%) and beats the random band by +0.067 with a CI excluding 0 (bar ≥ 0.03). The one-pass question-repeat layout is within the 0.02 bar pooled.

**Reading:**
- A training-free selector works when the sharp rows come before the question (or the question is repeated after them): on held-out DocVQA the blurry page's 0.621 becomes 0.780 with 3 attention-chosen rows (oracle 0.829), about 260 image tokens instead of about 520 for the fully sharp page.
- Repeating the question after the sharp rows recovers almost all of the placement loss seen in G2, so one streaming pass is possible: read the page and the question, read the attention, append the sharp rows and the question again.
- A random band placed before the question also helps a little (+0.055), so about half of the attention band's gain over the blurry page comes from choosing the right rows and the rest from having any extra sharp rows.
- Infographics remain the weak case: 55% of the oracle's gain, and the margin over a random band is not significant there (+0.046 [−0.010, +0.103]).
- The 50%-mass adaptive rule picks too few rows with the sharper prompt-end attention (2.3 on average) and loses accuracy; it needs a different threshold or a minimum of 3 rows.
- Limits: located subset; one run; estimated latency only (the before placement re-reads the question, about 30 tokens, which the estimate ignores).

## 2026-11-12/13: Attention-selected sharp rows on the FULL validation sets (no oracle, no training)

Pod `rlk1vxmd416i7j` (RTX 5090, Community), commit `74bc531` (`scripts/22`, `23`, `run_attention_full.sh`), 2026-11-12 20:55 – 23:45 UTC, 1.24 s/question, exit code 0, 0 misaligned grids. All 8,150 validation questions, 3 answers each: the blurry page in the same run (`coarse-eager`) and two settings fixed beforehand from the G2/G2b calibration half (layer 29 of 42, 3-row band). Non-thinking, greedy, same prompt and ANLS; eager attention. Files: `outputs/results/attn_full/` (final commit `bc449da`), including the per-layer row attention of every question (`row_attention_full.npz`). Stock rows are the stored runs of 2026-11-05 (A5000, default attention kernel); their TTFT is measured (A40), ours is an estimate.

| Setting | InfographicVQA val (n=2,801) | DocVQA val (n=5,349) | Image tokens (Info / Doc) | TTFT ms |
|---|---|---|---|---|
| Stock-140 | 0.351 [0.334, 0.368] | 0.653 [0.641, 0.665] | 126 / 129 | 105 (measured) |
| Stock-280 | 0.467 [0.450, 0.485] | 0.783 [0.773, 0.793] | 261 / 261 | 125 (measured) |
| Stock-560 | 0.561 [0.544, 0.578] | 0.851 [0.842, 0.860] | 531 / 529 | 228 (measured) |
| coarse-eager (blurry page, this run) | 0.353 | 0.650 | 126 / 129 | – |
| **attn-gen29-band3-before** (attention at the last prompt token, 3 sharp rows before the question; two passes) | **0.488** [0.470, 0.505] | **0.814** [0.804, 0.824] | 221 / 257 | 131 / 141 (estimate, see below) |
| attn-rel29-band3-repeat (attention at the last question token, sharp rows then the question repeated; one pass) | 0.429 [0.410, 0.445] | 0.787 [0.777, 0.797] | 221 / 257 | 131 / 141 (estimate) |

Paired differences (95% CI):

| | InfographicVQA | DocVQA |
|---|---|---|
| before − blurry page (same run) | +0.135 [+0.119, +0.150] | +0.164 [+0.153, +0.174] |
| **before − Stock-280** | **+0.021 [+0.005, +0.037]** | **+0.031 [+0.021, +0.040]** |
| before − Stock-560 | −0.073 [−0.089, −0.057] | −0.037 [−0.045, −0.029] |
| repeat − Stock-280 | −0.039 [−0.056, −0.023] | +0.004 [−0.006, +0.014] |
| repeat − before | −0.059 | −0.027 |
| blurry page (this run) − Stock-140 (stored) | +0.002 [−0.003, +0.007] | −0.003 [−0.007, +0.000] |

**Reading:**
- **First result that beats one of Gemma's own budgets on a full validation set.** With no training, the two-pass setting scores above Stock-280 on both sets with CIs excluding zero, using the same number of image tokens on DocVQA (257 vs 261) and fewer on InfographicVQA (221 vs 261). It keeps 96% (DocVQA) and 87% (InfoVQA) of Stock-560's accuracy with 49% and 42% of its image tokens (Stock-280: 92% and 83% with 49%).
- **The one-pass variant only ties Stock-280 on DocVQA and loses on infographics.** The gap to the two-pass setting is larger here (−0.027 / −0.059) than G2b suggested; two things differ between them (read-out position and placement), and this run does not separate them.
- **The check stated before the run passes:** on DocVQA the two-pass setting lies above the straight line between Stock-140 and Stock-560 at its estimated TTFT (the line gives 0.711 at 141 ms; also 0.790 at 190 ms).
- **Latency is the open question, and the estimate is optimistic for the two-pass setting.** It counts the two vision passes and one LLM pass by token count; it leaves out the first LLM pass over the blurry page and the question that produces the attention. A fair guess for a plain implementation is 170–190 ms, which would put it about on the line between Stock-280 (125 ms, 0.783) and Stock-560 (228 ms, 0.851), not above it. Two things could bring it down, neither built or measured: the attention comes from layer 29, so the first pass needs only 30 of the 42 layers, and the blurry-page prefix can be kept in the KV cache for the second pass.
- **So the solid claim today is on the token axis** (context length and memory): at about 260 image tokens, attention-guided sharp rows beat Gemma's uniform 280-token budget. The TTFT claim needs a real measurement.
- The same-run blurry baseline matches the stored Stock-140 within 0.003, so the different GPU and attention kernel do not bias the comparison with the stored stock runs.
- Limits: one run, one model, two document datasets; the layer and band size were chosen on 125 DocVQA validation questions that are part of the DocVQA rows above (2% of them); the mechanism (the model's own attention picks the region) is ViCrop's.

## 2026-11-13: Qwen2.5-VL-7B gate, first run: baselines valid, attention runs INVALID (eager loading)

Pod `a0yxwgdp9xwmh8` (RTX 4090), commit `2970fd0`, 06:45–08:03 UTC, lmms-eval commit `c26b6b2`, first 500 questions of docvqa_val and chartqa, all 191 of vstar_bench; crop = 25% of the image. Files: `outputs/results/qwen_gate/` (commit `13aad46`); the invalid parts are being moved to `outputs/results/qwen_gate_invalid_eager/`.

Valid runs (default attention, as in lmms-eval's baseline):

| Run | docvqa_val (ANLS) | chartqa (relaxed) | vstar_bench (acc) | Mean | Token ratio |
|---|---|---|---|---|---|
| full (unmodified baseline) | 0.9396 | 0.7540 | 0.6963 | 0.797 | 1.00 |
| low (half resolution per side) | 0.8930 | 0.6200 | 0.6178 | 0.710 | 0.25 |
| random_band (low + random full-width crop) | 0.9050 | 0.6440 | 0.6911 | 0.747 | 0.48 |
| random_box (low + random box crop) | 0.9044 | 0.6460 | 0.6702 | 0.740 | 0.50 |

**What went wrong with the attention runs.** `attn_band` / `attn_box` (mean 0.706 / 0.713, below the random crops) and the whole calibration script ran on a model loaded with `attn_implementation="eager"`, which I used to get attention weights. That loading lowers Qwen2.5-VL-7B's scores: on 240 DocVQA questions with identical inputs (joined on the question text; `/workspace/diag_eager2.py`), the default-loaded model scores ANLS 0.873 at low resolution and 0.923 at full, the eager-loaded one 0.830 and 0.859, with only 78–80% identical answers and visibly truncated answers ("WILLS L" for "WILLS LIFESTYLE"). The plugin and the calibration script agree with each other under the same loading (99% identical answers), so the plugin's logic is not the problem. The first run therefore compared our crop on a handicapped model with random crops on the normal one. Not determined: whether the damage comes from eager attention in the LLM or from how I switched the vision tower afterwards. Gemma did not show this (same-run blurry baseline within 0.003 of the stored one).

**Fix (commit `52343a3`):** the model is always loaded with its default attention; only the attention read-out pass switches the LLM to eager (`core.eager_llm`). Smoke test: same attention maps (row AUROC 0.947 on the same 3 calibration questions), answers back to the default-loading level. Calibration and the two attention runs were relaunched at 08:10 UTC.

**From the invalid run, still informative:** Qwen's attention locates the answer very well (held-out half of the DocVQA located questions: row AUROC 0.948 at layer 23 of 28, 91% of the answer's cells inside the attention band, vs 23% for a random band). And under one consistent loading (all eager, 240 questions) the attention band did not lose to the others: low 0.830, full 0.859, band_attn 0.864, band_random 0.829.

**Two facts from the valid baselines that shape the comparison:** (1) a random crop already recovers 35–42% of the low → full gap on these three sets (on V* a random band is almost as good as full resolution: 0.691 vs 0.696), so "any extra full-resolution crop" is a strong control on Qwen; (2) the low → full gap is 0.047 on DocVQA, 0.134 on ChartQA and 0.079 on V*.

## 2026-11-13: Qwen2.5-VL-7B gate, valid results (rerun with default-attention loading)

Calibration and the two attention runs rerun 08:10–08:48 UTC from commit `52343a3` (model loaded with its default attention; eager only in the read-out pass); full / low / random runs from the first pass (commit `2970fd0`). lmms-eval commit `c26b6b2`, first 500 questions of docvqa_val and chartqa, all 191 of vstar_bench; crop = 25% of the image; attention read at the last prompt token, layer 23 of 28 (chosen on 125 located DocVQA questions). Files: `outputs/results/qwen_gate/` (final commit `24bb64c`). Training-free; Qwen frozen.

| Run | docvqa_val (ANLS) | chartqa (relaxed) | vstar_bench (acc) | Mean | Token ratio | Share of the low → full gap |
|---|---|---|---|---|---|---|
| full (unmodified baseline) | 0.9396 | 0.7540 | 0.6963 | 0.797 | 1.00 | – |
| low (half resolution per side) | 0.8930 | 0.6200 | 0.6178 | 0.710 | 0.25 | – |
| **attn_band** (low + attention-chosen full-width crop) | 0.9320 | 0.6980 | 0.6178 | 0.749 | 0.48 | 84% / 58% / 0%; overall 45% |
| **attn_box** (low + attention-chosen box crop) | 0.9292 | 0.7060 | 0.6545 | 0.763 | 0.51 | 78% / 64% / 47%; overall 61% |
| random_band | 0.9050 | 0.6440 | 0.6911 | 0.747 | 0.48 | 26% / 18% / 93%; overall 42% |
| random_box | 0.9044 | 0.6460 | 0.6702 | 0.740 | 0.50 | 24% / 19% / 67%; overall 35% |

lmms-eval standard errors: about ±0.010–0.013 (DocVQA), ±0.020 (ChartQA), ±0.034 (V*, n = 191).

Calibration script, DocVQA located questions, held-out half (n = 125), default loading: row AUROC 0.948; low 0.872, full 0.915, band_oracle 0.897, **band_attn 0.908** (82% of the gap; 91% of the answer cells inside the crop), band_random 0.890, box_attn 0.895, box_random 0.881. Paired: band_attn − low +0.035 [+0.002, +0.071]; band_attn − band_random +0.018 [−0.011, +0.050]; band_attn − full −0.008 [−0.037, +0.021].

**Gate rule (fixed before any Qwen result):**
1. *Localization:* **strong** (row AUROC 0.948).
2. *DocVQA located, held-out half:* band_attn recovers 82% of the gap (bar 50%: met) but its margin over band_random has a CI that includes 0 (+0.018 [−0.011, +0.050]): **not met**.
3. *lmms-eval, band for DocVQA and ChartQA, box for V\*:* gains 0.039 + 0.078 + 0.037 = 0.154 of a 0.260 gap = 59% (bar 50%: met); token ratio 0.46–0.49 for the band, 0.51 for the box on V* (bar ≤ 0.5: a hair over on V*); above the random crop of the same shape on DocVQA (0.932 vs 0.905) and ChartQA (0.698 vs 0.644), but **below it on V\*** (0.654 vs 0.670; band: 0.618 vs 0.691): **not met**.
**Outcome: not a GO for the full six-benchmark table as designed.**

**Reading:**
- On documents and charts the port works: the attention crop recovers most of the gap at half the tokens and beats a random crop by 0.027 (DocVQA) and 0.054–0.060 (ChartQA). DocVQA keeps 99% of full-resolution accuracy at 49% of the tokens.
- On V* (large photos, tiny targets) it does not: the attention crop is no better than low resolution (band) or below a random crop (box). At half resolution the target is probably too small for the attention to find; ViCrop needed a separate high-resolution procedure for this benchmark. V* is also noisy (191 questions, ±0.034).
- Against the published table the current method would not win: it keeps 95.8% of full-resolution accuracy at 51% of the tokens on these three sets (box), where AwaRes reports 99.8% at 36% and VisionThink 98.5% at 61% over six sets (both fine-tune the model). It is ahead of the low-resolution baseline (89% at 25%) and, in token efficiency, of the training-free pruning rows they list (VisionZip 95% at 70%), with the caveat that the benchmark sets differ.
- Eager loading: the `[calibration]` line (attention maps, AUROCs, chosen layer) is identical between the eager-loaded and the default-loaded runs, while the answers differ, so the read-out is unaffected by the loading and the damage is in generation.

## 2026-11-13: Latency gate for the two-pass attention selector (F12)

`scripts/28_latency_two_pass.py` + `29_summarize_latency.py`, commit `34ecd64`, pod `e64gin8t21l77k` (NVIDIA A40, Secure, CA-MTL-1, $0.59/hr), run 14:37–15:04 UTC. 30 DocVQA + 30 InfographicVQA validation items, 5 warm-up items, 3 repetitions per item (median), time from pixel tensors to the first token, per item (batch time / batch size), CPU preprocessing excluded, bf16, non-thinking. Batch 8 = 8 copies of the same item. Accuracy columns are F10's full-validation ANLS, not re-measured. Files: `outputs/results/latency_two_pass/` (`summary.md`, `raw.jsonl`, `selftest.json`, logs, smoke run). Peak memory 18.1 GB (batch 1), 18.8 GB (batch 8). Rule: `notes/decisions.md`, "Latency gate rule".

**Self-tests (16 items):** injected stock tokens give the untouched model's first token 48/48; fast path (layers 24–41 on the last position only) gives the full forward's first token on 47/48 stock cases and 15/16 of ours (max logit difference 0.81 / 0.75, bf16 rounding); cached second pass 16/16 (max logit difference 1.30); rows chosen by the hook read-out equal those from eager attention 16/16 and those logged in the full-validation run 16/16; first token starts the logged prediction 14/16. All five settings valid.

**Mean ms per item (DocVQA / InfographicVQA):**

| Setting | ANLS | Batch 1, plain generate | Batch 1, fast path | Batch 8, plain generate | Batch 8, fast path |
|---|---|---|---|---|---|
| Stock-140 | 0.653 / 0.351 | 106.9 / 99.6 | 97.4 / 89.6 | 45.8 / 44.3 | 36.0 / 35.0 |
| Stock-280 | 0.783 / 0.467 | 127.7 / 123.8 | 115.4 / 111.5 | 90.0 / 90.1 | 72.5 / 72.4 |
| Stock-560 | 0.851 / 0.561 | 225.7 / 223.4 | 188.3 / 186.5 | 201.9 / 201.1 | 168.2 / 167.5 |
| Ours, two full passes (naive) | 0.814 / 0.488 | 201.4 / 185.6 | – | 102.2 / 85.4 | – |
| Ours, fast | 0.814 / 0.488 | – | 175.9 / 164.5 | – | 76.0 / 63.3 |
| Ours, fast + cache reuse | 0.814 / 0.488 | – | 186.8 / 174.3 | – | 66.7 / 54.4 |
| Equal-accuracy stock mixture | 0.814 / 0.488 | 172.4 / 146.1 | 148.6 / 128.3 | 141.0 / 114.9 | 116.1 / 93.6 |

**Ours against the equal-accuracy mixture (paired mean difference, 95% CI):**
- Batch 1: naive +29.1 [+22.0, +37.5] / +39.6 [+32.1, +48.7] ms (17% / 27% slower); fast +27.3 [+21.1, +33.5] / +36.2 [+29.8, +43.2] (18% / 28% slower); fast + cache +38.2 / +46.1 (26% / 36% slower).
- Batch 8: naive −38.8 [−40.7, −36.8] / −29.4 [−31.0, −27.9] ms (28% / 26% faster); fast −40.0 [−41.5, −38.6] / −30.3 [−31.6, −29.1] (34% / 32% faster); fast + cache −49.4 [−50.9, −47.8] / −39.2 [−40.6, −37.9] (43% / 42% faster; 8% / 25% faster than Stock-280 itself).

**Stages of ours (fast + cache, median ms per item):** batch 1: blurry-page ViT 30.2 / 28.2, first pass + read-out 50.3 / 45.6, sharp rows ViT 27.6 / 25.8, second pass 69.5 / 64.4. Batch 8: 19.7 / 19.7, 15.7 / 14.5, 16.0 / 9.9, 15.8 / 12.1.

**Outcome by the pre-registered rule: GO** (faster than the fast-path mixture on both datasets at batch 8, CI below 0); not a strong GO (slower at batch 1 in every variant).

**Reading:**
- In batches the cost is compute, and the vision encoder dominates: per item 117 ms for Stock-560's 4,788 patches, 45 ms for Stock-280's 2,394, 36 ms for our two passes of about 1,170 and 1,080. Two small ViT passes are far cheaper than one large one, because ViT cost grows faster than linearly with the patch count. That, not the LLM shortcuts, is most of the win; the shortcuts and the cache reuse take the LLM part from 66 to 31 ms.
- One request at a time, every LLM call costs about 1.5 ms per layer whatever its length (Stock-140 and Stock-280 differ by 1 ms in the LLM), so our second call costs 50–70 ms and cannot be paid back by fewer patches. Cache reuse even hurts there (+10 ms of cache handling).
- The fast path is worth having for the stock model too: Stock-560 falls from 226 to 188 ms at batch 1 and from 202 to 168 ms per item at batch 8, with the same first token on 47 of 48 checks.
- Limits: one GPU and PyTorch; copies of one item are the best case for batching; accuracy with the fast path is not yet measured end to end (the first token differs on a few percent of items); edge devices are not measured, so nothing is claimed about them.
- Consequence for the plan: at batch 1 the method needs a gate that answers from the blurry page when that suffices; at batch 8 it already beats the stock budgets and a gate adds to that.

## 2026-11-13 evening: encoder-side gate, trained selectors, placebo / recall probe, free selectors

All on pod `e64gin8t21l77k` (NVIDIA A40, Secure, CA-MTL-1, $0.59/hr), run by scripts on the pod after the usage limit cut off the agents; results copied and committed by detached watcher scripts (`e85c08a`, `aca8572`). Summaries computed by hand from the result files on 2026-11-14 (simple means and paired bootstraps over questions, 2,000 resamples, seed 0; questions on the same page are not independent, so the intervals are too tight). Full write-up: `notes/STATE.md` F14–F17.

**Encoder-side gate** (`scripts/32_encoder_levers.py`, commits `01d79d5` / `a42a348`; clean timing 19:55–20:21 UTC, accuracy 20:21–21:29 UTC; `outputs/results/encoder_levers/`). 500 questions per set (every 4th validation question), paired against the one-band reference (= the stock computation on valid patches):

| Setting | DocVQA ANLS (diff [95% CI]) | InfoVQA ANLS (diff [95% CI]) | Windows kept |
|---|---|---|---|
| one-band reference, 560 | 0.848 | 0.588 | – |
| stored Stock-560, same questions | 0.847 | 0.578 | – |
| 4 bands, 560 | 0.847 (−0.000 [−0.020, +0.020]) | 0.563 (−0.025 [−0.054, +0.004]) | – |
| pruned 0.02, 560 | 0.806 (−0.042 [−0.068, −0.018]) | 0.569 (−0.018 [−0.041, +0.003]) | 61% / 93% |
| pruned 0.05, 560 | 0.779 (−0.069 [−0.097, −0.041]) | 0.542 (−0.046 [−0.073, −0.021]) | 57% / 88% |
| one-band reference, 1120 | 0.865 | 0.647 | – |
| pruned 0.02, 1120 | 0.838 (−0.027 [−0.047, −0.007]) | 0.630 (−0.017 [−0.037, +0.003]) | 53% / 89% |

Timing (batch 1, 24 items per set; ms vision / time to first token): stock-560 113.2 / 199.6; one band 83.3 / 169.9; 2 / 4 / 8 bands 78.5 / 83.8 / 89.1 vision; pruned 0.02 69.9 / 156.9; stock-1120 310.6 / 446.4; one band 1120 178.5 / 314.9. Batch 8 (15 DocVQA items): stock-560 117.3 / 169.3; one band 74.4 / 126.2; pruned 0.02 44.8 / 96.8; stock-1120 342.2 / 443.3; one band 1120 175.0 / 276.4. Outcome: banding dead, pruning killed, stock HF vision path wasteful (F14).

**Trained selectors** (`scripts/34_train_heads.py`, commit `8649395`, 20:28–21:22 UTC on the pod's CPU; `outputs/results/selector_tables/heads/`): table in F15. Best: per-cell MLP 0.800 on DocVQA, Transformer from scratch 0.452 on InfoVQA; attention band 0.813 / 0.488. Outcome: FAIL.

**Placebo / recall probe** (`scripts/33_placebo_recall.py`, commit `ee41db9`, 21:30–22:13 UTC; `outputs/results/selector_tables/probe/`): real headroom DocVQA −0.030 [−0.058, −0.002], InfoVQA +0.091 [+0.057, +0.124]; 6-row band on DocVQA 0.873 (+0.029 [+0.007, +0.051] over the attention band), level with Stock-560 on the same questions (0.872). Outcome: large-prize condition fails (F16).

**Free selectors** (`scripts/35_free_selectors.py`, commit `fe03e53`, pod CPU): every variant within about 0.005 of the attention band; the published Gemma 4 E4B read-out is worse by 0.025 / 0.042 (F17).

## 2026-11-14: strict timing and distilled refiner (pod `o77tnqm65zpn7e`, RTX PRO 4500 Blackwell, commit `7811794`)

Pipeline `scripts/run_refiner.sh` (`RUNG280=1`), 17:39–21:36 UTC, every step exit code 0. Files: `outputs/results/refiner_run/` (`summary.md` from `scripts/39_summarize_refiner_timing.py`).

**Strict timing** (`scripts/38`; 120 pages per set, batch 1, image → first token, ms, DocVQA / InfoVQA): Stock-140 112.9 / 113.8; Stock-280 114.8 / 114.9; Stock-560 128.6 / 138.7; Stock-1120 191.2 / 208.9; zoom 3 rows 228.8 / 240.8; zoom 6 rows 228.7 / 237.0. Self-tests pass. Zoom is not a time win for single requests (F18).

**Refiner** (`scripts/36` train, `scripts/37` eval; 3,998 training rows, mix sha `878b43aa…99b3`, seeds 0–2, trainable per arm 1,402,512 (MLP) / 1,414,528 (CNN) / 1,424,064 (Transformer), Gemma frozen; throughput 1.51 samples/s at rung 140 and 0.83 at rung 280; eval n = 2,000 per set). Seed-averaged ANLS minus stock at the same budget [paired 95% CI], InfoVQA / DocVQA:

| Rung | Stock | CNN | MLP | Transformer |
|---|---|---|---|---|
| 140 | 0.341 / 0.638 | +0.016 [+0.005, +0.028] / +0.041 [+0.029, +0.054] | +0.015 [+0.003, +0.027] / +0.034 [+0.021, +0.047] | −0.001 [−0.013, +0.011] / +0.015 [+0.003, +0.029] |
| 280 | 0.458 / 0.777 | +0.020 [+0.009, +0.031] / +0.020 [+0.011, +0.029] | +0.011 [−0.000, +0.023] / +0.007 [−0.002, +0.018] | −0.013 [−0.025, −0.001] / +0.002 [−0.009, +0.012] |

Module time 0.24 ms (MLP), 0.38–0.46 ms (CNN), 0.77–0.91 ms (Transformer). Rule: CNN passes at both rungs. Leave-one-dataset-out MLP: +0.022 (DocVQA, 140) passes the +0.01 bar; the other three cells do not (F19).

## 2026-11-16: check of the "sliding-window" hint on stored predictions (CPU only, no new runs)

Question: 35 of Gemma 4 E4B's 42 LLM layers attend over a 512-token window and the image precedes the question, so at budgets ≥ 560 the top of the page is outside the window of the question tokens in those layers. Does the gain from a higher budget depend on where the answer sits on the page?
Data: `outputs/results/encoder_levers/encoder_levers/preds.jsonl` (one-band references at 560 and 1120, 500 questions per set), `outputs/results/smoke_armA/preds.jsonl` (stock 280 / 560, full sets); answer position = row of peak layer-29 attention in `outputs/results/attn_full/row_attention_full.npz` (variant 0), split into page thirds. Paired bootstrap, 2,000 resamples.

| Set | Third | 1120 − 560 (n) | 560 − 280 (n) |
|---|---|---|---|
| DocVQA | top | +0.027 [+0.002, +0.056] (229) | +0.060 [+0.049, +0.071] (2510) |
| DocVQA | middle | −0.001 [−0.029, +0.026] (146) | +0.068 [+0.054, +0.083] (1511) |
| DocVQA | bottom | +0.022 [−0.026, +0.070] (125) | +0.082 [+0.066, +0.099] (1328) |
| InfoVQA | top | +0.050 [+0.013, +0.090] (242) | +0.108 [+0.087, +0.130] (1263) |
| InfoVQA | middle | +0.131 [+0.066, +0.203] (99) | +0.070 [+0.039, +0.100] (649) |
| InfoVQA | bottom | +0.029 [−0.024, +0.084] (159) | +0.091 [+0.064, +0.115] (889) |

Reading: no sign that answers at the top of the page gain less from the 1120 budget (the top third gains as much as or more than the bottom third; attention variant 1 gives the same picture). The sliding window is not a visible bottleneck with this proxy. Underpowered at 1120 (n ≈ 100–250 per cell) and the position proxy is the model's own attention.

## 2026-11-16: fovea gate 1 (oracle gate: mid-stack merging in the frozen Gemma 4 E4B ViT), pod `yw16ly2lgp3lr1` (L40S), code `b31119b` / run `b084bb3`

Rule: `notes/decisions.md` "Fovea gate 1" (fixed before results). Files: `outputs/results/fovea_gates/` (`selftest/`, `smoke/`, `diag/`, `gate1/{eval,timing}/`, `gate1/summary.md`). Gemma frozen (asserted, 0 trainable). Merged-token position rule: top-left (smoke procedure; 0.2834 vs 0.2780 mean ANLS over 10 cells).

Self-test (20 questions): keep-100% tokens vs stock 1120 tokens on the same grid max abs diff 0.0 at L = 0 / 4 / 8; answers from them = Stock-1120a answers 20/20; merge after layer 16 = 6×6 mean of final patches (max rel 0.0069, min cos 0.99999); text ids from placeholders = processor's 20/20; fast first token = generate's 20/20; aligned grid = stock-1120 grid on 30% of pages.

Accuracy (500 questions per set; ANLS; difference to Stock-1120 [paired 95% CI]); InfoVQA / DocVQA:
- Stock-280 0.470 / 0.801; Stock-560 0.556 / 0.858; **Stock-1120 0.617 / 0.874**; Stock-1120a (96-px grid) 0.602 / 0.878.
- Uniform merge f = 0: L2 0.105 / 0.050; L4 0.096 / 0.049; L8 0.101 / 0.051 (−0.37 / −0.75 vs Stock-280).
- Oracle cells f = 0.25: L2 0.566 / 0.761; L4 0.569 (−0.048 [−0.084, −0.011]) / 0.780 (−0.094 [−0.123, −0.063]); L8 0.567 / 0.772; L0 (input merge) 0.565 / 0.765. L4 f = 0.10 0.515 / 0.716; L4 f = 0.50 0.593 (−0.023 [−0.058, +0.011]) / 0.786 (−0.088 [−0.118, −0.059]).
- Random cells L4: f 0.10 0.188 / 0.127; 0.25 0.234 / 0.200; 0.50 0.358 / 0.388. Oracle − random: +0.327 / +0.589 (f 0.10), +0.335 [+0.291, +0.380] / +0.581 [+0.538, +0.622] (0.25), +0.236 / +0.398 (0.50).
- Band L4 f = 0.25: oracle 0.583 (−0.033 [−0.068, +0.002]) / 0.859 (−0.016 [−0.040, +0.009]); random 0.296 / 0.274; oracle − random +0.287 / +0.585.
Timing (60 pages per set, batch 1, ms total; vision): Stock-1120 182 / 210 (vision 73); fovea settings 160–209 total, vision 24–64; e.g. o_L4_f25 170 / 201 (vision 43 / 40; 93% / 96% of Stock-1120); ob_L4_f25 181 / 205 (99% / 98%). The fovea "pre" stage (70–140 ms) is inflated by the placeholder-image text path (about 30 ms for two placeholders vs 0.4 ms text-only, measured on the pod); without "pre", o_L4_f25 is 81 vs 131 ms.
**Verdict: KILL** (no setting within 0.03 of Stock-1120 on both sets; best: ob_L4_f25 −0.033 / −0.016).
Diagnostics (`scripts/47`, 30 + 30 smoke questions, not part of the rule): page-token cosine to the unmerged page rises smoothly with the merge layer (0.82 at L0 … 0.97 at L15, 1.00 at L16), u_L15 still only 0.39 / 0.33 vs Stock-280 0.55 / 0.82; halved coordinates for merged tokens do not help (0.09 / 0.09); proportional attention (log 4 on merged keys) +0.01 / +0.04–0.07 for o_L2/L4_f25.

## 2026-11-16/17: refiner run 2, step 3a (transfer evaluation of run-1 checkpoints) and Run A (pod `2s7fjbi5ds1d30`, RTX PRO 4500 Blackwell Server Edition 32 GB)

Pipeline `scripts/run_run2.sh` from commit `0434e91` (16:59 → 01:17:55 UTC, every step exit 0); ended by the watchdog `scripts/stop_after_runA.sh` (commit `d8f0baa`) after the user's plan change (Run B / Run C not run). Results `outputs/results/refiner_run2/` (summary from `scripts/41_summarize_run2.py`: `summary.md`), final checkpoints `outputs/ckpt_refiner2/runA/` (git-ignored). Gemma fully frozen (asserted; 7,941,100,832 frozen parameters).

**Data.** Training: the run-1 mix, 3,998 of 4,000 rows used (2 long answers skipped), sha `878b43aa…99b3` (rebuilt with `scripts/06`, sha reproduced). Rule 4: dHash of every image of the six new sets (`outputs/results/refiner_run2/dedup/`: OCRBench 930 unique images of 1,000 questions, AI2D test 814 / 3,088, MMStar 1,428 / 1,500, POPE 500 / 9,000, ChartQA test 1,509 / 2,500, TextVQA val 3,166 / 5,000; with InfographicVQA / DocVQA val 10,090 hashes): **0 of the 4,000 base rows match any evaluation set.** Large mix built for a later Run B (not used): 28,322 rows, sha `6fcbeda25418c17fb8221bb325c79ff067e838d88eaf707f1b34c64be4eed4bf`, see `notes/decisions.md`.

**Evaluation sets** (`scripts/40`, lmms-eval prompts and parsers of commit `c26b6b2`): InfographicVQA val (first 2,000) and DocVQA val (every 2nd, 2,000) with ANLS as run 1; ChartQA test 1,250 (stride 2, relaxed accuracy), TextVQA val 1,667 (stride 3, VQA accuracy), OCRBench 1,000 (substring match), AI2D test 1,544 (stride 2, letter exact match), MMStar 1,500 (letter via `extract_mcq_answer`), POPE 1,800 (stride 5, accuracy and F1). Fast prompt pass (F18) for every row; self-test on the first 10 questions per set: identical predictions on 1,650 of 1,660 rows (3a) and 1,355 of 1,360 (Run A 280), identical scores on all but 2.

**Throughput / cost of modules.** Training with the suffix pass, 16 arms: 1.805 samples/s at rung 140 (2,215 s, peak 22.3 GB, chunk 8), 0.907 at rung 280 (4,407 s, peak 20.8 GB, chunk 4). Evaluation 0.32–0.52 s per question (10–17 rows). Module time (median ms; rung 140 / 280): conv 0.17 / 0.18, convL 0.28–0.46 / 0.33–0.53, pconv 0.52–0.53 / 0.52, pconvL 0.98–1.07 / 0.93–1.05; run-1 arms (3a): mlp 0.12–0.14 / 0.18–0.20, conv 0.16–0.31 / 0.25–0.40, attn 0.35–0.58 / 0.40–0.70 (the first arm in each list includes warm-up).

**Checks.** Step 0 (rule 2): refined tokens equal stock tokens exactly (max |d| 0) and the arms' logits equal the stock row's (max |dlogit| 0) at both rungs. Patch reconstruction (mean3x3(P) · sqrt(768) vs pooled tokens): max per-token relative L2 4.57e-3 / 5.11e-3, min cosine 0.999995 / 0.999996 (training, rung 140 / 280); 4.58e-3 / 4.68e-3 in evaluation. Suffix pass vs full forward: KL 5.8e-6 (teacher) / 1.2e-4 (students) at 140, 2.3e-6 / 3.5e-4 at 280, argmax agreement 1.0.

**Run A, seed-averaged gain over stock at the same budget [paired 95% CI] (seed spread), InfographicVQA / DocVQA, and gap closed (next budget 280 / 560):**

| Rung (stock Info / Doc; next budget) | Arm | Params | InfoVQA | DocVQA | gap closed Info / Doc |
|---|---|---|---|---|---|
| 140 (0.341 / 0.638; 0.457 / 0.777) | conv | 1,414,528 | +0.017 [+0.006, +0.028] (0.008) | +0.042 [+0.031, +0.054] (0.006) | 14.5% [5.7, 23.8] / 30.4% [22.7, 38.4] |
| | pconv | 1,420,928 | +0.016 [+0.005, +0.026] (0.011) | +0.040 [+0.028, +0.053] (0.005) | 13.7% / 29.0% |
| | convL | 4,990,064 | +0.015 [+0.004, +0.026] (0.007) | +0.039 [+0.027, +0.051] (0.006) | 13.1% / 28.0% |
| | pconvL | 4,985,104 | −0.052 [−0.064, −0.040] (0.193) | −0.165 [−0.178, −0.152] (0.626) | seed 1 diverged in training (KL ≈ 3 from about 800 samples on) |
| 280 (0.458 / 0.776; 0.551 / 0.845) | conv | | +0.019 [+0.009, +0.030] (0.004) | +0.020 [+0.010, +0.029] (0.013) | 20.8% [10.5, 30.9] / 28.6% [15.6, 40.5] |
| | pconv | | +0.017 [+0.007, +0.027] (0.010) | +0.020 [+0.011, +0.028] (0.009) | 18.4% / 28.6% |
| | convL | | +0.015 [+0.005, +0.026] (0.012) | +0.023 [+0.014, +0.032] (0.008) | 16.8% / 32.8% [21.3, 43.7] |
| | pconvL | | +0.018 [+0.007, +0.029] (0.004) | +0.016 [+0.006, +0.026] (0.009) | 19.5% / 23.0% |

Arm vs arm (seed-averaged, paired), Info / Doc: pconv − conv −0.001 [−0.007, +0.004] / −0.002 [−0.007, +0.003] (140), −0.002 [−0.007, +0.003] / −0.000 [−0.004, +0.005] (280); convL − conv −0.002 / −0.003 (140), −0.004 / +0.003 (280), all CIs include 0; pconvL − convL −0.068 [−0.076, −0.060] / −0.204 [−0.212, −0.196] (140, seed-1 divergence), +0.003 [−0.003, +0.008] / −0.007 [−0.012, −0.002] (280); pconvL − conv at 280 −0.001 [−0.006, +0.004] / −0.004 [−0.008, −0.000]. Leave-one-dataset-out (seed 0), on the set left out: 140: conv −DocVQA on DocVQA +0.031 [+0.019, +0.044], conv −InfoVQA on InfoVQA +0.014 [+0.003, +0.026], pconv −DocVQA +0.021 [+0.008, +0.035], pconv −InfoVQA +0.008 [−0.004, +0.019]; 280: conv −DocVQA +0.016 [+0.007, +0.026], conv −InfoVQA +0.003 [−0.007, +0.014], pconv −DocVQA +0.014 [+0.005, +0.023], pconv −InfoVQA +0.013 [+0.002, +0.024].

Transfer sets (Run A and 3a): tables in `outputs/results/refiner_run2/summary.md`. Caveats: (1) MMStar: 463 of 1,500 stock-280 answers contain no parseable letter (non-thinking Gemma starts an explanation and our 32-token cap, an lmms-eval default not set for MMStar, cuts it off), so the MMStar level is depressed; the comparison is paired and every row has the same cap. (2) ChartQA: 66 of 1,250 stock-280 answers are number words ("Sixty-two") under lmms-eval's "single word" prompt and score 0. (3) The stock row's score differs slightly between 3a and Run A on the same questions (e.g. POPE 0.848 vs 0.851 at 140) because the batches have 10 vs 17 rows (bf16 batching); each comparison uses its own batch's stock row.

## 2026-11-17: two-scale control, crop-first re-run (pod `h4531rakh9mgq0`, RTX PRO 4500 Blackwell 32 GB, commit `6cc9264`)

Rule: `notes/decisions.md` "Two-scale control, crop-first re-run" (fixed before results; summary `--rule v2`). Files: `outputs/results/fovea_gates/twoscale2/` (`selftest/`, `eval/`, `timing/`, `logs/`, `summary.md`, `summary.json`). Gemma frozen (0 trainable). Torch CPU threads 27 (container quota; 256 visible cores). Torchvision backend; the crop resize reproduces `tvF.resize` bit for bit (uint8 path, no float cast).

Self-test (20 questions per set, crop-first vs old band): grid size and positions equal on all 40 pages; whole grid through the crop path max abs diff 0.0; band pixels max diff 1–2 / 255, mean 0.002–0.008 / 255, 16–26% of patches differ in at least one value; crop-start error ≤ 0.011 original rows; band-token cosine mean 0.9999–1.0000 (min 0.816 InfoVQA, 0.938 DocVQA; after `embed_vision` min 0.34 / 0.77); answers equal 20 / 20 for all 4 oracle settings on both sets → PASS.

Accuracy (500 + 500 questions; ANLS; − Stock-1120 [paired 95% CI]); InfoVQA / DocVQA. Stock rows from gate 1: Stock-280 0.470 / 0.801, Stock-560 0.556 / 0.858, Stock-1120 0.617 / 0.874.
- ts_p280_f25_o 0.607 −0.010 [−0.042, +0.021] / 0.888 +0.013 [−0.004, +0.033]; random 0.524 / 0.838; oracle − random +0.083 [+0.047, +0.118] / +0.050 [+0.029, +0.071].
- ts_p280_f50_o 0.622 +0.006 [−0.023, +0.031] / 0.883 +0.009 [−0.006, +0.025]; random 0.566 / 0.864; o − r +0.056 [+0.030, +0.084] / +0.020 [+0.005, +0.035].
- ts_p560_f25_o 0.633 +0.016 [−0.015, +0.047] / 0.894 +0.020 [+0.003, +0.037]; random 0.590 / 0.874; o − r +0.043 [+0.018, +0.070] / +0.020 [+0.005, +0.034].
- ts_p560_f50_o 0.642 +0.025 [−0.001, +0.051] / 0.897 +0.023 [+0.007, +0.040]; random 0.589 / 0.893; o − r +0.053 [+0.029, +0.078] / +0.005 [−0.009, +0.019].
- Page-attention selector (not part of the rule): ts_p280_f25_a280 0.605 / 0.873 (− oracle −0.002 [−0.025, +0.020] / −0.015 [−0.028, −0.003]; − random +0.082 [+0.049, +0.115] / +0.034 [+0.011, +0.058]; − Stock-1120 −0.011 [−0.046, +0.024] / −0.002 [−0.021, +0.018]; same band as the oracle 40% / 47%); ts_p560_f25_a560 0.626 / 0.891 (− oracle −0.007 [−0.023, +0.009] / −0.003 [−0.011, +0.006]; − random +0.036 [+0.011, +0.063] / +0.017 [+0.002, +0.031]; − Stock-1120 +0.009 [−0.020, +0.037] / +0.017 [+0.000, +0.035]; same band 51% / 58%).

Timing (60 distinct pages per set, DocVQA first, batch 1, PIL image → first token, median of 3, ms mean over pages; pre / vision / llm / total; % of Stock-1120 [page bootstrap CI]):

| Setting | InfoVQA pre / vis / llm / total (%) | DocVQA pre / vis / llm / total (%) |
|---|---|---|
| Stock-280 | 30.0 / 31.1 / 65.8 / 127.9 (58.1%) | 24.3 / 30.7 / 65.1 / 120.9 (53.2%) |
| Stock-560 | 44.1 / 35.6 / 70.4 / 150.1 (68.2%) | 47.7 / 35.5 / 69.1 / 152.2 (67.0%) |
| Stock-1120 | 59.7 / 89.2 / 70.9 / 220.0 (100%) | 67.0 / 89.8 / 70.0 / 227.1 (100%) |
| p280 f25 o (crop) | 34.0 / 61.5 / 71.2 / 167.4 (76.1% [73.7, 78.6]) | 33.5 / 59.5 / 69.3 / 163.1 (71.8% [69.0, 75.3]) |
| p280 f25 r (crop) | 33.8 / 60.9 / 70.7 / 165.5 (75.2%) | 32.4 / 59.4 / 68.9 / 160.9 (70.9%) |
| p280 f50 o (crop) | 44.5 / 64.5 / 70.4 / 179.5 (81.6% [78.1, 85.5]) | 40.4 / 65.5 / 69.5 / 176.2 (77.6% [74.0, 82.1]) |
| p280 f50 r (crop) | 44.9 / 64.4 / 70.9 / 180.4 (82.0%) | 40.5 / 65.5 / 69.7 / 175.8 (77.4%) |
| p560 f25 o (crop) | 49.1 / 64.7 / 71.2 / 185.2 (84.2% [81.9, 86.7]) | 56.7 / 63.6 / 70.1 / 190.2 (83.8% [81.3, 86.8]) |
| p560 f25 r (crop) | 49.5 / 65.0 / 70.8 / 185.9 (84.5%) | 57.9 / 63.8 / 69.8 / 192.0 (84.5%) |
| p560 f50 o (crop) | 62.6 / 68.6 / 70.7 / 202.3 (92.0%) | 67.5 / 69.9 / 69.9 / 207.5 (91.4%) |
| p560 f50 r (crop) | 61.2 / 68.7 / 70.8 / 201.4 (91.5%) | 65.4 / 69.8 / 69.3 / 204.9 (90.2%) |
| p280 f25 o (old full) | 82.2 / 61.5 / 72.4 / 216.2 (98.3%) | 86.3 / 59.4 / 69.9 / 215.8 (95.1%) |
| p280 f50 o (old full) | 82.8 / 64.7 / 71.8 / 219.7 (99.9%) | 90.6 / 65.7 / 70.4 / 227.4 (100.1%) |
| p560 f25 o (old full) | 97.6 / 64.8 / 71.7 / 234.2 (106.5%) | 113.9 / 63.6 / 69.9 / 247.7 (109.1%) |
| p560 f50 o (old full) | 95.3 / 68.5 / 71.1 / 235.2 (106.9%) | 114.1 / 69.6 / 69.8 / 253.8 (111.8%) |

"pre" split (page / band / text, ms), InfoVQA; DocVQA: crop-first band 10.5–12.8 (f 0.25) and 20.4–25.7 (f 0.50); 10.1–12.6 and 18.1–25.7; old full band 52.8–57.2; 54.3–65.5; page 21.7–23.0 (280) and 34.2–35.6 (560); 20.9–21.7 and 39.3–44.2; old-path page 28.3–39.0; 31.1–47.4; text 1.2–1.3. First token equal crop vs old path on 477 / 480 page × oracle-setting pairs.

**Verdict (rule v2): PASS** — passing: ts_p280_f50_o (InfoVQA +0.006 [−0.023, +0.031] at 81.6%; DocVQA +0.009 [−0.006, +0.025] at 77.6%) and ts_p560_f25_o (+0.016 [−0.015, +0.047] at 84.2%; +0.020 [+0.003, +0.037] at 83.8%). Timing complete (60 / 60 pages per set). Within 0.03 on both sets: p280 f25 o, p280 f50 o, p560 f25 o, p560 f25 r, p560 f50 o, p560 f50 r; best saving (worse set) p280 f25 o 23.9% (its InfoVQA CI lower bound −0.042 misses the PASS accuracy bar).

## Confidence-gated self-zoom (2026-11-17, pod jwxvfa7aa1z41d, pipeline commit ede9ba2, thresholds commit d72b50b)

Source: `outputs/results/gated_zoom/summary.md` (lines copied verbatim, selected as listed; also `summary.json`, `gate.md`, `gate.json`, `calib/`, `test/`, `timing/`, `logs/`, `smoke/`). RTX PRO 4500 Blackwell 32 GB. Gemma frozen (0 trainable).

Gate signal **neg_entropy** (zoom iff signal < T), thresholds from calibration: B=280: T_a -0.625425, T_b -0.145276; B=560: T_a -1.04163, T_b -0.429913

Paired bootstrap over questions (2000 resamples, 95% CI); time = PIL image -> first token of the final answer, mean over pages of the median of reps; % of Stock-1120 with a page bootstrap CI.

**Verdicts (rule fixed before results):**

- page 280, T_a: **NO** — InfographicVQA: acc n, time y, beats random (CI) y, above stock line n (CI n); DocVQA: acc n, time y, beats random (CI) y, above stock line n (CI n)
- page 280, T_b: **NO** — InfographicVQA: acc n, time n, beats random (CI) y, above stock line n (CI n); DocVQA: acc n, time y, beats random (CI) y, above stock line y (CI n)
- page 560, T_a: **PARTIAL** — InfographicVQA: acc n, time n, beats random (CI) n, above stock line n (CI n); DocVQA: acc y, time y, beats random (CI) y, above stock line y (CI y)
- page 560, T_b: **PARTIAL** — InfographicVQA: acc n, time n, beats random (CI) y, above stock line n (CI n); DocVQA: acc y, time y, beats random (CI) y, above stock line y (CI y)

### InfographicVQA (n = 500)

Rows: stock280 0.473; ts_p280_f25_a280 0.605; ts_p280_2b_a280 0.600; stock560 0.557; ts_p560_f25_a560 0.619; ts_p560_2b_a560 0.632; stock1120 0.617

| Op. point | zoom rate | ANLS | − Stock-1120 | − Stock-560 | − always first look | − always zoom | − random gate (same rate) | − stock line (w1120) | time % of Stock-1120 |
|---|---|---|---|---|---|---|---|---|---|
| p280 T_a | 0.500 | 0.577 | -0.039 [-0.074, -0.005] | +0.020 [-0.013, +0.053] | +0.104 [+0.074, +0.136] | -0.028 [-0.048, -0.008] | +0.038 [+0.020, +0.058] | -0.004 [-0.034, +0.025] (0.40; raw 0.40) | 79.9% [73.4, 86.4] |
| p280 T_b | 0.712 | 0.591 | -0.026 [-0.059, +0.008] | +0.033 [-0.001, +0.067] | +0.118 [+0.085, +0.151] | -0.014 [-0.028, -0.001] | +0.024 [+0.010, +0.037] | -0.006 [-0.038, +0.024] (0.67; raw 0.67) | 88.9% [82.9, 94.6] |
| p560 T_a | 0.298 | 0.591 | -0.026 [-0.056, +0.003] | +0.033 [+0.014, +0.054] | +0.033 [+0.014, +0.054] | -0.028 [-0.050, -0.006] | +0.015 [-0.001, +0.031] | -0.004 [-0.027, +0.018] (0.64; raw 0.64) | 87.7% [81.2, 94.3] |
| p560 T_b | 0.474 | 0.605 | -0.011 [-0.040, +0.017] | +0.048 [+0.022, +0.074] | +0.048 [+0.022, +0.074] | -0.013 [-0.030, +0.003] | +0.019 [+0.003, +0.035] | -0.001 [-0.027, +0.024] (0.83; raw 0.83) | 94.2% [88.0, 100.6] |

Always zoom − Stock-1120: p280 -0.012 [-0.045, +0.021]; p560 +0.002 [-0.026, +0.029]. Always first look − Stock-1120: p280 -0.144 [-0.182, -0.106]; p560 -0.059 [-0.090, -0.029]

AUROC on test (low confidence → first-look ANLS < 0.5): maxp/280 0.802; margin/280 0.795; neg_entropy/280 0.803; maxp/560 0.817; margin/560 0.812; neg_entropy/560 0.820

Two-band rows (accuracy only): p280 0.600, − one band -0.005 [-0.028, +0.018], − Stock-1120 -0.016 [-0.050, +0.017]; p560 0.632, − one band +0.013 [-0.007, +0.035], − Stock-1120 +0.015 [-0.014, +0.043]

Measured time, InfographicVQA (60 pages; ms, mean over pages of the median):

| Setting | zoom rate (timed pages) | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-1120 [CI] |
|---|---|---|---|---|---|---|---|---|---|
| stock280 | – | 19.7 | 29.9 | 66.1 | – | – | – | 115.8 | 53.6% [52.3, 55.2] |
| stock560 | – | 36.7 | 35.7 | 70.6 | – | – | – | 143.0 | 66.3% [64.7, 68.0] |
| stock1120 | – | 56.0 | 89.9 | 70.1 | – | – | – | 215.8 | 100.0% [100.0, 100.0] |
| fl280_plain | – | 19.5 | 29.7 | 65.9 | – | – | – | 115.2 | 53.4% [52.0, 55.0] |
| pol280_never | 0.000 | 19.1 | 29.8 | 66.6 | 0.0 | 0.0 | 0.0 | 115.5 | 53.5% [52.2, 55.1] |
| pol280_always | 1.000 | 19.3 | 29.7 | 66.5 | 9.4 | 29.6 | 69.6 | 224.0 | 103.8% [102.4, 105.3] |
| pol280_a | 0.533 | 18.6 | 29.7 | 66.3 | 4.9 | 15.7 | 37.0 | 172.3 | 79.9% [73.4, 86.4] |
| pol280_b | 0.717 | 18.4 | 29.7 | 66.2 | 6.3 | 21.2 | 49.7 | 191.7 | 88.9% [82.9, 94.6] |
| pol280_always_kv | 1.000 | 19.1 | 29.7 | 68.9 | 9.2 | 29.7 | 72.2 | 228.8 | 106.0% [104.5, 107.5] |
| pol280_a_kv | 0.533 | 18.8 | 29.7 | 68.9 | 4.9 | 15.8 | 38.5 | 176.5 | 81.8% [75.2, 88.4] |
| pol280_b_kv | 0.717 | 18.7 | 29.7 | 69.0 | 6.4 | 21.3 | 51.9 | 197.1 | 91.3% [85.1, 97.3] |
| fl560_plain | – | 35.2 | 35.4 | 70.7 | – | – | – | 141.3 | 65.5% [64.0, 67.2] |
| pol560_never | 0.000 | 35.5 | 35.4 | 71.1 | 0.0 | 0.0 | 0.0 | 142.2 | 65.9% [64.4, 67.4] |
| pol560_always | 1.000 | 33.1 | 35.4 | 71.1 | 11.7 | 29.7 | 69.7 | 250.9 | 116.3% [114.8, 117.8] |
| pol560_a | 0.433 | 34.1 | 35.4 | 71.0 | 5.6 | 12.9 | 30.4 | 189.3 | 87.7% [81.2, 94.3] |
| pol560_b | 0.567 | 33.6 | 35.4 | 70.9 | 6.9 | 16.8 | 39.4 | 203.2 | 94.2% [88.0, 100.6] |

First-token checks: fl280_plain_vs_stock280 60; pol280_never_vs_fl280_plain 60; pol280_always_kv_vs_nokv_zoomed [0, 60]; pol280_a_kv_vs_nokv_zoomed [0, 32]; pol280_b_kv_vs_nokv_zoomed [0, 43]; fl560_plain_vs_stock560 60; pol560_never_vs_fl560_plain 60

### DocVQA (n = 500)

Rows: stock280 0.802; ts_p280_f25_a280 0.873; ts_p280_2b_a280 0.883; stock560 0.857; ts_p560_f25_a560 0.890; ts_p560_2b_a560 0.892; stock1120 0.874

| Op. point | zoom rate | ANLS | − Stock-1120 | − Stock-560 | − always first look | − always zoom | − random gate (same rate) | − stock line (w1120) | time % of Stock-1120 |
|---|---|---|---|---|---|---|---|---|---|
| p280 T_a | 0.220 | 0.849 | -0.025 [-0.045, -0.006] | -0.008 [-0.030, +0.014] | +0.047 [+0.028, +0.068] | -0.024 [-0.040, -0.010] | +0.031 [+0.016, +0.047] | -0.008 [-0.030, +0.014] (0.00; raw -0.09) | 64.4% [59.5, 70.0] |
| p280 T_b | 0.436 | 0.861 | -0.013 [-0.032, +0.006] | +0.004 [-0.018, +0.025] | +0.059 [+0.035, +0.083] | -0.012 [-0.023, -0.004] | +0.028 [+0.014, +0.042] | +0.002 [-0.019, +0.022] (0.12; raw 0.12) | 71.2% [65.3, 77.4] |
| p560 T_a | 0.060 | 0.877 | +0.003 [-0.013, +0.018] | +0.020 [+0.009, +0.033] | +0.020 [+0.009, +0.033] | -0.013 [-0.030, +0.004] | +0.018 [+0.008, +0.030] | +0.019 [+0.008, +0.031] (0.07; raw 0.07) | 69.6% [66.7, 73.0] |
| p560 T_b | 0.240 | 0.888 | +0.014 [-0.001, +0.029] | +0.031 [+0.014, +0.050] | +0.031 [+0.014, +0.050] | -0.002 [-0.012, +0.009] | +0.023 [+0.010, +0.038] | +0.024 [+0.010, +0.039] (0.39; raw 0.39) | 80.0% [74.6, 86.0] |

Always zoom − Stock-1120: p280 -0.001 [-0.020, +0.017]; p560 +0.016 [-0.002, +0.033]. Always first look − Stock-1120: p280 -0.072 [-0.096, -0.049]; p560 -0.017 [-0.032, -0.003]

AUROC on test (low confidence → first-look ANLS < 0.5): maxp/280 0.814; margin/280 0.807; neg_entropy/280 0.822; maxp/560 0.835; margin/560 0.826; neg_entropy/560 0.845

Two-band rows (accuracy only): p280 0.883, − one band +0.010 [-0.002, +0.023], − Stock-1120 +0.009 [-0.008, +0.026]; p560 0.892, − one band +0.002 [-0.012, +0.015], − Stock-1120 +0.018 [+0.002, +0.034]

Measured time, DocVQA (60 pages; ms, mean over pages of the median):

| Setting | zoom rate (timed pages) | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-1120 [CI] |
|---|---|---|---|---|---|---|---|---|---|
| stock280 | – | 18.5 | 29.9 | 66.1 | – | – | – | 114.6 | 55.5% [54.1, 57.1] |
| stock560 | – | 33.5 | 35.4 | 70.3 | – | – | – | 139.2 | 67.4% [65.9, 68.9] |
| stock1120 | – | 46.4 | 90.4 | 69.7 | – | – | – | 206.6 | 100.0% [100.0, 100.0] |
| fl280_plain | – | 17.6 | 29.7 | 65.9 | – | – | – | 113.2 | 54.8% [53.4, 56.5] |
| pol280_never | 0.000 | 17.5 | 29.7 | 66.5 | 0.0 | 0.0 | 0.0 | 113.7 | 55.1% [53.7, 56.7] |
| pol280_always | 1.000 | 17.3 | 29.7 | 66.5 | 10.1 | 29.5 | 68.9 | 222.1 | 107.5% [106.1, 109.0] |
| pol280_a | 0.183 | 17.3 | 29.7 | 66.5 | 1.4 | 5.4 | 12.6 | 133.0 | 64.4% [59.5, 70.0] |
| pol280_b | 0.317 | 17.4 | 29.7 | 66.4 | 2.4 | 9.4 | 21.7 | 147.0 | 71.2% [65.3, 77.4] |
| pol280_always_kv | 1.000 | 17.5 | 29.7 | 68.8 | 10.2 | 29.6 | 72.0 | 227.8 | 110.3% [108.9, 111.8] |
| pol280_a_kv | 0.183 | 17.6 | 29.7 | 68.9 | 1.4 | 5.5 | 13.3 | 136.4 | 66.0% [60.8, 71.9] |
| pol280_b_kv | 0.317 | 17.5 | 29.8 | 69.0 | 2.4 | 9.4 | 22.9 | 151.0 | 73.1% [67.0, 79.6] |
| fl560_plain | – | 32.6 | 35.0 | 70.4 | – | – | – | 138.0 | 66.8% [65.3, 68.4] |
| pol560_never | 0.000 | 32.6 | 35.1 | 70.8 | 0.0 | 0.0 | 0.0 | 138.4 | 67.0% [65.5, 68.6] |
| pol560_always | 1.000 | 32.4 | 35.1 | 70.8 | 11.1 | 29.6 | 69.5 | 248.6 | 120.3% [118.9, 121.9] |
| pol560_a | 0.050 | 32.5 | 35.1 | 70.8 | 0.5 | 1.5 | 3.5 | 143.9 | 69.6% [66.7, 73.0] |
| pol560_b | 0.250 | 32.6 | 35.1 | 70.7 | 2.0 | 7.4 | 17.4 | 165.3 | 80.0% [74.6, 86.0] |

First-token checks: fl280_plain_vs_stock280 60; pol280_never_vs_fl280_plain 60; pol280_always_kv_vs_nokv_zoomed [1, 60]; pol280_a_kv_vs_nokv_zoomed [0, 11]; pol280_b_kv_vs_nokv_zoomed [0, 19]; fl560_plain_vs_stock560 60; pol560_never_vs_fl560_plain 60

### AUROC (low confidence → first-look ANLS < 0.5)

Calibration: maxp pooled 0.818; margin pooled 0.807; neg_entropy pooled 0.830
Test: maxp pooled 0.836; margin pooled 0.827; neg_entropy pooled 0.846


## 2026-11-16: un-pooling (raw tables, pod `yw16ly2lgp3lr1`, L40S)

Source: `outputs/results/fovea_gates/unpool/summary.md` (tables and rule lines copied verbatim; headings demoted one level).


Eval 1000 questions, timing 1440 rows; paired bootstrap (2000 resamples, 95% CI) over questions (time ratios: over pages). Time = PIL image -> first token, batch 1, mean over pages of the median of 3.

### InfographicVQA

| Setting | n | ANLS | image tokens | − k=3 same R [CI] | − Stock same R [CI] | − Stock next budget [CI] | total ms | LLM ms | time / k=3 [CI] |
|---|---|---|---|---|---|---|---|---|---|
| stock280 | 500 | 0.470 | 260 | – | – | – | 113.5 | 36.0 | 0.958 [0.914, 0.997] |
| R280_k3 | 500 | 0.456 | 243 | – | -0.014 [-0.034, +0.008] | -0.100 [-0.134, -0.065] | 118.5 | 36.0 | – |
| R280_k2 | 500 | 0.414 | 547 | -0.042 [-0.071, -0.014] | -0.055 [-0.088, -0.025] | -0.142 [-0.181, -0.105] | 131.1 | 38.9 | 1.107 [1.059, 1.173] |
| R280_k1 | 500 | 0.387 | 2187 | -0.069 [-0.104, -0.035] | -0.083 [-0.122, -0.045] | -0.169 [-0.208, -0.129] | 174.5 | 105.0 | 1.473 [1.358, 1.620] |
| stock560 | 500 | 0.556 | 531 | – | – | – | 153.0 | 39.7 | 1.005 [0.972, 1.040] |
| R560_k3 | 500 | 0.545 | 503 | – | -0.011 [-0.037, +0.014] | -0.071 [-0.101, -0.041] | 152.2 | 39.1 | – |
| R560_k2 | 500 | 0.539 | 1133 | -0.006 [-0.033, +0.022] | -0.017 [-0.047, +0.013] | -0.077 [-0.108, -0.046] | 176.7 | 58.9 | 1.161 [1.117, 1.213] |
| R560_k1 | 500 | 0.456 | 4530 | -0.089 [-0.124, -0.055] | -0.100 [-0.137, -0.063] | -0.161 [-0.201, -0.123] | 353.7 | 245.7 | 2.324 [2.101, 2.567] |
| stock1120 | 500 | 0.617 | 1081 | – | – | – | 229.3 | 58.7 | 0.986 [0.950, 1.023] |
| R1120_k3 | 500 | 0.602 | 1042 | – | -0.015 [-0.036, +0.004] | – | 232.6 | 57.2 | – |
| R1120_k2 | 500 | 0.576 | 2344 | -0.025 [-0.051, +0.001] | -0.040 [-0.068, -0.013] | – | 290.8 | 116.1 | 1.250 [1.208, 1.303] |
| R1120_k1 | 500 | 0.482 | 9377 | -0.120 [-0.160, -0.082] | -0.135 [-0.174, -0.098] | – | 911.7 | 733.7 | 3.920 [3.559, 4.284] |

### DocVQA

| Setting | n | ANLS | image tokens | − k=3 same R [CI] | − Stock same R [CI] | − Stock next budget [CI] | total ms | LLM ms | time / k=3 [CI] |
|---|---|---|---|---|---|---|---|---|---|
| stock280 | 500 | 0.801 | 260 | – | – | – | 95.2 | 36.2 | 0.970 [0.928, 1.011] |
| R280_k3 | 500 | 0.806 | 251 | – | +0.005 [-0.014, +0.025] | -0.052 [-0.075, -0.030] | 98.1 | 36.7 | – |
| R280_k2 | 500 | 0.743 | 564 | -0.063 [-0.090, -0.035] | -0.058 [-0.087, -0.029] | -0.115 [-0.143, -0.086] | 101.2 | 39.1 | 1.032 [0.955, 1.119] |
| R280_k1 | 500 | 0.683 | 2258 | -0.123 [-0.157, -0.092] | -0.118 [-0.152, -0.085] | -0.175 [-0.209, -0.141] | 157.0 | 109.9 | 1.600 [1.389, 1.860] |
| stock560 | 500 | 0.858 | 529 | – | – | – | 107.4 | 39.6 | 0.925 [0.875, 0.973] |
| R560_k3 | 500 | 0.851 | 519 | – | -0.007 [-0.019, +0.004] | -0.024 [-0.040, -0.007] | 116.1 | 39.4 | – |
| R560_k2 | 500 | 0.837 | 1167 | -0.014 [-0.035, +0.007] | -0.021 [-0.042, -0.000] | -0.037 [-0.060, -0.016] | 129.3 | 59.2 | 1.114 [1.063, 1.172] |
| R560_k1 | 500 | 0.736 | 4667 | -0.115 [-0.145, -0.084] | -0.122 [-0.153, -0.092] | -0.138 [-0.169, -0.107] | 325.1 | 255.0 | 2.801 [2.355, 3.325] |
| stock1120 | 500 | 0.874 | 1085 | – | – | – | 243.9 | 58.8 | 1.081 [1.052, 1.114] |
| R1120_k3 | 500 | 0.878 | 1042 | – | +0.004 [-0.009, +0.018] | – | 225.7 | 57.0 | – |
| R1120_k2 | 500 | 0.855 | 2344 | -0.023 [-0.046, -0.002] | -0.019 [-0.042, +0.003] | – | 288.9 | 116.1 | 1.280 [1.237, 1.324] |
| R1120_k1 | 500 | 0.726 | 9375 | -0.152 [-0.183, -0.121] | -0.149 [-0.179, -0.119] | – | 915.9 | 739.6 | 4.059 [3.666, 4.419] |

### Rule

**Verdict: dead (training-free)**

- WIN per budget (k=2 − k=3 ≥ +0.02 on both sets, CI > 0, time ≤ 110% of k=3): {280: False, 560: False, 1120: False}
- BIG WIN candidates beating Stock-1120 on both sets with CI > 0: none

## 2026-11-16: two-scale control, first run (raw tables, pod `yw16ly2lgp3lr1`, L40S)

Source: `outputs/results/fovea_gates/twoscale/summary.md` (tables and rule lines copied verbatim; headings demoted one level).


Eval 1000 questions (stock rows from gate 1), timing 781 rows. Paired bootstrap (2000 resamples, 95% CI) over questions (time ratios: over pages). Time = PIL image -> first token, batch 1, mean over pages of the median of 3; the oracle's own Stock-1120 pass is not included; both encoder passes and both preprocessings are.

### InfographicVQA

| Setting | n | ANLS | − Stock-1120 [CI] | oracle − random [CI] | − Stock at the page budget [CI] | image tokens | vision ms | total ms | % of Stock-1120 time [CI] |
|---|---|---|---|---|---|---|---|---|---|
| stock280 | 500 | 0.470 | -0.147 [-0.186, -0.109] | – | – | 260 | 15.9 | 70.1 | 38.4% [36.2, 40.8] |
| stock560 | 500 | 0.556 | -0.060 [-0.092, -0.029] | – | – | 531 | 29.7 | 91.2 | 49.9% [47.8, 52.2] |
| stock1120 | 500 | 0.617 | – | – | – | 1081 | 74.0 | 182.7 | 100.0% [100.0, 100.0] |
| u_L16 | 500 | 0.334 | -0.283 [-0.330, -0.239] | – | vs Stock-280 -0.135 [-0.175, -0.097] | 260 | nan | nan | – |
| ts_p280_f25_o | 500 | 0.607 | -0.010 [-0.041, +0.021] | +0.091 [+0.056, +0.127] | +0.137 [+0.100, +0.174] | 521 | 33.4 | 184.9 | 101.2% [96.4, 105.8] |
| ts_p280_f25_r | 500 | 0.515 | -0.101 [-0.140, -0.065] | – | +0.046 [+0.015, +0.076] | 521 | 34.4 | 169.6 | 92.8% [86.8, 99.2] |
| ts_p280_f50_o | 500 | 0.623 | +0.006 [-0.022, +0.033] | +0.063 [+0.036, +0.091] | +0.153 [+0.118, +0.189] | 780 | 47.1 | 198.9 | 108.9% [104.3, 113.8] |
| ts_p280_f50_r | 500 | 0.560 | -0.057 [-0.092, -0.026] | – | +0.090 [+0.053, +0.125] | 780 | 46.0 | 203.2 | 111.2% [106.6, 115.9] |
| ts_p560_f25_o | 500 | 0.632 | +0.015 [-0.015, +0.046] | +0.037 [+0.012, +0.064] | +0.076 [+0.044, +0.106] | 791 | 45.3 | 209.1 | 114.4% [110.1, 118.6] |
| ts_p560_f25_r | 500 | 0.594 | -0.022 [-0.052, +0.006] | – | +0.038 [+0.010, +0.065] | 791 | 45.3 | 214.8 | 117.6% [113.2, 122.1] |
| ts_p560_f50_o | 500 | 0.643 | +0.026 [+0.001, +0.052] | +0.055 [+0.031, +0.079] | +0.087 [+0.059, +0.118] | 1051 | 60.9 | 221.9 | 121.4% [117.7, 125.1] |
| ts_p560_f50_r | 500 | 0.588 | -0.028 [-0.058, -0.001] | – | +0.032 [+0.005, +0.061] | 1051 | 60.4 | 222.6 | 121.8% [117.2, 126.6] |

### DocVQA

| Setting | n | ANLS | − Stock-1120 [CI] | oracle − random [CI] | − Stock at the page budget [CI] | image tokens | vision ms | total ms | % of Stock-1120 time [CI] |
|---|---|---|---|---|---|---|---|---|---|
| stock280 | 500 | 0.801 | -0.074 [-0.097, -0.049] | – | – | 260 | 16.5 | 64.6 | 34.7% [33.2, 36.3] |
| stock560 | 500 | 0.858 | -0.016 [-0.031, -0.002] | – | – | 529 | 28.4 | 79.2 | 42.5% [40.5, 44.5] |
| stock1120 | 500 | 0.874 | – | – | – | 1085 | 73.2 | 186.1 | 100.0% [100.0, 100.0] |
| u_L16 | 500 | 0.458 | -0.416 [-0.459, -0.376] | – | vs Stock-280 -0.342 [-0.387, -0.302] | 260 | nan | nan | – |
| ts_p280_f25_o | 500 | 0.888 | +0.013 [-0.004, +0.033] | +0.048 [+0.028, +0.068] | +0.087 [+0.061, +0.113] | 521 | 30.1 | 185.1 | 99.5% [91.1, 107.0] |
| ts_p280_f25_r | 500 | 0.840 | -0.035 [-0.056, -0.012] | – | +0.039 [+0.017, +0.061] | 521 | 30.4 | 178.4 | 95.8% [87.2, 102.8] |
| ts_p280_f50_o | 500 | 0.888 | +0.014 [-0.001, +0.031] | +0.027 [+0.011, +0.046] | +0.088 [+0.061, +0.114] | 792 | 43.2 | 198.9 | 106.9% [101.4, 112.6] |
| ts_p280_f50_r | 500 | 0.861 | -0.013 [-0.032, +0.006] | – | +0.060 [+0.036, +0.085] | 792 | 43.2 | 199.2 | 107.0% [101.2, 112.4] |
| ts_p560_f25_o | 500 | 0.892 | +0.018 [-0.000, +0.037] | +0.017 [+0.000, +0.032] | +0.034 [+0.014, +0.055] | 790 | 42.6 | 197.0 | 105.8% [101.5, 110.3] |
| ts_p560_f25_r | 500 | 0.876 | +0.001 [-0.015, +0.019] | – | +0.018 [+0.002, +0.036] | 790 | 42.6 | 200.8 | 107.9% [102.4, 113.6] |
| ts_p560_f50_o | 500 | 0.899 | +0.025 [+0.009, +0.042] | +0.005 [-0.010, +0.021] | +0.041 [+0.022, +0.063] | 1061 | 56.0 | 203.3 | 109.2% [103.4, 115.1] |
| ts_p560_f50_r | 500 | 0.894 | +0.019 [+0.005, +0.036] | – | +0.036 [+0.018, +0.055] | 1061 | 56.1 | 199.5 | 107.2% [102.1, 112.3] |

### Rule

**Verdict: KILL**

- passing: none
- within 0.03 of Stock-1120 on both sets: ['ts_p280_f25_o', 'ts_p280_f50_o', 'ts_p560_f25_o', 'ts_p560_f25_r', 'ts_p560_f50_o', 'ts_p560_f50_r']
- best accurate setting by time saving (worse set): ts_p280_f25_o (-1.2% saved)

## Single-prefill self-zoom (2026-11-17, pods `wxxxjcyrc08k84` (a, RTX PRO 4500 Blackwell Server Edition) and `16msp759oybhdn` (b, RTX A4000); code commits `d87a4bf` (a: selftest, eval, timing) and `f6ff142` (b: selftest, timing; selftest check (ii) refined, eval/timing code identical); rule `abbee7b`)

Source: `outputs/results/prefill_zoom/summary.md` (copied verbatim below from "## Verdicts" on; summary re-run locally on CPU with both devices' timing files), also `summary.json`, `eval/preds.jsonl` (per-item predictions), `timing_a/raw.jsonl`, `timing_b/raw.jsonl`, `selftest_*`, `logs_*`. Gemma frozen (0 trainable), audio tower removed on both devices (304,824,608 params, never used for images). Stock and two-pass (`ts_*`) accuracy rows are copied from `outputs/results/gated_zoom/test/preds.jsonl` (computed on the workstation RTX PRO 4500, pod `jwxvfa7aa1z41d`); `ap_*` rows computed on device a. First selftest runs that failed the original strict check are kept as `selftest_a_run1_e230cdf`, `selftest_b_run1_d87a4bf` (see `notes/decisions.md`, 08:50 and 09:00 UTC entries).

### Verdicts

Device a (NVIDIA RTX PRO 4500 Blackwell Server Edition):
- **ap: NO** — ordering check: p280 WORSE (InfographicVQA -0.019, DocVQA -0.004); p560 OK (InfographicVQA +0.010, DocVQA +0.003); low point fail (InfographicVQA: Δ560 +0.029 [-0.006, +0.061], time 138.8% [136.7, 140.9] of Stock-560; DocVQA: Δ560 +0.012 [-0.008, +0.033], time 136.8% [134.7, 138.9] of Stock-560); high point fail (InfographicVQA: Δ1120 +0.013 [-0.018, +0.044], time 95.3% [94.1, 96.6] of Stock-1120; DocVQA: Δ1120 +0.018 [-0.000, +0.038], time 93.4% [92.0, 94.9] of Stock-1120)
- **ap_skip: PARTIAL** — ordering check: p280 WORSE (InfographicVQA -0.018, DocVQA -0.002); p560 OK (InfographicVQA +0.011, DocVQA +0.003); low point fail (InfographicVQA: Δ560 +0.030 [-0.005, +0.063], time 117.4% [115.7, 119.2] of Stock-560; DocVQA: Δ560 +0.014 [-0.006, +0.035], time 116.9% [114.9, 118.9] of Stock-560); high point PASS (InfographicVQA: Δ1120 +0.013 [-0.017, +0.044], time 79.4% [78.2, 80.7] of Stock-1120; DocVQA: Δ1120 +0.018 [-0.000, +0.038], time 78.5% [76.9, 80.3] of Stock-1120)
- **ts: NO** — ordering check: n/a; low point fail (InfographicVQA: Δ560 +0.048 [+0.010, +0.081], time 131.7% [130.2, 133.3] of Stock-560; DocVQA: Δ560 +0.016 [-0.006, +0.038], time 132.0% [130.1, 133.8] of Stock-560); high point fail (InfographicVQA: Δ1120 +0.002 [-0.027, +0.029], time 92.2% [90.9, 93.6] of Stock-1120; DocVQA: Δ1120 +0.016 [-0.002, +0.034], time 91.8% [90.7, 93.2] of Stock-1120)

Device b (NVIDIA RTX A4000):
- **ap: NO** — ordering check: p280 WORSE (InfographicVQA -0.019, DocVQA -0.004); p560 OK (InfographicVQA +0.010, DocVQA +0.003); low point fail (InfographicVQA: Δ560 +0.029 [-0.006, +0.061], time 121.2% [119.9, 122.5] of Stock-560; DocVQA: Δ560 +0.012 [-0.008, +0.033], time 122.5% [120.6, 124.2] of Stock-560); high point fail (InfographicVQA: Δ1120 +0.013 [-0.018, +0.044], time 93.5% [92.5, 94.5] of Stock-1120; DocVQA: Δ1120 +0.018 [-0.000, +0.038], time 93.1% [92.1, 94.1] of Stock-1120)
- **ap_skip: PARTIAL** — ordering check: p280 WORSE (InfographicVQA -0.018, DocVQA -0.002); p560 OK (InfographicVQA +0.011, DocVQA +0.003); low point fail (InfographicVQA: Δ560 +0.030 [-0.005, +0.063], time 101.7% [100.6, 102.7] of Stock-560; DocVQA: Δ560 +0.014 [-0.006, +0.035], time 103.0% [101.3, 104.6] of Stock-560); high point PASS (InfographicVQA: Δ1120 +0.013 [-0.017, +0.044], time 77.1% [76.0, 78.2] of Stock-1120; DocVQA: Δ1120 +0.018 [-0.000, +0.038], time 76.6% [75.7, 77.4] of Stock-1120)
- **ts: NO** — ordering check: n/a; low point fail (InfographicVQA: Δ560 +0.048 [+0.010, +0.081], time 119.0% [117.9, 120.1] of Stock-560; DocVQA: Δ560 +0.016 [-0.006, +0.038], time 120.1% [118.4, 121.6] of Stock-560); high point fail (InfographicVQA: Δ1120 +0.002 [-0.027, +0.029], time 92.0% [91.1, 93.0] of Stock-1120; DocVQA: Δ1120 +0.016 [-0.002, +0.034], time 92.3% [91.3, 93.4] of Stock-1120)

### Self-tests

- selftest_a: pages 60, checks 120, dep_exact 120, dep_maxdiff_max 0.0, skip_eq_ap 118, skip_band_eq_ap 120, skipsuffix_eq_ap 118, nocache_eq_ap 119, f25mask_eq_ap 7, prefix_backoff 0, d_ap_nocache_median 0.515625, d_ap_skip_median 0.4140625, d_ap_f25mask_median 32.515625, pages_skip_eq_ap_all_budgets 58, d_ap_skip_max 0.875, d_ap_nocache_max 1.8125, skip_mismatch_margins [0.125, 0.125]
- selftest_a_run1_e230cdf: pages 60, checks 120, dep_exact 120, dep_maxdiff_max 0.0, skip_eq_ap 118, skip_band_eq_ap 120, skipsuffix_eq_ap 118, nocache_eq_ap 119, f25mask_eq_ap 7, prefix_backoff 0, d_ap_nocache_median 0.515625, d_ap_skip_median 0.4140625, d_ap_f25mask_median 32.515625
- selftest_b: pages 60, checks 120, dep_exact 120, dep_maxdiff_max 0.0, skip_eq_ap 119, skip_band_eq_ap 119, skipsuffix_eq_ap 119, nocache_eq_ap 119, f25mask_eq_ap 7, prefix_backoff 0, d_ap_nocache_median 0.5, d_ap_skip_median 0.4375, d_ap_f25mask_median 32.40625, pages_skip_eq_ap_all_budgets 59, d_ap_skip_max 11.5625, d_ap_nocache_max 2.25, skip_mismatch_margins [0.0], d_ap_skipsuffix_max 0.75
- selftest_b_run1_d87a4bf: pages 50, checks 100, dep_exact 100, dep_maxdiff_max 0.0, skip_eq_ap 99, skip_band_eq_ap 99, skipsuffix_eq_ap 99, nocache_eq_ap 99, f25mask_eq_ap 7, prefix_backoff 0, d_ap_nocache_median 0.5, d_ap_skip_median 0.4375, d_ap_f25mask_median 32.40625, pages_skip_eq_ap_all_budgets 49, d_ap_skip_max 11.5625, d_ap_nocache_max 2.25, skip_mismatch_margins [0.0]

### InfographicVQA (n = 500)

Rows: stock280 0.473; stock560 0.557; stock1120 0.617; ts_p280_f25_a280 0.605; ts_p560_f25_a560 0.619; ap_p280 0.586; ap_p280_skip 0.587; ap_p280_nocache 0.585; ap_p560 0.629; ap_p560_skip 0.630; ap_p560_nocache 0.630

| Difference | ANLS [95% CI] |
|---|---|
| ap_p280 - stock560 | +0.029 [-0.006, +0.061] |
| ap_p280 - stock1120 | -0.031 [-0.063, +0.002] |
| ap_p280 - stock280 | +0.113 [+0.078, +0.149] |
| ap_p280 - ts_p280_f25_a280 | -0.019 [-0.048, +0.010] |
| ap_p560 - stock560 | +0.072 [+0.042, +0.101] |
| ap_p560 - stock1120 | +0.013 [-0.018, +0.044] |
| ap_p560 - ts_p560_f25_a560 | +0.010 [-0.017, +0.039] |
| ap_p280_skip - stock560 | +0.030 [-0.005, +0.063] |
| ap_p280_skip - stock1120 | -0.029 [-0.062, +0.003] |
| ap_p280_skip - stock280 | +0.114 [+0.079, +0.151] |
| ap_p280_skip - ts_p280_f25_a280 | -0.018 [-0.047, +0.011] |
| ap_p280_skip - ap_p280 | +0.001 [+0.000, +0.004] |
| ap_p560_skip - stock560 | +0.072 [+0.043, +0.103] |
| ap_p560_skip - stock1120 | +0.013 [-0.017, +0.044] |
| ap_p560_skip - ts_p560_f25_a560 | +0.011 [-0.015, +0.039] |
| ap_p560_skip - ap_p560 | +0.001 [-0.006, +0.008] |
| ap_p280_nocache - stock560 | +0.027 [-0.008, +0.061] |
| ap_p280_nocache - stock1120 | -0.032 [-0.065, +0.001] |
| ap_p280_nocache - stock280 | +0.112 [+0.076, +0.148] |
| ap_p280_nocache - ts_p280_f25_a280 | -0.020 [-0.050, +0.008] |
| ap_p280_nocache - ap_p280 | -0.001 [-0.004, +0.000] |
| ap_p560_nocache - stock560 | +0.073 [+0.043, +0.101] |
| ap_p560_nocache - stock1120 | +0.013 [-0.018, +0.044] |
| ap_p560_nocache - ts_p560_f25_a560 | +0.011 [-0.016, +0.039] |
| ap_p560_nocache - ap_p560 | +0.001 [-0.002, +0.005] |
| ts_p280_f25_a280 - stock560 | +0.048 [+0.010, +0.081] |
| ts_p280_f25_a280 - stock1120 | -0.012 [-0.046, +0.022] |
| ts_p280_f25_a280 - stock280 | +0.132 [+0.096, +0.169] |
| ts_p560_f25_a560 - stock560 | +0.062 [+0.031, +0.091] |
| ts_p560_f25_a560 - stock1120 | +0.002 [-0.027, +0.029] |

Agreement (per page budget):

- p280: ap_band_eq_twopass 0.49; ap_band_abs_shift_mean 1.842; skip_band_eq_ap 0.994; skip_band_eq_twopass 0.49; skip_first_eq_ap [497, 500]; nocache_first_eq_ap [494, 500]; nocache_pred_eq_ap [489, 500]; skip_pred_eq_ap [497, 500]; prefix_backoff 0; d_logit_nocache_median 0.625; d_logit_skip_median 0.4062; mean_tokens_ap 520.624; anls_ap_when_band_eq 0.6462; anls_ts_when_band_eq 0.6284; anls_ap_when_band_ne 0.5281; anls_ts_when_band_ne 0.5823
- p560: ap_band_eq_twopass 0.434; ap_band_abs_shift_mean 2.586; skip_band_eq_ap 0.994; skip_band_eq_twopass 0.43; skip_first_eq_ap [496, 500]; nocache_first_eq_ap [497, 500]; nocache_pred_eq_ap [489, 500]; skip_pred_eq_ap [496, 500]; prefix_backoff 0; d_logit_nocache_median 0.625; d_logit_skip_median 0.375; mean_tokens_ap 791.456; anls_ap_when_band_eq 0.6914; anls_ts_when_band_eq 0.6623; anls_ap_when_band_ne 0.5813; anls_ts_when_band_ne 0.5856

### DocVQA (n = 500)

Rows: stock280 0.802; stock560 0.857; stock1120 0.874; ts_p280_f25_a280 0.873; ts_p560_f25_a560 0.890; ap_p280 0.869; ap_p280_skip 0.871; ap_p280_nocache 0.869; ap_p560 0.893; ap_p560_skip 0.893; ap_p560_nocache 0.893

| Difference | ANLS [95% CI] |
|---|---|
| ap_p280 - stock560 | +0.012 [-0.008, +0.033] |
| ap_p280 - stock1120 | -0.005 [-0.025, +0.014] |
| ap_p280 - stock280 | +0.067 [+0.045, +0.090] |
| ap_p280 - ts_p280_f25_a280 | -0.004 [-0.023, +0.015] |
| ap_p560 - stock560 | +0.036 [+0.016, +0.057] |
| ap_p560 - stock1120 | +0.018 [-0.000, +0.038] |
| ap_p560 - ts_p560_f25_a560 | +0.003 [-0.015, +0.021] |
| ap_p280_skip - stock560 | +0.014 [-0.006, +0.035] |
| ap_p280_skip - stock1120 | -0.003 [-0.023, +0.016] |
| ap_p280_skip - stock280 | +0.069 [+0.046, +0.093] |
| ap_p280_skip - ts_p280_f25_a280 | -0.002 [-0.021, +0.016] |
| ap_p280_skip - ap_p280 | +0.002 [+0.000, +0.006] |
| ap_p560_skip - stock560 | +0.036 [+0.016, +0.057] |
| ap_p560_skip - stock1120 | +0.018 [-0.000, +0.038] |
| ap_p560_skip - ts_p560_f25_a560 | +0.003 [-0.015, +0.021] |
| ap_p560_skip - ap_p560 | +0.000 [+0.000, +0.000] |
| ap_p280_nocache - stock560 | +0.012 [-0.008, +0.033] |
| ap_p280_nocache - stock1120 | -0.005 [-0.025, +0.014] |
| ap_p280_nocache - stock280 | +0.067 [+0.045, +0.090] |
| ap_p280_nocache - ts_p280_f25_a280 | -0.004 [-0.023, +0.015] |
| ap_p280_nocache - ap_p280 | +0.000 [+0.000, +0.000] |
| ap_p560_nocache - stock560 | +0.036 [+0.016, +0.057] |
| ap_p560_nocache - stock1120 | +0.018 [-0.000, +0.038] |
| ap_p560_nocache - ts_p560_f25_a560 | +0.003 [-0.015, +0.021] |
| ap_p560_nocache - ap_p560 | +0.000 [+0.000, +0.000] |
| ts_p280_f25_a280 - stock560 | +0.016 [-0.006, +0.038] |
| ts_p280_f25_a280 - stock1120 | -0.001 [-0.020, +0.017] |
| ts_p280_f25_a280 - stock280 | +0.071 [+0.046, +0.096] |
| ts_p560_f25_a560 - stock560 | +0.033 [+0.012, +0.054] |
| ts_p560_f25_a560 - stock1120 | +0.016 [-0.002, +0.034] |

Agreement (per page budget):

- p280: ap_band_eq_twopass 0.602; ap_band_abs_shift_mean 0.884; skip_band_eq_ap 0.992; skip_band_eq_twopass 0.606; skip_first_eq_ap [499, 500]; nocache_first_eq_ap [499, 500]; nocache_pred_eq_ap [497, 500]; skip_pred_eq_ap [499, 500]; prefix_backoff 0; d_logit_nocache_median 0.5; d_logit_skip_median 0.375; mean_tokens_ap 521.002; anls_ap_when_band_eq 0.9014; anls_ts_when_band_eq 0.8851; anls_ap_when_band_ne 0.8205; anls_ts_when_band_ne 0.8559
- p560: ap_band_eq_twopass 0.598; ap_band_abs_shift_mean 0.93; skip_band_eq_ap 0.992; skip_band_eq_twopass 0.6; skip_first_eq_ap [497, 500]; nocache_first_eq_ap [500, 500]; nocache_pred_eq_ap [496, 500]; skip_pred_eq_ap [497, 500]; prefix_backoff 0; d_logit_nocache_median 0.5; d_logit_skip_median 0.375; mean_tokens_ap 789.834; anls_ap_when_band_eq 0.9272; anls_ts_when_band_eq 0.9202; anls_ap_when_band_ne 0.8418; anls_ts_when_band_ne 0.8451

### Timing, device a: NVIDIA RTX PRO 4500 Blackwell Server Edition (code d87a4bf)

InfographicVQA (60 pages; ms):

| Setting | prompt tokens | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-560 | % of Stock-1120 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock280 | 297.0 | 14.4 | 22.2 | 33.8 | – | – | – | 70.6 | 62.9% [61.5, 64.5] | 32.1% [31.0, 33.5] |
| stock560 | 568.9 | 21.8 | 41.5 | 48.8 | – | – | – | 112.2 | 100.0% [100.0, 100.0] | 51.1% [50.0, 52.2] |
| stock1120 | 1117.1 | 32.6 | 105.8 | 81.3 | – | – | – | 219.8 | 195.8% [191.5, 200.1] | 100.0% [100.0, 100.0] |
| stock280_plain | 297.0 | 14.1 | 22.3 | 44.9 | – | – | – | 81.5 | 72.6% [71.5, 73.9] | 37.1% [36.1, 38.3] |
| stock560_plain | 568.9 | 22.1 | 41.7 | 69.9 | – | – | – | 133.7 | 119.1% [118.1, 120.1] | 60.8% [59.8, 62.0] |
| stock1120_plain | 1117.1 | 32.7 | 106.0 | 123.2 | – | – | – | 261.9 | 233.3% [227.5, 238.8] | 119.1% [118.6, 119.6] |
| ts_p280_f25_a280 | 559.0 | 13.4 | 22.1 | 34.1 | 6.6 | 21.9 | 49.1 | 147.8 | 131.7% [130.2, 133.3] | 67.2% [66.0, 68.7] |
| ts_p280_f25_a280_s29 | 559.0 | 13.1 | 21.9 | 29.0 | 6.7 | 21.8 | 49.1 | 142.1 | 126.6% [125.1, 128.2] | 64.6% [63.3, 66.3] |
| ap_p280 | 584.2 | 13.0 | 22.0 | 45.8 | 6.4 | 21.8 | 46.4 | 155.8 | 138.8% [136.7, 140.9] | 70.9% [69.5, 72.6] |
| ap_p280_skip | 584.2 | 13.0 | 21.9 | 32.0 | 6.1 | 21.7 | 36.6 | 131.8 | 117.4% [115.7, 119.2] | 60.0% [58.5, 61.8] |
| ap_p280_nocache | 584.2 | 12.9 | 22.1 | 44.1 | 6.3 | 21.9 | 68.5 | 176.4 | 157.1% [154.8, 159.4] | 80.2% [79.1, 81.7] |
| ts_p560_f25_a560 | 830.9 | 20.7 | 41.7 | 49.2 | 7.2 | 22.0 | 61.5 | 202.6 | 180.5% [178.1, 182.7] | 92.2% [90.9, 93.6] |
| ts_p560_f25_a560_s29 | 830.9 | 20.4 | 41.5 | 43.8 | 7.3 | 21.9 | 61.6 | 197.4 | 175.8% [173.5, 177.9] | 89.8% [88.6, 91.2] |
| ap_p560 | 856.0 | 20.5 | 41.6 | 70.0 | 6.8 | 22.1 | 48.0 | 209.4 | 186.6% [184.0, 189.1] | 95.3% [94.1, 96.6] |
| ap_p560_skip | 856.0 | 20.3 | 41.3 | 46.1 | 6.6 | 21.9 | 37.9 | 174.4 | 155.4% [153.8, 157.0] | 79.4% [78.2, 80.7] |
| ap_p560_nocache | 856.0 | 20.3 | 42.1 | 68.0 | 6.7 | 22.2 | 90.8 | 250.4 | 223.0% [218.5, 227.4] | 113.9% [112.9, 114.9] |

First-token / band checks: ap_p280_nocache_vs_ap_p280 [58, 60]; ap_p280_skip_vs_ap_p280 [58, 60]; ts_p280_s29_vs_ts_p280 [60, 60]; ap_p280_band_eq_ts_p280 [35, 60]; ap_p560_nocache_vs_ap_p560 [60, 60]; ap_p560_skip_vs_ap_p560 [60, 60]; ts_p560_s29_vs_ts_p560 [60, 60]; ap_p560_band_eq_ts_p560 [29, 60]; stock280_plain_vs_fast [60, 60]; stock560_plain_vs_fast [60, 60]; stock1120_plain_vs_fast [60, 60]

DocVQA (60 pages; ms):

| Setting | prompt tokens | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-560 | % of Stock-1120 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock280 | 294.7 | 12.8 | 22.1 | 33.9 | – | – | – | 68.8 | 62.5% [61.0, 64.4] | 31.4% [30.2, 33.0] |
| stock560 | 561.5 | 20.5 | 41.1 | 48.5 | – | – | – | 110.1 | 100.0% [100.0, 100.0] | 50.2% [49.2, 51.4] |
| stock1120 | 1118.0 | 31.9 | 106.3 | 81.0 | – | – | – | 219.3 | 199.2% [194.6, 203.4] | 100.0% [100.0, 100.0] |
| stock280_plain | 294.7 | 12.5 | 22.1 | 44.9 | – | – | – | 79.7 | 72.4% [71.0, 74.1] | 36.4% [35.2, 37.9] |
| stock560_plain | 561.5 | 21.2 | 41.2 | 69.4 | – | – | – | 131.8 | 119.7% [118.6, 120.8] | 60.1% [59.3, 61.0] |
| stock1120_plain | 1118.0 | 31.7 | 106.5 | 122.8 | – | – | – | 261.1 | 237.2% [230.8, 242.6] | 119.1% [118.5, 119.5] |
| ts_p280_f25_a280 | 568.5 | 12.2 | 22.1 | 34.1 | 6.4 | 22.7 | 47.5 | 145.2 | 132.0% [130.1, 133.8] | 66.2% [64.7, 68.0] |
| ts_p280_f25_a280_s29 | 568.5 | 11.4 | 21.8 | 29.0 | 6.3 | 22.6 | 47.4 | 138.9 | 126.2% [124.3, 128.1] | 63.4% [61.8, 65.2] |
| ap_p280 | 590.4 | 11.7 | 21.9 | 45.0 | 5.7 | 22.6 | 43.3 | 150.6 | 136.8% [134.7, 138.9] | 68.7% [67.2, 70.5] |
| ap_p280_skip | 590.4 | 11.7 | 21.8 | 31.4 | 5.8 | 22.5 | 35.0 | 128.7 | 116.9% [114.9, 118.9] | 58.7% [57.1, 60.8] |
| ap_p280_nocache | 590.4 | 11.9 | 22.0 | 43.4 | 6.0 | 22.7 | 68.9 | 175.1 | 159.1% [157.0, 161.3] | 79.9% [78.6, 81.4] |
| ts_p560_f25_a560 | 835.2 | 20.1 | 41.0 | 48.8 | 7.4 | 22.8 | 61.4 | 201.4 | 183.0% [180.7, 185.1] | 91.8% [90.7, 93.2] |
| ts_p560_f25_a560_s29 | 835.2 | 20.1 | 41.0 | 43.4 | 7.2 | 22.8 | 61.6 | 196.4 | 178.4% [176.2, 180.4] | 89.6% [88.4, 90.9] |
| ap_p560 | 857.1 | 20.0 | 40.9 | 69.5 | 6.4 | 22.9 | 44.8 | 204.8 | 186.1% [183.3, 188.8] | 93.4% [92.0, 94.9] |
| ap_p560_skip | 857.1 | 20.2 | 40.7 | 45.6 | 6.4 | 22.6 | 36.0 | 172.1 | 156.4% [154.8, 158.0] | 78.5% [76.9, 80.3] |
| ap_p560_nocache | 857.1 | 20.2 | 41.6 | 67.4 | 6.5 | 23.1 | 90.8 | 249.7 | 226.9% [222.8, 230.5] | 113.9% [112.9, 114.9] |

First-token / band checks: ap_p280_nocache_vs_ap_p280 [60, 60]; ap_p280_skip_vs_ap_p280 [60, 60]; ts_p280_s29_vs_ts_p280 [60, 60]; ap_p280_band_eq_ts_p280 [42, 60]; ap_p560_nocache_vs_ap_p560 [60, 60]; ap_p560_skip_vs_ap_p560 [60, 60]; ts_p560_s29_vs_ts_p560 [60, 60]; ap_p560_band_eq_ts_p560 [41, 60]; stock280_plain_vs_fast [60, 60]; stock560_plain_vs_fast [59, 60]; stock1120_plain_vs_fast [57, 60]

LLM stage vs prompt tokens (fast stock path): Stock-280: 296 tokens, 33.9 ms; Stock-560: 565 tokens, 48.6 ms; Stock-1120: 1118 tokens, 81.1 ms; slope 57.6 ms per 1000 tokens, intercept 16.6 ms, 1120/280 ratio 2.40
LLM stage vs prompt tokens (plain stock path): Stock-280: 296 tokens, 44.9 ms; Stock-560: 565 tokens, 69.6 ms; Stock-1120: 1118 tokens, 123.0 ms; slope 95.1 ms per 1000 tokens, intercept 16.4 ms, 1120/280 ratio 2.74

### Timing, device b: NVIDIA RTX A4000 (code f6ff142)

InfographicVQA (60 pages; ms):

| Setting | prompt tokens | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-560 | % of Stock-1120 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock280 | 297.0 | 26.7 | 61.1 | 71.7 | – | – | – | 159.6 | 54.3% [53.2, 55.5] | 28.4% [27.6, 29.4] |
| stock560 | 568.9 | 45.2 | 127.3 | 121.4 | – | – | – | 293.9 | 100.0% [100.0, 100.0] | 52.3% [51.6, 53.2] |
| stock1120 | 1117.1 | 66.6 | 291.9 | 202.6 | – | – | – | 561.7 | 191.1% [188.1, 193.9] | 100.0% [100.0, 100.0] |
| stock280_plain | 297.0 | 25.8 | 61.6 | 98.2 | – | – | – | 186.1 | 63.3% [62.5, 64.2] | 33.1% [32.3, 34.0] |
| stock560_plain | 568.9 | 44.1 | 127.6 | 182.1 | – | – | – | 353.6 | 120.3% [119.2, 121.4] | 63.0% [62.2, 63.7] |
| stock1120_plain | 1117.1 | 66.8 | 292.6 | 316.8 | – | – | – | 676.3 | 230.1% [225.7, 234.0] | 120.4% [119.8, 121.0] |
| ts_p280_f25_a280 | 559.0 | 24.1 | 60.7 | 72.0 | 11.6 | 61.0 | 119.8 | 349.7 | 119.0% [117.9, 120.1] | 62.3% [61.3, 63.4] |
| ts_p280_f25_a280_s29 | 559.0 | 22.9 | 60.7 | 62.6 | 11.4 | 61.5 | 119.7 | 339.1 | 115.4% [114.2, 116.6] | 60.4% [59.4, 61.5] |
| ap_p280 | 584.2 | 23.0 | 61.4 | 97.4 | 10.8 | 62.1 | 101.1 | 356.2 | 121.2% [119.9, 122.5] | 63.4% [62.4, 64.5] |
| ap_p280_skip | 584.2 | 22.5 | 61.0 | 66.5 | 10.7 | 61.1 | 76.4 | 298.8 | 101.7% [100.6, 102.7] | 53.2% [52.2, 54.3] |
| ap_p280_nocache | 584.2 | 23.5 | 61.0 | 95.4 | 10.6 | 62.1 | 181.0 | 434.0 | 147.7% [146.0, 149.3] | 77.3% [76.5, 78.1] |
| ts_p560_f25_a560 | 830.9 | 36.8 | 127.3 | 121.8 | 12.1 | 60.6 | 157.9 | 516.9 | 175.9% [173.7, 177.9] | 92.0% [91.1, 93.0] |
| ts_p560_f25_a560_s29 | 830.9 | 38.9 | 127.2 | 111.8 | 13.0 | 60.9 | 158.2 | 510.3 | 173.6% [171.6, 175.5] | 90.9% [89.9, 91.8] |
| ap_p560 | 856.0 | 39.5 | 127.4 | 181.0 | 11.8 | 61.3 | 103.7 | 525.0 | 178.6% [176.3, 180.8] | 93.5% [92.5, 94.5] |
| ap_p560_skip | 856.0 | 39.4 | 127.3 | 114.5 | 12.6 | 60.8 | 78.1 | 432.9 | 147.3% [145.8, 148.7] | 77.1% [76.0, 78.2] |
| ap_p560_nocache | 856.0 | 38.9 | 127.4 | 178.8 | 11.3 | 61.3 | 245.0 | 663.0 | 225.6% [221.9, 228.9] | 118.0% [117.0, 119.0] |

First-token / band checks: ap_p280_nocache_vs_ap_p280 [60, 60]; ap_p280_skip_vs_ap_p280 [60, 60]; ts_p280_s29_vs_ts_p280 [60, 60]; ap_p280_band_eq_ts_p280 [34, 60]; ap_p560_nocache_vs_ap_p560 [58, 60]; ap_p560_skip_vs_ap_p560 [59, 60]; ts_p560_s29_vs_ts_p560 [60, 60]; ap_p560_band_eq_ts_p560 [31, 60]; stock280_plain_vs_fast [59, 60]; stock560_plain_vs_fast [60, 60]; stock1120_plain_vs_fast [60, 60]

DocVQA (60 pages; ms):

| Setting | prompt tokens | pre | vision | llm | band pre | band vision | llm2 | total | % of Stock-560 | % of Stock-1120 |
|---|---|---|---|---|---|---|---|---|---|---|
| stock280 | 294.7 | 22.6 | 61.2 | 71.1 | – | – | – | 155.1 | 53.8% [52.7, 55.2] | 27.8% [26.9, 28.9] |
| stock560 | 561.5 | 41.3 | 126.6 | 120.4 | – | – | – | 288.2 | 100.0% [100.0, 100.0] | 51.6% [50.9, 52.4] |
| stock1120 | 1118.0 | 62.9 | 293.0 | 202.9 | – | – | – | 559.0 | 194.0% [191.0, 196.6] | 100.0% [100.0, 100.0] |
| stock280_plain | 294.7 | 21.0 | 62.1 | 97.3 | – | – | – | 180.8 | 62.7% [61.8, 63.8] | 32.3% [31.6, 33.4] |
| stock560_plain | 561.5 | 40.2 | 126.9 | 180.5 | – | – | – | 347.4 | 120.5% [119.7, 121.4] | 62.1% [61.5, 62.8] |
| stock1120_plain | 1118.0 | 61.4 | 293.9 | 317.1 | – | – | – | 672.6 | 233.4% [229.0, 237.0] | 120.3% [119.8, 120.8] |
| ts_p280_f25_a280 | 568.5 | 20.2 | 61.0 | 71.5 | 11.0 | 63.5 | 118.6 | 346.1 | 120.1% [118.4, 121.6] | 61.9% [60.6, 63.5] |
| ts_p280_f25_a280_s29 | 568.5 | 19.4 | 60.9 | 62.2 | 10.9 | 64.0 | 118.5 | 336.3 | 116.7% [114.9, 118.3] | 60.2% [58.8, 61.7] |
| ap_p280 | 590.4 | 19.5 | 61.7 | 96.8 | 10.1 | 64.6 | 100.4 | 353.1 | 122.5% [120.6, 124.2] | 63.2% [61.8, 64.6] |
| ap_p280_skip | 590.4 | 19.1 | 61.2 | 65.7 | 10.3 | 63.7 | 76.5 | 296.8 | 103.0% [101.3, 104.6] | 53.1% [51.8, 54.6] |
| ap_p280_nocache | 590.4 | 20.0 | 61.4 | 94.9 | 10.2 | 64.6 | 182.2 | 433.3 | 150.3% [148.9, 151.8] | 77.5% [76.4, 78.7] |
| ts_p560_f25_a560 | 835.2 | 34.8 | 126.5 | 121.0 | 12.2 | 63.1 | 158.0 | 515.9 | 179.0% [177.1, 180.6] | 92.3% [91.3, 93.4] |
| ts_p560_f25_a560_s29 | 835.2 | 36.1 | 126.5 | 110.8 | 11.4 | 63.5 | 158.3 | 507.0 | 175.9% [173.8, 177.8] | 90.7% [89.9, 91.5] |
| ap_p560 | 857.1 | 36.9 | 126.6 | 179.7 | 10.6 | 63.9 | 103.0 | 520.4 | 180.6% [177.8, 183.0] | 93.1% [92.1, 94.1] |
| ap_p560_skip | 857.1 | 35.8 | 126.4 | 113.4 | 10.2 | 63.4 | 78.0 | 428.1 | 148.5% [146.7, 150.2] | 76.6% [75.7, 77.4] |
| ap_p560_nocache | 857.1 | 37.1 | 126.5 | 177.6 | 10.9 | 63.8 | 244.9 | 661.3 | 229.4% [225.5, 232.8] | 118.3% [117.4, 119.2] |

First-token / band checks: ap_p280_nocache_vs_ap_p280 [60, 60]; ap_p280_skip_vs_ap_p280 [60, 60]; ts_p280_s29_vs_ts_p280 [60, 60]; ap_p280_band_eq_ts_p280 [42, 60]; ap_p560_nocache_vs_ap_p560 [60, 60]; ap_p560_skip_vs_ap_p560 [59, 60]; ts_p560_s29_vs_ts_p560 [60, 60]; ap_p560_band_eq_ts_p560 [45, 60]; stock280_plain_vs_fast [60, 60]; stock560_plain_vs_fast [60, 60]; stock1120_plain_vs_fast [59, 60]

LLM stage vs prompt tokens (fast stock path): Stock-280: 296 tokens, 71.4 ms; Stock-560: 565 tokens, 120.9 ms; Stock-1120: 1118 tokens, 202.8 ms; slope 158.1 ms per 1000 tokens, intercept 27.5 ms, 1120/280 ratio 2.84
LLM stage vs prompt tokens (plain stock path): Stock-280: 296 tokens, 97.7 ms; Stock-560: 565 tokens, 181.3 ms; Stock-1120: 1118 tokens, 317.0 ms; slope 263.6 ms per 1000 tokens, intercept 24.8 ms, 1120/280 ratio 3.24


## Prefill zoom v2 / multi-turn zoom (2026-11-17, pods `rbfd2f0hbag5aw` (a, RTX PRO 4500 Blackwell Server Edition) and `r0hl8uh6qo4p34` (b, RTX A4000, 4 CPU threads); code commit `dfefbfc` on both pods, summary `57` re-run locally on CPU after commit `2ff5dcb` plus the reported-only re-weighted column; rule `70b827f`, continuation choice `5f8539e`)

Source: `outputs/results/prefill_zoom_v2/summary.md` (copied verbatim below from "## Verdict" on), also `summary.json`, `choice.md` / `choice.json` (calibration), `calib/preds.jsonl`, `test/preds.jsonl` (per-item), `timing_a/raw.jsonl`, `timing_b/raw.jsonl`, `selftest_a`, `selftest_b`, `logs_*`. Gemma frozen (0 trainable), audio tower removed. Stock `_gen` and `ts_*` rows copied from `outputs/results/gated_zoom/test/preds.jsonl` (stock1120 there comes from twoscale2), `ap_*_skip` from `outputs/results/prefill_zoom/eval/preds.jsonl`; `stockN_skip`, `mt_*` and gated rows computed on device a in this run.

### Prefill zoom v2: continuation choice on the calibration split

Questions: {'InfographicVQA': 300, 'DocVQA': 300}. Always-zoom ANLS:

| Variant | InfographicVQA/280 | InfographicVQA/560 | DocVQA/280 | DocVQA/560 | mean of cells |
|---|---|---|---|---|---|
| c1 | 0.611 | 0.646 | 0.884 | 0.882 | 0.7557 |
| c2 | 0.581 | 0.640 | 0.872 | 0.887 | 0.7451 |
| c3 | 0.588 | 0.613 | 0.869 | 0.877 | 0.7368 |
| stock (skip, first look) | 0.491 | 0.580 | 0.801 | 0.863 | 0.6839 |

**Chosen: c1** (highest mean of cell means, ties at 3 decimals to the cheapest c1 < c2 < c3).

### Verdict (rule fixed before results): **WIN**

Points passing on all devices (a, b): ['mt_p560', 'mtg_p280_Tb', 'mtg_p560_Ta', 'mtg_p560_Tb'].

#### Device a (NVIDIA RTX PRO 4500 Blackwell Server Edition)

| Point | set | ANLS | stock line (bracket) | − stock line | time % Stock-1120 | re-weighted % | − stock line at re-weighted time (reported only) | zoom rate timed / 500 | PASS (PASS at re-weighted time) |
|---|---|---|---|---|---|---|---|---|---|
| mt_p280 | InfographicVQA | 0.598 | 0.569 (560-1120, w1120 0.21) | +0.029 [-0.004, +0.058] | 59.6% [58.4, 61.0] | – | – | 1.00 / 1.00 | no (–) |
| mt_p280 | DocVQA | 0.868 | 0.864 (560-1120, w1120 0.24) | +0.004 [-0.014, +0.024] | 60.4% [59.0, 62.1] | – | – | 1.00 / 1.00 | no (–) |
| mt_p560 | InfographicVQA | 0.639 | 0.590 (560-1120, w1120 0.59) | +0.049 [+0.024, +0.074] | 79.0% [78.0, 80.1] | – | – | 1.00 / 1.00 | **PASS** (–) |
| mt_p560 | DocVQA | 0.885 | 0.871 (560-1120, w1120 0.59) | +0.013 [-0.003, +0.031] | 78.5% [77.4, 79.8] | – | – | 1.00 / 1.00 | **PASS** (–) |
| mtg_p280_Ta | InfographicVQA | 0.567 | 0.545 (280-560, w560 0.85) | +0.022 [-0.011, +0.052] | 46.0% [42.2, 50.1] | 45.0% | +0.026 [-0.006, +0.056] | 0.53 / 0.50 | **PASS** (pass) |
| mtg_p280_Ta | DocVQA | 0.843 | 0.820 (280-560, w560 0.32) | +0.023 [+0.006, +0.041] | 35.8% [33.2, 38.8] | 37.3% | +0.019 [+0.002, +0.037] | 0.18 / 0.22 | **PASS** (pass) |
| mtg_p280_Tb | InfographicVQA | 0.576 | 0.560 (560-1120, w1120 0.05) | +0.016 [-0.018, +0.048] | 51.3% [47.7, 54.8] | 51.2% | +0.016 [-0.018, +0.048] | 0.72 / 0.71 | **PASS** (no) |
| mtg_p280_Tb | DocVQA | 0.858 | 0.833 (280-560, w560 0.54) | +0.025 [+0.007, +0.045] | 39.7% [36.5, 43.0] | 43.7% | +0.012 [-0.007, +0.033] | 0.32 / 0.44 | **PASS** (no) |
| mtg_p560_Ta | InfographicVQA | 0.603 | 0.572 (560-1120, w1120 0.26) | +0.031 [+0.013, +0.051] | 62.4% [58.7, 66.1] | 57.9% | +0.036 [+0.018, +0.056] | 0.43 / 0.30 | **PASS** (pass) |
| mtg_p560_Ta | DocVQA | 0.876 | 0.859 (560-1120, w1120 0.04) | +0.017 [+0.007, +0.028] | 49.6% [47.9, 51.5] | 49.9% | +0.016 [+0.006, +0.028] | 0.05 / 0.06 | **PASS** (pass) |
| mtg_p560_Tb | InfographicVQA | 0.627 | 0.576 (560-1120, w1120 0.34) | +0.051 [+0.028, +0.074] | 66.3% [62.6, 70.0] | 63.2% | +0.054 [+0.031, +0.077] | 0.57 / 0.47 | **PASS** (pass) |
| mtg_p560_Tb | DocVQA | 0.886 | 0.862 (560-1120, w1120 0.15) | +0.024 [+0.009, +0.040] | 55.4% [52.4, 58.7] | 55.4% | +0.024 [+0.009, +0.040] | 0.25 / 0.24 | **PASS** (pass) |

#### Device b (NVIDIA RTX A4000)

| Point | set | ANLS | stock line (bracket) | − stock line | time % Stock-1120 | re-weighted % | − stock line at re-weighted time (reported only) | zoom rate timed / 500 | PASS (PASS at re-weighted time) |
|---|---|---|---|---|---|---|---|---|---|
| mt_p280 | InfographicVQA | 0.598 | 0.580 (560-1120, w1120 0.41) | +0.018 [-0.012, +0.046] | 72.2% [70.7, 73.8] | – | – | 1.00 / 1.00 | no (–) |
| mt_p280 | DocVQA | 0.868 | 0.868 (560-1120, w1120 0.45) | -0.000 [-0.018, +0.019] | 75.7% [73.3, 78.4] | – | – | 1.00 / 1.00 | no (–) |
| mt_p560 | InfographicVQA | 0.639 | 0.605 (560-1120, w1120 0.85) | +0.034 [+0.006, +0.061] | 92.8% [91.6, 94.0] | – | – | 1.00 / 1.00 | **PASS** (–) |
| mt_p560 | DocVQA | 0.885 | 0.878 (560-1120, w1120 0.90) | +0.007 [-0.010, +0.025] | 95.5% [93.9, 97.1] | – | – | 1.00 / 1.00 | **PASS** (–) |
| mtg_p280_Ta | InfographicVQA | 0.567 | 0.560 (560-1120, w1120 0.04) | +0.007 [-0.028, +0.039] | 54.9% [50.4, 59.5] | 54.6% | +0.007 [-0.028, +0.040] | 0.52 / 0.50 | no (no) |
| mtg_p280_Ta | DocVQA | 0.843 | 0.828 (280-560, w560 0.46) | +0.015 [-0.002, +0.033] | 45.9% [42.3, 49.9] | 46.5% | +0.013 [-0.003, +0.031] | 0.22 / 0.22 | no (no) |
| mtg_p280_Tb | InfographicVQA | 0.576 | 0.569 (560-1120, w1120 0.21) | +0.007 [-0.026, +0.037] | 62.6% [58.4, 66.4] | 62.1% | +0.008 [-0.025, +0.038] | 0.73 / 0.71 | **PASS** (no) |
| mtg_p280_Tb | DocVQA | 0.858 | 0.838 (280-560, w560 0.64) | +0.019 [+0.001, +0.039] | 49.2% [45.1, 53.3] | 54.6% | +0.003 [-0.017, +0.024] | 0.32 / 0.44 | **PASS** (no) |
| mtg_p560_Ta | InfographicVQA | 0.603 | 0.581 (560-1120, w1120 0.43) | +0.022 [+0.003, +0.042] | 73.1% [68.9, 77.5] | 67.9% | +0.028 [+0.010, +0.048] | 0.43 / 0.30 | **PASS** (pass) |
| mtg_p560_Ta | DocVQA | 0.876 | 0.860 (560-1120, w1120 0.08) | +0.016 [+0.006, +0.027] | 59.4% [57.7, 61.6] | 60.0% | +0.015 [+0.005, +0.027] | 0.03 / 0.06 | **PASS** (pass) |
| mtg_p560_Tb | InfographicVQA | 0.627 | 0.587 (560-1120, w1120 0.53) | +0.040 [+0.017, +0.063] | 78.0% [73.6, 82.4] | 74.1% | +0.045 [+0.022, +0.067] | 0.58 / 0.47 | **PASS** (pass) |
| mtg_p560_Tb | DocVQA | 0.886 | 0.864 (560-1120, w1120 0.27) | +0.021 [+0.007, +0.037] | 67.7% [64.0, 71.8] | 66.8% | +0.022 [+0.008, +0.038] | 0.25 / 0.24 | **PASS** (pass) |

### Accuracy (test)

### InfographicVQA (n = 500)

Rows: stock280_gen 0.473; stock560_gen 0.557; stock1120_gen 0.617; ts_p280_f25_a280 0.605; ap_p280_skip 0.587; ts_p560_f25_a560 0.619; ap_p560_skip 0.630; stock280_skip 0.474; mt_p280 0.598; stock560_skip 0.557; mt_p560 0.639; stock1120_skip 0.613; mtg_p280_Ta 0.567; mtg_p280_Tb 0.576; mtg_p560_Ta 0.603; mtg_p560_Tb 0.627

| Difference | ANLS [95% CI] |
|---|---|
| stock280_skip - stock280_gen | +0.001 [+0.000, +0.004] |
| stock560_skip - stock560_gen | +0.000 [+0.000, +0.000] |
| stock1120_skip - stock1120_gen | -0.003 [-0.012, +0.004] |
| mt_p280 - stock1120_skip | -0.015 [-0.046, +0.017] |
| mt_p280 - stock560_skip | +0.041 [+0.005, +0.073] |
| mt_p560 - stock1120_skip | +0.026 [-0.004, +0.055] |
| mt_p560 - stock560_skip | +0.082 [+0.052, +0.110] |
| mtg_p280_Ta - stock1120_skip | -0.046 [-0.080, -0.014] |
| mtg_p280_Ta - stock560_skip | +0.009 [-0.026, +0.042] |
| mtg_p280_Ta - random gate (rate 0.500) | +0.031 [+0.012, +0.050] |
| mtg_p280_Tb - stock1120_skip | -0.037 [-0.071, -0.005] |
| mtg_p280_Tb - stock560_skip | +0.019 [-0.016, +0.051] |
| mtg_p280_Tb - random gate (rate 0.712) | +0.014 [-0.001, +0.029] |
| mtg_p560_Ta - stock1120_skip | -0.010 [-0.040, +0.020] |
| mtg_p560_Ta - stock560_skip | +0.046 [+0.026, +0.067] |
| mtg_p560_Ta - random gate (rate 0.298) | +0.022 [+0.006, +0.038] |
| mtg_p560_Tb - stock1120_skip | +0.014 [-0.015, +0.043] |
| mtg_p560_Tb - stock560_skip | +0.070 [+0.044, +0.095] |
| mtg_p560_Tb - random gate (rate 0.474) | +0.031 [+0.016, +0.046] |
| mt_p280 - ts_p280_f25_a280 | -0.007 [-0.032, +0.020] |
| mt_p280 - ap_p280_skip | +0.011 [-0.009, +0.032] |
| mt_p560 - ts_p560_f25_a560 | +0.020 [-0.005, +0.045] |
| mt_p560 - ap_p560_skip | +0.009 [-0.015, +0.034] |

Checks: stock280_skip pred == gen pred [491, 500]; stock560_skip pred == gen pred [497, 500]; stock1120_skip pred == gen pred [480, 500]; stock280_skip first token == generate first token [491, 500]; band (step 1) == stored ts_p280 band [500, 500]; stock560_skip first token == generate first token [497, 500]; band (step 1) == stored ts_p560 band [500, 500]

Zoom rate on the 500 questions: mt_p280 1.000; mt_p560 1.000; mtg_p280_Ta 0.500; mtg_p280_Tb 0.712; mtg_p560_Ta 0.298; mtg_p560_Tb 0.474

### DocVQA (n = 500)

Rows: stock280_gen 0.802; stock560_gen 0.857; stock1120_gen 0.874; ts_p280_f25_a280 0.873; ap_p280_skip 0.871; ts_p560_f25_a560 0.890; ap_p560_skip 0.893; stock280_skip 0.802; mt_p280 0.868; stock560_skip 0.859; mt_p560 0.885; stock1120_skip 0.880; mtg_p280_Ta 0.843; mtg_p280_Tb 0.858; mtg_p560_Ta 0.876; mtg_p560_Tb 0.886

| Difference | ANLS [95% CI] |
|---|---|
| stock280_skip - stock280_gen | +0.000 [+0.000, +0.000] |
| stock560_skip - stock560_gen | +0.001 [-0.002, +0.006] |
| stock1120_skip - stock1120_gen | +0.006 [+0.001, +0.013] |
| mt_p280 - stock1120_skip | -0.012 [-0.032, +0.008] |
| mt_p280 - stock560_skip | +0.010 [-0.010, +0.031] |
| mt_p560 - stock1120_skip | +0.004 [-0.013, +0.023] |
| mt_p560 - stock560_skip | +0.026 [+0.007, +0.046] |
| mtg_p280_Ta - stock1120_skip | -0.037 [-0.058, -0.015] |
| mtg_p280_Ta - stock560_skip | -0.015 [-0.036, +0.006] |
| mtg_p280_Ta - random gate (rate 0.220) | +0.027 [+0.011, +0.043] |
| mtg_p280_Tb - stock1120_skip | -0.023 [-0.043, -0.002] |
| mtg_p280_Tb - stock560_skip | -0.001 [-0.021, +0.021] |
| mtg_p280_Tb - random gate (rate 0.436) | +0.027 [+0.013, +0.041] |
| mtg_p560_Ta - stock1120_skip | -0.004 [-0.021, +0.010] |
| mtg_p560_Ta - stock560_skip | +0.017 [+0.007, +0.029] |
| mtg_p560_Ta - random gate (rate 0.060) | +0.016 [+0.006, +0.027] |
| mtg_p560_Tb - stock1120_skip | +0.005 [-0.010, +0.021] |
| mtg_p560_Tb - stock560_skip | +0.027 [+0.012, +0.045] |
| mtg_p560_Tb - random gate (rate 0.240) | +0.021 [+0.009, +0.034] |
| mt_p280 - ts_p280_f25_a280 | -0.005 [-0.023, +0.013] |
| mt_p280 - ap_p280_skip | -0.003 [-0.019, +0.013] |
| mt_p560 - ts_p560_f25_a560 | -0.005 [-0.021, +0.011] |
| mt_p560 - ap_p560_skip | -0.008 [-0.023, +0.007] |

Checks: stock280_skip pred == gen pred [500, 500]; stock560_skip pred == gen pred [497, 500]; stock1120_skip pred == gen pred [492, 500]; stock280_skip first token == generate first token [500, 500]; band (step 1) == stored ts_p280 band [500, 500]; stock560_skip first token == generate first token [497, 500]; band (step 1) == stored ts_p560 band [500, 500]

Zoom rate on the 500 questions: mt_p280 1.000; mt_p560 1.000; mtg_p280_Ta 0.220; mtg_p280_Tb 0.436; mtg_p560_Ta 0.060; mtg_p560_Tb 0.240

### Timing, device a: NVIDIA RTX PRO 4500 Blackwell Server Edition (code dfefbfc)

InfographicVQA (ms):

| Setting | pre | vision | llm | decode1 | band pre | band vision | llm2 | total | % Stock-560 | % Stock-1120 | zoom rate timed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock280 | 10.3 | 21.6 | 33.0 | – | – | – | – | 64.8 | 61.5% [60.3, 62.9] | 30.1% [29.1, 31.2] | – |
| stock560 | 15.5 | 41.3 | 48.6 | – | – | – | – | 105.4 | 100.0% [100.0, 100.0] | 48.9% [48.0, 49.9] | – |
| stock1120 | 29.9 | 104.9 | 80.9 | – | – | – | – | 215.8 | 204.6% [200.5, 208.5] | 100.0% [100.0, 100.0] | – |
| ts_p280_f25_a280 | 9.8 | 21.6 | 33.5 | – | 5.4 | 21.5 | 48.7 | 140.6 | 133.3% [131.6, 135.1] | 65.2% [64.1, 66.4] | – |
| ap_p280_skip | 9.7 | 21.5 | 30.4 | – | 5.1 | 21.4 | 36.0 | 124.1 | 117.7% [115.9, 119.6] | 57.5% [56.3, 59.0] | – |
| mt_p280 | 9.7 | 21.4 | 34.6 | 0.0 | 5.6 | 21.4 | 35.9 | 128.6 | 121.9% [120.2, 123.8] | 59.6% [58.4, 61.0] | 1.0 |
| mtg_p280_Ta | 9.8 | 21.4 | 34.6 | 0.0 | 2.9 | 11.5 | 19.1 | 99.3 | 94.2% [86.4, 102.3] | 46.0% [42.2, 50.1] | 0.5333333333333333 |
| mtg_p280_Tb | 9.6 | 21.4 | 34.6 | 0.0 | 3.9 | 15.4 | 25.8 | 110.6 | 104.9% [97.7, 111.8] | 51.3% [47.7, 54.8] | 0.7166666666666667 |
| ts_p560_f25_a560 | 14.3 | 41.2 | 48.9 | – | 5.7 | 21.7 | 61.2 | 193.1 | 183.2% [180.9, 185.3] | 89.5% [88.7, 90.4] | – |
| ap_p560_skip | 14.5 | 41.1 | 45.1 | – | 5.2 | 21.6 | 37.4 | 164.9 | 156.3% [155.0, 157.8] | 76.4% [75.4, 77.5] | – |
| mt_p560 | 14.4 | 40.9 | 50.4 | 0.0 | 6.0 | 21.6 | 37.2 | 170.5 | 161.7% [160.2, 163.2] | 79.0% [78.0, 80.1] | 1.0 |
| mtg_p560_Ta | 14.6 | 41.0 | 50.4 | 0.0 | 2.8 | 9.6 | 16.0 | 134.5 | 127.6% [120.3, 135.3] | 62.4% [58.7, 66.1] | 0.43333333333333335 |
| mtg_p560_Tb | 14.5 | 41.1 | 50.5 | 0.0 | 3.4 | 12.4 | 21.1 | 143.0 | 135.6% [128.1, 143.4] | 66.3% [62.6, 70.0] | 0.5666666666666667 |

Checks: mt_p280 band == ts_p280 band (timed pages) [60, 60]; mt_p560 band == ts_p560 band (timed pages) [60, 60]

DocVQA (ms):

| Setting | pre | vision | llm | decode1 | band pre | band vision | llm2 | total | % Stock-560 | % Stock-1120 | zoom rate timed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock280 | 9.5 | 21.6 | 33.2 | – | – | – | – | 64.3 | 63.5% [62.3, 64.9] | 30.3% [29.4, 31.5] | – |
| stock560 | 12.2 | 40.8 | 48.4 | – | – | – | – | 101.3 | 100.0% [100.0, 100.0] | 47.7% [47.0, 48.6] | – |
| stock1120 | 25.4 | 105.8 | 81.0 | – | – | – | – | 212.4 | 209.6% [205.9, 212.6] | 100.0% [100.0, 100.0] | – |
| ts_p280_f25_a280 | 9.3 | 21.7 | 33.8 | – | 5.1 | 22.5 | 47.2 | 139.6 | 137.8% [135.8, 139.5] | 65.8% [64.4, 67.2] | – |
| ap_p280_skip | 9.1 | 21.5 | 30.1 | – | 4.7 | 22.3 | 34.2 | 121.9 | 120.3% [118.5, 122.0] | 57.4% [56.1, 59.0] | – |
| mt_p280 | 9.2 | 21.4 | 34.7 | 0.0 | 5.4 | 22.2 | 35.1 | 128.2 | 126.5% [124.6, 128.4] | 60.4% [59.0, 62.1] | 1.0 |
| mtg_p280_Ta | 9.1 | 21.4 | 34.6 | 0.0 | 0.8 | 3.9 | 6.3 | 76.1 | 75.1% [69.7, 81.4] | 35.8% [33.2, 38.8] | 0.18333333333333332 |
| mtg_p280_Tb | 9.1 | 21.4 | 34.7 | 0.0 | 1.4 | 6.9 | 10.9 | 84.4 | 83.2% [76.5, 90.3] | 39.7% [36.5, 43.0] | 0.31666666666666665 |
| ts_p560_f25_a560 | 11.6 | 40.8 | 48.7 | – | 5.1 | 22.6 | 61.4 | 190.4 | 187.9% [186.1, 189.6] | 89.7% [88.9, 90.6] | – |
| ap_p560_skip | 11.5 | 40.8 | 45.1 | – | 4.6 | 22.6 | 35.7 | 160.3 | 158.1% [156.7, 159.6] | 75.5% [74.4, 76.6] | – |
| mt_p560 | 11.6 | 40.4 | 50.1 | 0.0 | 5.4 | 22.6 | 36.5 | 166.7 | 164.5% [163.1, 165.9] | 78.5% [77.4, 79.8] | 1.0 |
| mtg_p560_Ta | 11.3 | 40.6 | 50.2 | 0.0 | 0.2 | 1.1 | 1.8 | 105.2 | 103.8% [100.8, 107.9] | 49.6% [47.9, 51.5] | 0.05 |
| mtg_p560_Tb | 11.2 | 40.7 | 50.3 | 0.0 | 1.1 | 5.5 | 8.9 | 117.7 | 116.2% [109.8, 123.1] | 55.4% [52.4, 58.7] | 0.25 |

Checks: mt_p280 band == ts_p280 band (timed pages) [60, 60]; mt_p560 band == ts_p560 band (timed pages) [60, 60]

LLM stage vs prompt tokens (skip stock rows): Stock-280: 296 tokens, 33.1 ms; Stock-560: 565 tokens, 48.5 ms; Stock-1120: 1118 tokens, 81.0 ms; slope 58.3 ms per 1000 tokens, intercept 15.7 ms

### Timing, device b: NVIDIA RTX A4000 (code dfefbfc)

InfographicVQA (ms):

| Setting | pre | vision | llm | decode1 | band pre | band vision | llm2 | total | % Stock-560 | % Stock-1120 | zoom rate timed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock280 | 33.5 | 59.6 | 116.6 | – | – | – | – | 210.6 | 68.9% [67.6, 70.3] | 36.5% [35.4, 37.7] | – |
| stock560 | 56.2 | 123.4 | 125.6 | – | – | – | – | 305.5 | 100.0% [100.0, 100.0] | 52.9% [52.0, 53.9] | – |
| stock1120 | 94.9 | 284.2 | 197.8 | – | – | – | – | 577.1 | 188.9% [185.5, 192.4] | 100.0% [100.0, 100.0] | – |
| ts_p280_f25_a280 | 32.0 | 59.8 | 118.2 | – | 14.8 | 59.1 | 125.2 | 410.7 | 134.5% [132.4, 136.5] | 71.2% [69.7, 72.8] | – |
| ap_p280_skip | 31.5 | 59.5 | 94.9 | – | 14.3 | 59.3 | 128.0 | 388.1 | 127.0% [125.1, 129.1] | 67.2% [65.9, 68.8] | – |
| mt_p280 | 32.9 | 59.4 | 121.9 | 0.0 | 15.4 | 59.1 | 127.2 | 416.5 | 136.4% [134.3, 138.5] | 72.2% [70.7, 73.8] | 1.0 |
| mtg_p280_Ta | 31.3 | 59.3 | 121.7 | 0.0 | 7.5 | 30.8 | 65.8 | 316.7 | 103.7% [95.2, 112.4] | 54.9% [50.4, 59.5] | 0.5166666666666667 |
| mtg_p280_Tb | 31.2 | 59.4 | 122.1 | 0.0 | 10.6 | 43.4 | 93.6 | 361.2 | 118.3% [110.4, 126.1] | 62.6% [58.4, 66.4] | 0.7333333333333333 |
| ts_p560_f25_a560 | 52.4 | 123.0 | 125.9 | – | 15.6 | 59.4 | 154.6 | 531.9 | 174.2% [172.5, 175.9] | 92.2% [91.1, 93.3] | – |
| ap_p560_skip | 52.5 | 123.1 | 124.3 | – | 15.0 | 59.6 | 128.3 | 502.7 | 164.6% [163.0, 166.2] | 87.1% [85.9, 88.3] | – |
| mt_p560 | 53.1 | 123.2 | 154.3 | 0.0 | 16.5 | 59.3 | 128.7 | 535.5 | 175.3% [173.5, 177.2] | 92.8% [91.6, 94.0] | 1.0 |
| mtg_p560_Ta | 54.3 | 123.1 | 154.3 | 0.0 | 7.4 | 26.1 | 55.7 | 421.6 | 138.0% [129.6, 146.6] | 73.1% [68.9, 77.5] | 0.43333333333333335 |
| mtg_p560_Tb | 54.2 | 123.0 | 153.8 | 0.0 | 9.0 | 34.8 | 74.8 | 450.0 | 147.3% [138.7, 156.0] | 78.0% [73.6, 82.4] | 0.5833333333333334 |

Checks: mt_p280 band == ts_p280 band (timed pages) [60, 60]; mt_p560 band == ts_p560 band (timed pages) [60, 60]

DocVQA (ms):

| Setting | pre | vision | llm | decode1 | band pre | band vision | llm2 | total | % Stock-560 | % Stock-1120 | zoom rate timed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stock280 | 31.6 | 61.9 | 126.7 | – | – | – | – | 221.7 | 67.1% [65.5, 68.9] | 37.4% [36.1, 39.0] | – |
| stock560 | 70.8 | 122.7 | 136.7 | – | – | – | – | 330.6 | 100.0% [100.0, 100.0] | 55.8% [54.8, 56.8] | – |
| stock1120 | 108.0 | 285.1 | 199.3 | – | – | – | – | 592.7 | 179.3% [176.0, 182.5] | 100.0% [100.0, 100.0] | – |
| ts_p280_f25_a280 | 31.2 | 62.1 | 129.0 | – | 16.2 | 64.3 | 136.2 | 440.1 | 133.1% [130.3, 136.1] | 74.3% [71.8, 76.8] | – |
| ap_p280_skip | 30.7 | 62.1 | 104.4 | – | 15.6 | 64.0 | 140.3 | 418.7 | 126.7% [124.0, 129.5] | 70.6% [68.3, 73.1] | – |
| mt_p280 | 30.6 | 62.1 | 134.0 | 0.0 | 16.9 | 63.9 | 140.2 | 448.7 | 135.7% [132.9, 138.8] | 75.7% [73.3, 78.4] | 1.0 |
| mtg_p280_Ta | 29.8 | 61.9 | 133.3 | 0.0 | 2.9 | 13.3 | 29.7 | 272.0 | 82.3% [76.0, 89.5] | 45.9% [42.3, 49.9] | 0.21666666666666667 |
| mtg_p280_Tb | 29.8 | 61.8 | 132.7 | 0.0 | 4.1 | 19.7 | 43.0 | 291.4 | 88.1% [81.3, 95.3] | 49.2% [45.1, 53.3] | 0.31666666666666665 |
| ts_p560_f25_a560 | 62.4 | 122.3 | 137.5 | – | 18.8 | 64.1 | 157.4 | 563.0 | 170.3% [168.2, 172.3] | 95.0% [93.4, 96.7] | – |
| ap_p560_skip | 64.5 | 122.3 | 126.4 | – | 17.5 | 63.5 | 137.2 | 531.6 | 160.8% [158.9, 162.6] | 89.7% [88.3, 91.2] | – |
| mt_p560 | 61.9 | 122.3 | 158.3 | 0.0 | 19.5 | 63.8 | 137.9 | 565.8 | 171.2% [168.8, 173.5] | 95.5% [93.9, 97.1] | 1.0 |
| mtg_p560_Ta | 63.2 | 122.2 | 158.6 | 0.0 | 0.7 | 2.1 | 4.5 | 352.2 | 106.5% [103.4, 110.7] | 59.4% [57.7, 61.6] | 0.03333333333333333 |
| mtg_p560_Tb | 65.8 | 122.3 | 158.2 | 0.0 | 4.2 | 15.7 | 34.5 | 401.4 | 121.4% [114.7, 128.9] | 67.7% [64.0, 71.8] | 0.25 |

Checks: mt_p280 band == ts_p280 band (timed pages) [60, 60]; mt_p560 band == ts_p560 band (timed pages) [60, 60]

LLM stage vs prompt tokens (skip stock rows): Stock-280: 296 tokens, 121.7 ms; Stock-560: 565 tokens, 131.1 ms; Stock-1120: 1118 tokens, 198.6 ms; slope 97.7 ms per 1000 tokens, intercept 86.0 ms

### Self-tests

- selftest_a: {"pages": 60, "checks": 120, "band_eq_twopass_live": 120, "logits_equal_cache_vs_nocache_step1": 120, "first_tok_eq": 120, "zoom_c1_cache_eq_nocache": 118, "zoom_c2_cache_eq_nocache": 116, "d_c1_nocache_max": 1.50390625, "d_c2_nocache_max": 4.8125, "c3_answer_text_retokenizes_to_ids": {"c3_text_eq_ids": 120, "c3_n": 120}}
- selftest_b: {"pages": 60, "checks": 120, "band_eq_twopass_live": 120, "logits_equal_cache_vs_nocache_step1": 120, "first_tok_eq": 120, "zoom_c1_cache_eq_nocache": 118, "zoom_c2_cache_eq_nocache": 117, "d_c1_nocache_max": 1.5625, "d_c2_nocache_max": 1.96875, "c3_answer_text_retokenizes_to_ids": {"c3_text_eq_ids": 120, "c3_n": 120}}

## 2026-11-17: Paper P1 + P2, full-scale single-prefill gated zoom (`outputs/results/paper_p1/`, code 4d34745, summary scripts/59 at e34fc72)

Full validation sets (InfoVQA 2,801 questions / 500 images; DocVQA 5,349 / 1,286 docIds), accuracy on device a (RTX PRO 4500 Blackwell Server Edition); timing 300 + 300 seeded random questions on a and b (RTX A4000). Thresholds from 1,000 + 1,000 Cauldron train questions (`thresholds.json` sha 90b2d899…). CIs: (c) paired cluster bootstrap over images (binding), 2,000 resamples; − stock line with time uncertainty in the weight.

Verdict (c): **CONFIRMED**; (q): **CONFIRMED**. Per device (c): a CONFIRMED; b CONFIRMED

| Point | InfoVQA ANLS | − stock line a (c) | time a | − stock line b (c) | time b | DocVQA ANLS | − stock line a (c) | time a | − stock line b (c) | time b |
|---|---|---|---|---|---|---|---|---|---|---|
| g25_p280 | 0.5536 | +0.014 [-0.003, +0.030] | 44.6% | +0.033 [+0.019, +0.047] | 40.4% | 0.8234 | +0.021 [+0.013, +0.029] | 34.7% | +0.026 [+0.019, +0.034] | 31.5% |
| g50_p280 | 0.5855 | +0.023 [+0.009, +0.038] | 51.4% | +0.040 [+0.025, +0.055] | 46.7% | 0.8482 | +0.017 [+0.007, +0.027] | 41.9% | +0.031 [+0.022, +0.039] | 38.3% |
| g75_p280 | 0.6026 | +0.032 [+0.019, +0.046] | 58.2% | +0.041 [+0.026, +0.055] | 52.9% | 0.8604 | +0.008 [+0.000, +0.015] | 51.3% | +0.016 [+0.007, +0.025] | 47.0% |
| g100_p280 | 0.6037 | +0.030 [+0.017, +0.043] | 61.1% | +0.038 [+0.024, +0.052] | 55.6% | 0.8649 | +0.008 [+0.001, +0.016] | 60.1% | +0.011 [+0.004, +0.019] | 55.3% |
| g25_p560 | 0.6146 | +0.041 [+0.031, +0.051] | 61.0% | +0.042 [+0.032, +0.052] | 61.3% | 0.8706 | +0.018 [+0.013, +0.023] | 51.9% | +0.018 [+0.013, +0.023] | 53.9% |
| g50_p560 | 0.6305 | +0.049 [+0.037, +0.061] | 67.9% | +0.051 [+0.039, +0.062] | 67.6% | 0.8801 | +0.024 [+0.019, +0.031] | 58.4% | +0.025 [+0.019, +0.031] | 59.9% |
| g75_p560 | 0.6369 | +0.046 [+0.034, +0.057] | 75.8% | +0.048 [+0.036, +0.060] | 74.7% | 0.8836 | +0.024 [+0.018, +0.030] | 67.2% | +0.024 [+0.018, +0.030] | 68.2% |
| g100_p560 | 0.6366 | +0.042 [+0.030, +0.053] | 79.0% | +0.044 [+0.032, +0.056] | 77.6% | 0.8850 | +0.022 [+0.015, +0.028] | 76.7% | +0.022 [+0.016, +0.028] | 77.1% |
| f25Ta_p280 | 0.5664 | +0.019 [+0.003, +0.035] | 46.1% | +0.040 [+0.027, +0.055] | 41.8% | 0.8336 | +0.022 [+0.014, +0.031] | 36.8% | +0.030 [+0.023, +0.038] | 33.5% |
| f25Tb_p280 | 0.5892 | +0.026 [+0.012, +0.041] | 52.1% | +0.041 [+0.027, +0.056] | 47.4% | 0.8503 | +0.015 [+0.005, +0.026] | 42.8% | +0.030 [+0.022, +0.039] | 39.1% |
| f25Ta_p560 | 0.5973 | +0.028 [+0.020, +0.037] | 57.1% | +0.029 [+0.021, +0.037] | 57.9% | 0.8639 | +0.012 [+0.009, +0.016] | 48.6% | +0.012 [+0.009, +0.016] | 50.8% |
| f25Tb_p560 | 0.6211 | +0.046 [+0.034, +0.057] | 62.6% | +0.047 [+0.035, +0.058] | 62.8% | 0.8736 | +0.020 [+0.015, +0.026] | 52.9% | +0.020 [+0.015, +0.026] | 54.9% |

InfographicVQA stock rows (skip path): Stock-280 0.4703, Stock-560 0.5585, Stock-1120 0.6198; always-zoom mt_p280 0.6037, mt_p560 0.6366.

DocVQA stock rows (skip path): Stock-280 0.7837, Stock-560 0.8508, Stock-1120 0.8733; always-zoom mt_p280 0.8649, mt_p560 0.8850.

Timing device a (NVIDIA RTX PRO 4500 Blackwell Server Edition), ms: Info stock280 63.6, stock560 100.9, stock1120 208.7, mt_p280 127.6, mt_p560 164.9, g50r_p280 107.4, g50r_p560 142.1 ; DocV stock280 63.1, stock560 98.4, stock1120 210.6, mt_p280 126.6, mt_p560 161.4, g50r_p280 89.5, g50r_p560 123.4. LLM stage vs prompt tokens: 295 tok 33.1 ms; 565 tok 48.3 ms; 1118 tok 80.2 ms; slope 57.2 ms/1000.

Timing device b (NVIDIA RTX A4000), ms: Info stock280 152.2, stock560 278.0, stock1120 555.4, mt_p280 309.0, mt_p560 431.0, g50r_p280 261.5, g50r_p560 376.4 ; DocV stock280 149.8, stock560 271.3, stock1120 552.4, mt_p280 305.6, mt_p560 425.7, g50r_p280 214.6, g50r_p560 332.9. LLM stage vs prompt tokens: 295 tok 72.8 ms; 565 tok 123.8 ms; 1118 tok 208.4 ms; slope 163.0 ms/1000.

Full tables (both schemes, sub-set U, cascade, random gate, sweep): `outputs/results/paper_p1/summary.md`, `sweep.csv`.

## P0 thinking-mode reference check (2026-11-17; scripts 60/61, code `f09bc1c`; rule decisions.md 16:00 / 16:15 UTC; results `outputs/results/paper_p0_thinking/`)

Stock Gemma 4 E4B, processor + `model.generate`, greedy, batch 64 (left padding), prompt "<question>\nAnswer the question using a single word or phrase.", ANLS (tau 0.5). Thinking = `enable_thinking=True` in the model's chat template (system turn `<|think|>`), `max_new_tokens` 2048, answer = `tokenizer.parse_response(...)["content"]`; non-thinking `max_new_tokens` 32. GPU RTX PRO 4500 Blackwell Server Edition. Stage 1 verdict **PARTLY**; stage 2 verdict **REPRODUCED** (280 within 3.49 of 3.5).

Stage 1 (InfographicVQA j % 5 == 0 first 500; DocVQA j % 10 == 0 first 500; DocVQA thinking rows dropped, decisions.md 16:58 UTC):

| Set | Budget | Report (thinking) | Non-thinking | Thinking | t − n [95% CI, paired bootstrap 2,000] | Unfinished | Tokens/q t (think + answer) | s/q n / t |
|---|---|---|---|---|---|---|---|---|
| InfographicVQA | 280 | 54.8 | 47.33 | 58.50 | +11.2 [+7.3, +15.0] | 0 | 352 (348 + 3.6) | 0.084 / 1.83 |
| InfographicVQA | 1120 | 70.0 | 61.47 | 69.43 | +8.0 [+3.9, +11.7] | 0 | 301 (297 + 3.6) | 0.405 / 3.02 |
| DocVQA | 280 | – | 80.24 | – | – | – | – | 0.082 / – |
| DocVQA | 1120 | – | 87.44 | – | – | – | – | 0.402 / – |

Non-thinking vs stored `stock{B}_gen` (prefill_zoom_v2 test file; feature-injection path): identical answers 477 / 478 / 493 / 498 of 500 (Info 280 / Info 1120 / Doc 280 / Doc 1120); ANLS 47.33 vs 47.29, 61.47 vs 61.66, 80.24 vs 80.23, 87.44 vs 87.44.

Stage 2 (all 2,801 InfographicVQA validation questions, thinking; non-thinking = P1 `stock{B}_skip`, complete, qid match 2,801/2,801):

| Budget | Report | Thinking | P1 non-thinking | t − n [95% CI] | Unfinished (hit cap) | Thought channel opened | Answers > 8 words | Tokens/q (think + answer) | s/q |
|---|---|---|---|---|---|---|---|---|---|
| 280 | 54.8 | 58.29 | 47.03 | +11.3 [+9.6, +13.0] | 1 | 2,578 / 2,801 | 44 | 361 (357 + 3.6) | 2.05 |
| 1120 | 70.0 | 71.29 | 61.98 | +9.3 [+7.9, +10.8] | 1 | 2,420 / 2,801 | 30 | 289 (285 + 3.4) | 2.61 |

Our subset n rows vs P1 skip rows: 475 / 475 of 500 identical answers. Selftest: non-thinking batched = batch-1 = stored on 12/12; thinking batched vs batch-1 (6 rows, 280): 5/6 same answer, 2/6 identical text (chains drift in bf16). Stage 2 was resumed once after a container restart at ≈ 20:35 UTC (no audit-log action; cause unknown), from 2,548 of 2,801 rows, same code and settings.

## 2026-11-17 22:10 UTC: Paper P5 ablation table (re-run, trimmed scope), raw tables

Code `41684f8`, pod `e5225njs6r563u` (RTX PRO 4500 Blackwell workstation), S = 500 + 500, image-cluster bootstrap 2,000 resamples (question-level CIs in `outputs/results/paper_p5/summary.md`); timing 100 + 100 questions of P1's timing sample, batch 1, median of 3 (the header line of the stored summary.md says 150 + 150: stale text, the timing section and raw rows show 100 + 100). Method rows equal P1's stored rows on 500 / 500 per set and row. (D) not run (coordinator scope); (E) stock hf / trim and no-skip are timed only.

## (A) band source

| Row | InfoVQA p280 | DocVQA p280 | InfoVQA p560 | DocVQA p560 |
|---|---|---|---|---|
| layer 29 (method) | 0.5983 (method) | 0.8682 (method) | 0.6392 (method) | 0.8848 (method) |
| layer 23 | 0.6008 (+0.003 [-0.014, +0.020]) | 0.8601 (-0.008 [-0.022, +0.005]) | 0.6515 (+0.012 [-0.002, +0.029]) | 0.8826 (-0.002 [-0.012, +0.008]) |
| layer 35 | 0.5902 (-0.008 [-0.023, +0.006]) | 0.8620 (-0.006 [-0.015, +0.002]) | 0.6405 (+0.001 [-0.014, +0.015]) | 0.8812 (-0.004 [-0.014, +0.007]) |
| layer 41 | 0.5864 (-0.012 [-0.027, +0.004]) | 0.8585 (-0.010 [-0.023, +0.002]) | 0.6483 (+0.009 [-0.005, +0.025]) | 0.8835 (-0.001 [-0.012, +0.010]) |
| random band (seeded) | 0.5046 (-0.094 [-0.130, -0.059]) | 0.7945 (-0.074 [-0.102, -0.048]) | 0.5757 (-0.063 [-0.093, -0.036]) | 0.8504 (-0.034 [-0.053, -0.016]) |
| centre band | 0.4987 (-0.100 [-0.134, -0.065]) | 0.8073 (-0.061 [-0.088, -0.035]) | 0.5471 (-0.092 [-0.122, -0.062]) | 0.8479 (-0.037 [-0.061, -0.014]) |
| Stock-1120 attention (upper bound) | 0.6175 (+0.019 [-0.005, +0.043]) | 0.8745 (+0.006 [-0.008, +0.021]) | 0.6545 (+0.015 [-0.002, +0.033]) | 0.8843 (-0.001 [-0.009, +0.008]) |

## (B) band size

| Row | InfoVQA p280 | DocVQA p280 | InfoVQA p560 | DocVQA p560 |
|---|---|---|---|---|
| 12.5% of the rows | 0.5517 (-0.047 [-0.074, -0.020]) | 0.8348 (-0.033 [-0.055, -0.013]) | 0.6282 (-0.011 [-0.034, +0.010]) | 0.8756 (-0.009 [-0.027, +0.008]) |
| 25% (method) | 0.5983 (method) | 0.8682 (method) | 0.6392 (method) | 0.8848 (method) |
| 50% of the rows | 0.6051 (+0.007 [-0.021, +0.035]) | 0.8759 (+0.008 [-0.011, +0.026]) | 0.6132 (-0.026 [-0.054, -0.000]) | 0.8894 (+0.005 [-0.009, +0.019]) |


Time (B), device a (NVIDIA RTX PRO 4500 Blackwell):

| Row | InfoVQA p280 | DocVQA p280 | InfoVQA p560 | DocVQA p560 |
|---|---|---|---|---|
| 12.5% of the rows | 203.7 ms (97.8% [97.0, 98.6]); Δ -3.6 [-5.2, -2.6] ms | 197.6 ms (102.8% [101.7, 103.8]); Δ -2.5 [-2.9, -2.0] ms | 227.4 ms (109.2% [107.9, 110.4]); Δ -3.0 [-4.2, -2.1] ms | 213.0 ms (110.8% [109.8, 111.8]); Δ -2.9 [-3.4, -2.4] ms |
| 25% (method) | 207.3 ms (99.5% [98.6, 100.5]) | 200.0 ms (104.1% [103.0, 105.1]) | 230.4 ms (110.6% [109.2, 112.1]) | 215.9 ms (112.3% [111.3, 113.3]) |
| 50% of the rows | 222.1 ms (106.6% [104.8, 108.8]); Δ +14.8 [+12.0, +18.4] ms | 213.0 ms (110.9% [109.7, 112.0]); Δ +13.0 [+12.5, +13.5] ms | 245.3 ms (117.8% [115.9, 120.0]); Δ +14.9 [+12.5, +17.8] ms | 229.2 ms (119.3% [118.2, 120.4]); Δ +13.3 [+12.7, +14.0] ms |

## (C) band budget (band density)

| Row | InfoVQA p280 | DocVQA p280 | InfoVQA p560 | DocVQA p560 |
|---|---|---|---|---|
| band at Stock-280 density | 0.4913 (-0.107 [-0.140, -0.076]) | 0.8247 (-0.044 [-0.068, -0.021]) | 0.5547 (-0.084 [-0.113, -0.060]) | 0.8570 (-0.028 [-0.046, -0.011]) |
| band at Stock-560 density | 0.5491 (-0.049 [-0.072, -0.026]) | 0.8418 (-0.026 [-0.046, -0.008]) | 0.5921 (-0.047 [-0.073, -0.022]) | 0.8694 (-0.015 [-0.031, -0.001]) |
| band at 1120 density (method) | 0.5983 (method) | 0.8682 (method) | 0.6392 (method) | 0.8848 (method) |

## (E) mechanism

| Row | InfoVQA p280 | DocVQA p280 | InfoVQA p560 | DocVQA p560 |
|---|---|---|---|---|
| two-pass zoom (second LLM pass) | 0.6042 (+0.006 [-0.020, +0.033]) | 0.8735 (+0.005 [-0.012, +0.023]) | 0.6205 (-0.019 [-0.047, +0.006]) | 0.8900 (+0.005 [-0.012, +0.022]) |
| single prefill, no layer skip | – | – | – | – |
| single prefill with the skip (method) | 0.5983 (method) | 0.8682 (method) | 0.6392 (method) | 0.8848 (method) |


Time (E), device a (NVIDIA RTX PRO 4500 Blackwell):

| Row | InfoVQA p280 | DocVQA p280 | InfoVQA p560 | DocVQA p560 |
|---|---|---|---|---|
| two-pass zoom (second LLM pass) | 201.8 ms (96.9% [95.9, 98.0]); Δ -5.5 [-5.8, -5.2] ms | 193.9 ms (100.9% [99.9, 101.9]); Δ -6.1 [-6.6, -5.7] ms | 225.9 ms (108.5% [107.1, 110.0]); Δ -4.5 [-4.9, -4.0] ms | 210.8 ms (109.7% [108.6, 110.6]); Δ -5.1 [-5.6, -4.7] ms |
| single prefill, no layer skip | 207.3 ms (99.5% [98.6, 100.6]); Δ +0.0 [-0.2, +0.2] ms | 200.6 ms (104.4% [103.3, 105.4]); Δ +0.6 [+0.4, +0.8] ms | 231.4 ms (111.1% [109.6, 112.6]); Δ +1.0 [+0.5, +1.5] ms | 216.1 ms (112.5% [111.4, 113.5]); Δ +0.2 [-0.1, +0.6] ms |
| single prefill with the skip (method) | 207.3 ms (99.5% [98.6, 100.5]) | 200.0 ms (104.1% [103.0, 105.1]) | 230.4 ms (110.6% [109.2, 112.1]) | 215.9 ms (112.3% [111.3, 113.3]) |

## (E) mechanism, stock rows (Δ = row minus the same budget's trimmed + skip row)

| Row | InfoVQA 280 | DocVQA 280 | InfoVQA 560 | DocVQA 560 | InfoVQA 1120 | DocVQA 1120 |
|---|---|---|---|---|---|---|
| plain HF generate path | – | – | – | – | – | – |
| trimmed path | – | – | – | – | – | – |
| trimmed + skip path (method's stock rows) | 0.4741 | 0.8023 | 0.5574 | 0.8585 | 0.6132 | 0.8803 |

Time, device a:

| Row | InfoVQA 280 | DocVQA 280 | InfoVQA 560 | DocVQA 560 | InfoVQA 1120 | DocVQA 1120 |
|---|---|---|---|---|---|---|
| plain HF generate path | 112.6 ms (54.1% [52.7, 55.6]); Δ +7.3 [+6.7, +7.7] ms | 106.4 ms (55.4% [54.8, 56.0]); Δ +7.6 [+7.3, +7.9] ms | 152.6 ms (73.3% [72.1, 74.5]); Δ +24.3 [+23.6, +24.8] ms | 140.0 ms (72.9% [72.2, 73.5]); Δ +25.0 [+24.7, +25.4] ms | 324.2 ms (155.6% [153.6, 157.3]); Δ +115.9 [+115.2, +116.5] ms | 307.4 ms (160.0% [159.2, 160.7]); Δ +115.2 [+114.6, +115.7] ms |
| trimmed path | 105.4 ms (50.6% [49.2, 52.3]); Δ +0.1 [-0.5, +0.5] ms | 98.8 ms (51.4% [50.9, 52.0]); Δ -0.0 [-0.3, +0.2] ms | 128.7 ms (61.8% [60.4, 63.3]); Δ +0.4 [-0.3, +0.8] ms | 115.8 ms (60.3% [59.6, 60.9]); Δ +0.8 [+0.4, +1.4] ms | 242.0 ms (116.2% [115.6, 116.7]); Δ +33.7 [+33.3, +34.1] ms | 226.0 ms (117.6% [117.4, 117.9]); Δ +33.9 [+33.6, +34.1] ms |
| trimmed + skip path (method's stock rows) | 105.3 ms (50.6% [49.1, 52.2]) | 98.9 ms (51.5% [50.9, 52.0]) | 128.3 ms (61.6% [60.2, 63.1]) | 115.0 ms (59.9% [59.3, 60.4]) | 208.3 ms (100.0% [100.0, 100.0]) | 192.2 ms (100.0% [100.0, 100.0]) |

## (E) mechanism, stock rows (Δ = row minus the same budget's trimmed + skip row)

| Row | InfoVQA 280 | DocVQA 280 | InfoVQA 560 | DocVQA 560 | InfoVQA 1120 | DocVQA 1120 |
|---|---|---|---|---|---|---|
| plain HF generate path | – | – | – | – | – | – |
| trimmed path | – | – | – | – | – | – |
| trimmed + skip path (method's stock rows) | 0.4741 | 0.8023 | 0.5574 | 0.8585 | 0.6132 | 0.8803 |

Time, device a:

| Row | InfoVQA 280 | DocVQA 280 | InfoVQA 560 | DocVQA 560 | InfoVQA 1120 | DocVQA 1120 |
|---|---|---|---|---|---|---|
| plain HF generate path | 112.6 ms (54.1% [52.7, 55.6]); Δ +7.3 [+6.7, +7.7] ms | 106.4 ms (55.4% [54.8, 56.0]); Δ +7.6 [+7.3, +7.9] ms | 152.6 ms (73.3% [72.1, 74.5]); Δ +24.3 [+23.6, +24.8] ms | 140.0 ms (72.9% [72.2, 73.5]); Δ +25.0 [+24.7, +25.4] ms | 324.2 ms (155.6% [153.6, 157.3]); Δ +115.9 [+115.2, +116.5] ms | 307.4 ms (160.0% [159.2, 160.7]); Δ +115.2 [+114.6, +115.7] ms |
| trimmed path | 105.4 ms (50.6% [49.2, 52.3]); Δ +0.1 [-0.5, +0.5] ms | 98.8 ms (51.4% [50.9, 52.0]); Δ -0.0 [-0.3, +0.2] ms | 128.7 ms (61.8% [60.4, 63.3]); Δ +0.4 [-0.3, +0.8] ms | 115.8 ms (60.3% [59.6, 60.9]); Δ +0.8 [+0.4, +1.4] ms | 242.0 ms (116.2% [115.6, 116.7]); Δ +33.7 [+33.3, +34.1] ms | 226.0 ms (117.6% [117.4, 117.9]); Δ +33.9 [+33.6, +34.1] ms |
| trimmed + skip path (method's stock rows) | 105.3 ms (50.6% [49.1, 52.2]) | 98.9 ms (51.5% [50.9, 52.0]) | 128.3 ms (61.6% [60.2, 63.1]) | 115.0 ms (59.9% [59.3, 60.4]) | 208.3 ms (100.0% [100.0, 100.0]) | 192.2 ms (100.0% [100.0, 100.0]) |

## (F) gate signal (offline from the stored first-token distribution of the skip-stock first look)

AUROC: positives = first-look (stock_skip) ANLS < 0.5, score = low confidence (entropy, -max prob, -margin, seeded uniform). Gated rows: zoom answer mt_pB if the gate fires, else stock_skip. Thresholds (primary): P1's procedure on P1's 1,000 + 1,000 train-split calibration rows, pooled, zoom rate r: entropy > quantile(H, 1 - r) (= thresholds.json), max prob / margin < quantile(signal, r); random = exactly round(r n) zoomed questions per set, mean over 200 draws. Matched-rate rows (reported only): every signal at exactly round(r n) zoomed questions per set by its own test ranking.

AUROC (image-cluster CI; Δ vs entropy with image-cluster CI):

| Signal | InfoVQA p280 | DocVQA p280 | InfoVQA p560 | DocVQA p560 |
|---|---|---|---|---|
| entropy | 0.800 [0.757, 0.839] (method) | 0.822 [0.773, 0.867] (method) | 0.820 [0.780, 0.857] (method) | 0.842 [0.788, 0.891] (method) |
| maxp | 0.798 [0.754, 0.837]; Δ -0.002 [-0.010, +0.005] | 0.814 [0.765, 0.860]; Δ -0.007 [-0.016, +0.000] | 0.817 [0.777, 0.854]; Δ -0.003 [-0.010, +0.003] | 0.831 [0.775, 0.880]; Δ -0.012 [-0.020, -0.004] |
| margin | 0.791 [0.747, 0.831]; Δ -0.009 [-0.023, +0.003] | 0.807 [0.756, 0.855]; Δ -0.014 [-0.027, -0.003] | 0.812 [0.772, 0.850]; Δ -0.008 [-0.019, +0.002] | 0.822 [0.766, 0.871]; Δ -0.020 [-0.033, -0.009] |
| random | 0.477 [0.431, 0.527]; Δ -0.323 [-0.383, -0.260] | 0.561 [0.492, 0.628]; Δ -0.261 [-0.345, -0.179] | 0.479 [0.429, 0.533]; Δ -0.341 [-0.402, -0.278] | 0.545 [0.469, 0.616]; Δ -0.297 [-0.392, -0.204] |

Positives (first-look ANLS < 0.5): InfoVQA p280 246/500; DocVQA p280 89/500; InfoVQA p560 204/500; DocVQA p560 64/500

Gated ANLS at calibration zoom rates 25 / 50 / 75% (P1 threshold procedure; realised test zoom rate in brackets); Δ vs entropy, image-cluster CI:

| Signal | rate | InfoVQA p280 | DocVQA p280 | InfoVQA p560 | DocVQA p560 |
|---|---|---|---|---|---|
| entropy | 25% | 0.5526 (0.43) | 0.8401 (0.15) | 0.6242 (0.42) | 0.8866 (0.18) |
| maxp | 25% | 0.5559 (0.38); Δ +0.003 [-0.010, +0.016] | 0.8446 (0.17); Δ +0.004 [-0.003, +0.013] | 0.6223 (0.39); Δ -0.002 [-0.010, +0.005] | 0.8820 (0.18); Δ -0.005 [-0.011, +0.000] |
| margin | 25% | 0.5513 (0.37); Δ -0.001 [-0.016, +0.013] | 0.8413 (0.18); Δ +0.001 [-0.010, +0.012] | 0.6176 (0.38); Δ -0.007 [-0.017, +0.003] | 0.8821 (0.20); Δ -0.004 [-0.011, +0.000] |
| random | 25% | 0.5050 (0.25); Δ -0.048 [-0.070, -0.026] | 0.8194 (0.25); Δ -0.021 [-0.037, -0.006] | 0.5776 (0.25); Δ -0.047 [-0.065, -0.029] | 0.8649 (0.25); Δ -0.022 [-0.035, -0.011] |
| entropy | 50% | 0.5748 (0.69) | 0.8569 (0.41) | 0.6374 (0.68) | 0.8839 (0.40) |
| maxp | 50% | 0.5748 (0.68); Δ +0.000 [+0.000, +0.000] | 0.8569 (0.41); Δ +0.000 [+0.000, +0.000] | 0.6374 (0.68); Δ +0.000 [+0.000, +0.000] | 0.8839 (0.40); Δ +0.000 [+0.000, +0.000] |
| margin | 50% | 0.5740 (0.67); Δ -0.001 [-0.004, +0.002] | 0.8541 (0.42); Δ -0.003 [-0.008, +0.002] | 0.6374 (0.68); Δ +0.000 [+0.000, +0.000] | 0.8845 (0.41); Δ +0.001 [+0.000, +0.002] |
| random | 50% | 0.5367 (0.50); Δ -0.038 [-0.056, -0.020] | 0.8348 (0.50); Δ -0.022 [-0.036, -0.010] | 0.5987 (0.50); Δ -0.039 [-0.053, -0.026] | 0.8712 (0.50); Δ -0.013 [-0.023, -0.003] |
| entropy | 75% | 0.5966 (0.89) | 0.8672 (0.67) | 0.6408 (0.91) | 0.8853 (0.67) |
| maxp | 75% | 0.5970 (0.89); Δ +0.000 [-0.000, +0.001] | 0.8652 (0.67); Δ -0.002 [-0.006, +0.000] | 0.6403 (0.90); Δ -0.001 [-0.002, +0.000] | 0.8853 (0.68); Δ +0.000 [+0.000, +0.000] |
| margin | 75% | 0.5965 (0.88); Δ -0.000 [-0.002, +0.001] | 0.8647 (0.68); Δ -0.003 [-0.007, +0.000] | 0.6403 (0.90); Δ -0.001 [-0.002, +0.000] | 0.8853 (0.68); Δ +0.000 [+0.000, +0.000] |
| random | 75% | 0.5676 (0.75); Δ -0.029 [-0.039, -0.019] | 0.8517 (0.75); Δ -0.016 [-0.023, -0.009] | 0.6186 (0.75); Δ -0.022 [-0.030, -0.015] | 0.8781 (0.75); Δ -0.007 [-0.012, -0.002] |

## 2026-11-17 Paper P3: more datasets (ChartQA test, TextVQA val, POPE adversarial + popular + random), single-prefill gated zoom, E4B frozen

Code: eval ChartQA `9e2bd4e`, eval TextVQA / POPE and timing a `e624cab`, timing b `9e2bd4e` (same method code); summary `scripts/71_paper_p3_summary.py` at `47deb31`. Thresholds: P1's file (sha `90b2d899…`), unchanged. Prompts / metrics: lmms-eval `c26b6b27` defaults, verbatim. Devices: a RTX PRO 4500 Blackwell Server Edition (`fz6l9uookcd760`), b RTX A4000 (`wqksifxy5v022s`). CIs: paired cluster bootstrap over images (binding), 2,000 resamples. Full tables: `outputs/results/paper_p3/summary.md`.

| Set (n / images) | metric | Stock-280 | Stock-560 | Stock-1120 | mt_p280 | mt_p560 | rule (c) |
|---|---|---|---|---|---|---|---|
| ChartQA (2,500 / 1,509) | relaxed acc. | 0.5224 | 0.5356 | 0.5368 | 0.5496 | 0.5516 | HELPS (g25–g100_p560 above on a and b) |
| TextVQA (5,000 / 3,166) | VQA acc. | 0.6798 | 0.7137 | 0.7196 | 0.7100 | 0.7267 | HELPS (g25–g100_p560 above on a and b) |
| POPE pooled (9,000 / 500) | accuracy | 0.8676 | 0.8774 | 0.8828 | 0.8510 | 0.8673 | HURTS (g75_p280, g75_p560 below on a and b) |

Point minus stock line, device a / device b (c), time % of Stock-1120 a / b, realised zoom rate:

| Point | ChartQA | TextVQA | POPE |
|---|---|---|---|
| g25_p280 | +0.017 [+0.009, +0.024] / +0.019; 39 / 32%; 0.21 | +0.010 [+0.003, +0.017] / +0.017; 42 / 34%; 0.24 | −0.000 / −0.000; 35 / 28%; 0.006 |
| g50_p280 | +0.018 [+0.007, +0.029] / +0.023; 48 / 39%; 0.44 | −0.003 [−0.011, +0.006] / +0.010 [+0.002, +0.017]; 53 / 42%; 0.52 | −0.004 [−0.010, +0.002] / −0.003; 40 / 32%; 0.14 |
| g75_p280 | +0.014 [+0.003, +0.024] / +0.015; 58 / 47%; 0.73 | −0.005 [−0.013, +0.003] / −0.002; 62 / 49%; 0.76 | −0.026 [−0.034, −0.018] / −0.025 [−0.033, −0.017]; 71 / 56%; 0.93 |
| g100_p280 | +0.014 [+0.003, +0.024] / +0.014; 66 / 54%; 1 | −0.006 [−0.014, +0.002] / −0.004; 72 / 57%; 1 | −0.029 [−0.037, −0.020] / −0.027; 73 / 58%; 1 |
| g25_p560 | +0.016 [+0.009, +0.023] / +0.016; 56 / 56%; 0.22 | +0.013 [+0.007, +0.018] / +0.013; 62 / 59%; 0.29 | +0.002 [−0.002, +0.006] / +0.002; 54 / 52%; 0.03 |
| g50_p560 | +0.017 [+0.008, +0.026] / +0.017; 65 / 63%; 0.45 | +0.011 [+0.005, +0.018] / +0.012; 71 / 66%; 0.55 | −0.003 [−0.009, +0.003] / −0.003; 65 / 61%; 0.32 |
| g75_p560 | +0.018 [+0.008, +0.028] / +0.018; 75 / 70%; 0.76 | +0.010 [+0.003, +0.017] / +0.010; 79 / 73%; 0.79 | −0.014 [−0.021, −0.008] / −0.013 [−0.020, −0.007]; 91 / 81%; 0.996 |
| g100_p560 | +0.015 [+0.005, +0.025] / +0.015; 83 / 77%; 1 | +0.008 [+0.001, +0.016] / +0.009; 89 / 81%; 1 | −0.014 [−0.021, −0.008] / −0.013; 91 / 81%; 1 |

POPE per split, accuracy / F1 (adversarial, popular, random; mean): Stock-280 0.840/0.837, 0.867/0.861, 0.895/0.887; 0.868/0.862. Stock-1120 0.863/0.861, 0.878/0.874, 0.908/0.902; 0.883/0.879. mt_p560 0.837/0.838, 0.865/0.862, 0.900/0.894; 0.867/0.865. g50_p560 0.845/0.846, 0.873/0.871, 0.909/0.904; 0.876/0.874. ChartQA parts (Stock-280 / 560 / 1120 / mt_p560): human 0.375 / 0.384 / 0.381 / 0.403; augmented 0.670 / 0.687 / 0.693 / 0.700. Format-lenient re-reading of the same ChartQA answers (reported only): 0.650 / 0.672 / 0.674 / 0.684.

## 2026-11-17: Paper P4, single-prefill gated zoom on Gemma 4 E2B (full validation sets; device a only)

Code `9ec524c` (eval, timing), summary `scripts/73` (commit below); model `google/gemma-4-E2B-it` rev `4adf1574…`, band layer 19, SDPA last-row fix (decisions.md 19:30 UTC); thresholds sha256 `b7b94ff7…`; device a = RTX PRO 4500 Blackwell (workstation), EUR-IS-1, 6 threads; device b dropped (drop order item 2), no g50 real check (item 1). Verdict, scheme (c) image-cluster bootstrap (binding): **PARTIAL** (device a; passing g25_p560, g50_p560, 9.0 points of Stock-1120 time apart); scheme (q): CONFIRMED (g25/g50/g75_p560). Results `outputs/results/paper_p4/summary.md`.

Stock (skip path) ANLS InfoVQA / DocVQA: 280 0.3713 / 0.7330; 560 0.4740 / 0.8154; 1120 0.5423 / 0.8561. Time ms (Info / Doc): Stock-280 66.7 / 63.9; Stock-560 90.4 / 84.9; Stock-1120 165.8 / 171.8; mt_p280 128.1 / 125.7; mt_p560 151.4 / 147.1.

| Point | ANLS Info / Doc | − stock line Info (c) | − stock line Doc (c) | time % Stock-1120 Info / Doc | zoom rate test Info / Doc | − Stock-1120 Info / Doc | − random gate Info / Doc | − cascade Info / Doc |
|---|---|---|---|---|---|---|---|---|
| g25_p280 | 0.443 / 0.768 | -0.036 [-0.051, -0.020] | -0.009 [-0.022, +0.004] | 57.5 / 43.7% | 0.470 / 0.176 | -0.100 [-0.117, -0.081] / -0.088 [-0.099, -0.078] | +0.013 [+0.005, +0.022] / +0.020 [+0.015, +0.025] | -0.029 [-0.041, -0.017] / -0.020 [-0.026, -0.014] |
| g50_p280 | 0.480 / 0.795 | -0.013 [-0.028, +0.002] | -0.022 [-0.031, -0.012] | 66.7 / 51.1% | 0.733 / 0.398 | -0.063 [-0.079, -0.046] / -0.061 [-0.071, -0.051] | +0.018 [+0.011, +0.024] / +0.028 [+0.022, +0.034] | -0.038 [-0.054, -0.023] / -0.033 [-0.041, -0.025] |
| g75_p280 | 0.493 / 0.813 | -0.010 [-0.025, +0.005] | -0.012 [-0.020, -0.004] | 73.9 / 61.6% | 0.912 / 0.679 | -0.049 [-0.066, -0.032] / -0.043 [-0.053, -0.033] | +0.009 [+0.006, +0.012] / +0.022 [+0.018, +0.026] | -0.047 [-0.064, -0.030] / -0.038 [-0.047, -0.029] |
| g100_p280 | 0.495 / 0.818 | -0.013 [-0.028, +0.001] | -0.016 [-0.024, -0.008] | 77.3 / 73.2% | 1.000 / 1.000 | -0.047 [-0.065, -0.030] / -0.038 [-0.047, -0.028] | – / – | -0.047 [-0.065, -0.030] / -0.038 [-0.047, -0.028] |
| g25_p560 | 0.523 / 0.832 | +0.025 [+0.014, +0.036] | +0.012 [+0.007, +0.017] | 70.1 / 55.1% | 0.417 / 0.160 | -0.020 [-0.035, -0.006] / -0.024 [-0.032, -0.016] | +0.018 [+0.011, +0.026] / +0.012 [+0.008, +0.017] | +0.007 [-0.003, +0.017] / -0.006 [-0.012, -0.001] |
| g50_p560 | 0.539 / 0.838 | +0.025 [+0.012, +0.038] | +0.012 [+0.005, +0.018] | 80.8 / 62.6% | 0.715 / 0.386 | -0.004 [-0.018, +0.011] / -0.018 [-0.027, -0.010] | +0.012 [+0.007, +0.018] / +0.012 [+0.007, +0.016] | +0.006 [-0.008, +0.019] / -0.012 [-0.020, -0.005] |
| g75_p560 | 0.549 / 0.841 | +0.024 [+0.010, +0.037] | +0.006 [-0.000, +0.014] | 88.5 / 73.3% | 0.908 / 0.668 | +0.007 [-0.008, +0.021] / -0.015 [-0.023, -0.007] | +0.008 [+0.005, +0.011] / +0.007 [+0.004, +0.010] | +0.007 [-0.008, +0.021] / -0.014 [-0.022, -0.006] |
| g100_p560 | 0.547 / 0.843 | +0.018 [+0.004, +0.032] | -0.001 [-0.009, +0.006] | 91.3 / 85.6% | 1.000 / 1.000 | +0.005 [-0.010, +0.020] / -0.013 [-0.021, -0.004] | – / – | +0.005 [-0.010, +0.020] / -0.013 [-0.021, -0.004] |

LLM stage vs prompt tokens (stock rows, device a): 295 tokens 32.1 ms; 565 tokens 34.9 ms; 1118 tokens 35.2 ms; slope 3.2 ms / 1000 tokens.

| 2026-11-18 | P6 hidden-test submission files (DocVQA Task 1, InfoVQA Task 3) | code `92ed847`, pod `8lzprww4d7kdwg` (RTX PRO 4500 Blackwell Server Edition) | id checks passed (DocVQA test = RRC example id set, 5,188; InfoVQA 3,288 / 579 images); smoke gate exact vs P1 (50 + 50, every row, entropy, band, gate); test zoom rates g25 / g50 / g75 InfoVQA 0.405 / 0.678 / 0.900, DocVQA 0.184 / 0.425 / 0.703; 14 files in `outputs/results/paper_p6_test/submit/`, all validated; scores pending (user uploads); test timing running at hand-back |
| 2026-11-18 | P7 "look and think": zoom + thinking mode on, InfographicVQA validation (thinking ON by user decision, this run only) | code `d4c3fb6` (selftest `f4c3c92`), pod `m5v2pf5b400lz7` (RTX PRO 4500 Blackwell Server Edition) | gates: thinking-off c1 = P1 `mt_p560` 48 / 50, band 560 = P1 50 / 50 (+ 64 / 64), stock 1120 thinking vs P0 19 / 20 (P0 path) and 20 / 20 (inject path); ANLS `zt_p1120` 0.715, `zt_p560` 0.704 (vs stored `t1120` 0.713, `mt_p560` 0.637); `zt_p1120 − t1120` +0.002 [−0.013, +0.015], `zt_p560 − t1120` −0.009 [−0.024, +0.005] (image clusters) → **NO**; no thought channel on 1,483 / 1,470 of 2,801 zt rows (P0 t1120: 381); 193 / 199 generated tokens per question (t1120: 289); `t560` incomplete 384 / 2,801 (pod stopped by RunPod, low balance); ≈ $2.45 |
| 2026-11-21 | P10 phase 1 "think longer or look closer" (validation; cascade with the entropy gate G-ent, thinking-row timing inversion; learned gate discarded by the user) | code `9976a1f` (pods), summary `scripts/87` at the commit of this row; gate file (thresholds only) sha `8518d20e…216d` committed before scoring; pods `aavaikxhj6o42o` (a: fitting pass A 9,000, features, timing 300) and `pnpo1axo52znbr` (b: 19,325 thinking rows), both RTX PRO 4500 Blackwell Server Edition | selftests 50 / 50 bit-equal per set (a1, e1, band, a2, stock 280 / 1120), `t1120` P0 path 19 / 20; features vs stored 2,801 / 1,502 / 1,500 equal; rules printed by 87: overall G-ent NO (strict; MATCH ChartQA only, GATE InfographicVQA only), G-trn and TRAINED GATE HELPS not run (discarded), timing SUBSTITUTION ONLY (substitution 3 / 3, inversion InfographicVQA only); reported: pool6, thinking-skip control, refiner rows (`outputs/results/paper_p10/summary.md`) | ≈ $13.99 (a $6.33, b $7.66; uptime estimates) |
| 2026-11-24 | Refiner run 4, rung 280 (RUNG=280, PART=28k, CAP_PASSES=2, CONT_LR=1e-4): the six 28k arms continued to convergence (halving on plateau) | code `2379464`, pod `vagaxowjjiy5uo` (RTX 5090, Community) | 5 of 6 arms CONVERGED (Transformer seed 2 `attn:2` NOT CONVERGED at the step cap); InfographicVQA / DocVQA val (2,000 each, one batch), stock-280 0.4581 / 0.7764: CNN 28k converged gain +0.0218 [+0.0109, +0.0326] / +0.0282 [+0.0183, +0.0388]; Transformer 28k converged gain +0.0167 [+0.0050, +0.0290] / +0.0150 [+0.0037, +0.0261] (one seed, attn:2, NOT CONVERGED at the step cap); CNN − Transformer +0.0051 [−0.0045, +0.0145] / +0.0132 [+0.0057, +0.0209] (`outputs/results/refiner_run4/rung280/summary.md`) | ≈ $6.12 (estimate from created → stop time, not a billing read) |
