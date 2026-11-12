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
