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
