# Gemma 4 E4B internals: verified facts

*Reading note.* The entries are kept as written during the project. "Rule N" refers to the authors' project rules
(rule 2: a merger must equal plain average pooling at initialisation; rule 5: thinking mode off everywhere; rule 6:
`max_soft_tokens` set explicitly on every processor call). Ids such as "F18" refer to the authors' findings log, and
"the README" in the entries of 2026-11-05 means the original project plan; neither is part of the repository. The
runtime checks `m1_checks.py` and `m1_pool_check.py` were run on the development pod and were not kept.

**Source checked:** `transformers==5.15.0` on the RunPod dev pod, at
`/workspace/venv/lib/python3.12/site-packages/transformers/models/gemma4/`.
Model: `google/gemma-4-E4B-it`, snapshot `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` (`config.json` says it was written with `transformers 5.5.0.dev0`).
Line numbers refer to `modeling_gemma4.py` unless another file is named. Runtime checks: `m1_checks.py` and `m1_pool_check.py`, run on the pod on 2026-11-05 (RTX A5000, bf16).

✅ = verified in code/config (and at runtime where noted), ❌ = belief was wrong, ⚠️ = verified, with a caveat that matters for us.

## Beliefs held before verification

| Belief | Status | Evidence |
|---|---|---|
| `vision_config`: hidden 768, intermediate 3072, 16 layers, 12 heads, patch 16, `pooling_kernel_size` 3, `default_output_length` 280, `position_embedding_size` 10240, `use_clipped_linears` true, `standardize` false | ✅ | `config.json` → `vision_config` (also head_dim 64, `rope_theta` 100, `gelu_pytorch_tanh`) |
| Top-level `vision_soft_tokens_per_image` 280; text hidden size 2560 | ✅ | `config.json` |
| Patch embed `Linear(3*16*16, 768, bias=False)` | ✅ | L587 |
| Learned x and y position tables: **added** | ✅ | Table shape `(2, 10240, 768)` (L588). `x_emb + y_emb` (L606–608) is added to the patch projection (L621). Padding positions get zero embedding (L609). |
| Axial 2D RoPE in vision attention | ✅ | `Gemma4VisionRotaryEmbedding` L707–775: head_dim 64 split into an x half and a y half, same frequencies for each axis. |
| Padding patches have position −1 | ✅ | `image_processing_gemma4.py` L115 pads positions with −1; L2038 `padding_positions = (pixel_position_ids == -1).all(-1)` |
| Pooler inside `Gemma4VisionModel` (`vision_tower.pooler`) | ✅ | L2011 |
| Parameter-free average pool by position, `k = sqrt(in_len/out_len)` | ✅ | `_avg_pool_by_positions` L637–662; `k = int((input_seq_len // length) ** 0.5)` (L646), where both lengths are **padded** (`max_patches` and `max_patches // k²`) |
| Then scaled by `sqrt(hidden_size)` | ✅ | L687, done in fp32; the pooler returns fp32 (L684–688) |
| Output length = `num_patches // pooling_kernel_size**2` | ✅ | L2035–2036, computed from padded `max_patches`; empty pooled slots are stripped afterwards (L2055) |
| Projector `embed_vision`: RMSNorm `with_scale=False` → `Linear(768, 2560, bias=False)` | ✅ | L2079–2080, L2089–2090; RMSNorm L197–215. Runtime: 1.97M params. |
| `_SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)`, `max_patches = max_soft_tokens * 9` | ✅ | `image_processing_gemma4.py` L29, L220. Precisely: `max_patches = max_soft_tokens * pooling_kernel_size**2`. |
| Aspect-preserving resize, sides rounded down to multiples of 48 px | ⚠️ | `image_processing_gemma4.py` L51–55: the multiple is `pooling_kernel_size * patch_size`, so **48 px for k=3 and 96 px for k=6**. Bicubic with antialias (L186–191). |
| `do_normalize: false` | ✅ | `processor_config.json`; `image_processing_gemma4.py` L145 |
| Sequence `<boi>` + N image tokens + `<eoi>` | ✅ | `processing_gemma4.py` `replace_image_token` L169–171. No row separators or 2D markers inside the image span. |
| Processor computes N from `pooling_kernel_size` | ✅ | `image_processing_gemma4.py` L248; `processing_gemma4.py` L229, L244 |
| Vision tower ~150M params | ⚠️ | Runtime: **167.4M** |

## Open questions, answered

1. **Decoder layers and attention pattern.** 42 layers: 35 sliding-window (window 512) and 7 full-attention, repeating 5 sliding : 1 full (`config.json` `layer_types`). 8 query heads, 2 KV heads, head_dim 256 (global head_dim 512). `num_kv_shared_layers: 18` (KV sharing across layers). Full-attention RoPE θ = 1e6 with `partial_rotary_factor` 0.25; sliding RoPE θ = 1e4.
   - **Image tokens use plain causal attention in E4B.** `text_config.use_bidirectional_attention` is `None` (runtime-confirmed), so L2398–2409 takes the `create_masks_for_generate` path; the bidirectional-vision mask (L2093–2145) is only for models with `use_bidirectional_attention == "vision"`.
   - LLM positions are plain 1D `arange` (L2383–2386). The LLM gets **no explicit 2D position or row width** for image tokens; it has to infer layout from order.
   - At 560+ image tokens, the sliding layers (window 512) can't see the whole image at once. Not an issue at 140.
   - **KV sharing, read in source on 2026-11-13** (`transformers` 5.15.0, `models/gemma4/modeling_gemma4.py`; not yet run): layers ≥ `num_hidden_layers − num_kv_shared_layers` = 24 are KV-shared (`is_kv_shared_layer`, L1186–1187) and have no `k_proj`/`v_proj` (L1198–1212). In `forward` they take keys/values from `shared_kv_states[layer_type]` (L1240–1244), which the last non-shared layer of each type stores (`store_full_length_kv`, L1188–1191, L1258–1259): sliding layer 22 and full-attention layer 23. Only non-shared layers write to the cache (L1256–1257). The decoder loop passes the same `shared_kv_states` dict to all layers (L1699–1714). **Consequences (to be confirmed by the self-tests of `scripts/28_latency_two_pass.py`):** in layers 24–41 a position's output depends only on its own hidden state and the layer-22/23 keys/values, so (a) the first generated token needs layers 24–41 on the last position only; (b) attention at the full-attention layers 29, 35, 41 is a query at that layer against the layer-23 keys, which explains why the row-AUROC peaks sit at layers 23/29/35/41 (F9/F10 per-layer tables); (c) a cache of layers 0–23 for a prompt prefix is all a later pass needs. `Cache.crop` loops over all 42 cache layers (`cache_utils.py` L1602–1610) and the shared layers' cache entries are never filled, so cropping must be done per filled layer (`src/merger/prefill.py::crop_cache`). Masks under the default (sdpa) attention are a 4D tensor or `None`; with a one-position query and no mask, sdpa does not apply a causal mask (`integrations/sdpa_attention.py` L120).
2. **How PLE treats image-token positions.** Token-identity PLE uses `pad_token_id` at image positions (L2309–2320). The context part is projected from the **merged** `inputs_embeds`, which include the image features (text-model forward L1664 → `project_per_layer_inputs` L1768–1803, combined as `(context + identity) / sqrt(2)`). So merger output reaches the LLM through both the residual stream and the per-layer inputs.
3. **Grids not divisible by k.** ⚠️ **Silent corruption, no error.** The window index is `floor(x/k) + (max_x // k) * floor(y/k)` (L656–658). If the patch-grid width isn't divisible by k, windows wrap into the next row (runtime test on a 4×9 grid with k=3: window 1 mixed column 3 of rows 0–2 with columns 0–2 of rows 3–5). The only guard is `k² · length == padded_len` (L648). The processor avoids this by rounding sides to multiples of `k·16` px, so **any custom resize must keep both patch-grid sides divisible by k.** Every window is divided by k² (L659), which is only right when all k² patches are real.
4. **Exact pixel preprocessing.** Convert to RGB → aspect-preserving bicubic resize (antialias) → rescale by 1/255 (`processor_config.json`) → in the model, `2 * (x − 0.5)`, i.e. to [−1, 1] (L616). No mean/std normalization.
5. **Where to add the residual.** On the pooled tokens **before the `* sqrt(768)` at L687**. Equivalently, replace `Gemma4VisionPooler.forward`, since it already receives `hidden_states` (encoder output), `pixel_position_ids` and `padding_positions`.
   - ⚠️ **The sqrt(768) scale, and any per-token magnitude, is cancelled downstream.** `embed_vision` applies RMSNorm without a learned scale (L2080, L2089), so only each pooled vector's **direction** reaches the LLM. Runtime: embeddings with vs without the scale differ only by bf16 noise (min cosine 0.999987). A merger can change token direction, not token norm.
6. **`transformers` version.** 5.15.0 has `gemma4` and runs E4B end-to-end. Pin `transformers==5.15.0` (the checkpoint was written with 5.5.0.dev0, so earlier 5.x may work, but untested).

## From the Gemma 4 Technical Report (arXiv:2607.02770, HTML version)

**E4B vision results by token budget** (Table 6 at 1120 tokens, Table 12 at 280 tokens; **both in thinking mode**):

| Benchmark | 1120 tokens | 280 tokens | Change | Budget-sensitive? |
|---|---|---|---|---|
| InfographicVQA | 70.0 | 54.8 | **−15.2 pts** | **Yes, strongly** |
| OmniDocBench 1.5 (edit distance, lower is better) | 0.181 | 0.307 | **+70% error** | **Yes, strongly** |
| MMMU-Pro | 52.6 | 51.4 | −1.2 | Barely |
| MATH-Vision | 59.5 | 59.2 | −0.3 | No |
| MedXPertQA MM | 28.7 | 28.7 | 0 | No |

- All Gemma 4 numbers in the report are **thinking mode** (Table 5 caption: "All models are in thinking mode unless explicitly stated"; Table 6 says "(thinking)"). The model-card numbers are the same 1120-token thinking-mode figures. Our non-thinking runs (rule 5) **won't reproduce them**, so the README's "MMMU-Pro ≈ 52.6" harness check needs thinking mode at 1120 tokens, or a different anchor.
- The report doesn't say which InfographicVQA split it used (val vs server-scored test).
- Architecture claims that match the code: 150M encoder is 768 wide, 3072 MLP, 12 heads, 16 layers (Table 10); axial 2D-RoPE with non-causal attention plus 2D absolute position embeddings (§2.1); 5-to-1 local:global attention, KV sharing 18/42, global keys reused as values in all models **except** E2B/E4B (§2, matches `attention_k_eq_v: false`).
- **The vision encoder was kept frozen during pre-training** (§2.2: "As with the vision encoder, we keep weights frozen during pre-training"). So the LLM learned to read a fixed encoder through the 3×3 pool and the projector, the same interface our merger sits on.

## Other findings that affect the plan

- **Rule 6 leak confirmed.** `Gemma4Processor._get_num_multimodal_tokens` (`processing_gemma4.py` L221–222) runs `images_kwargs = Gemma4ProcessorKwargs._defaults.get("images_kwargs", {})` and then `images_kwargs.update(kwargs)`, mutating the **class-level** defaults. Runtime: after one call with `max_soft_tokens=1120`, the defaults went from `{'do_convert_rgb': True}` to `{'do_convert_rgb': True, 'max_soft_tokens': 1120}`. Keep setting `max_soft_tokens` (and `pooling_kernel_size`) explicitly on every call.
- **Arm A needs no custom pooler code.** Setting `model.config.vision_config.pooling_kernel_size = 6` (the same object as `vision_tower.config`, runtime-confirmed) and calling the processor with `max_soft_tokens=140, pooling_kernel_size=6` gives `max_patches = 5040`, the same patch budget as stock-560. Runtime on a 1000×750 synthetic invoice:

  | Setting | Resized px | Patch grid | Image tokens | Answer |
  |---|---|---|---|---|
  | stock-140 | 624×480 | 39×30 | 130 | `24.74` |
  | stock-280 | 912×672 | 57×42 | 266 | `$24.74` |
  | stock-560 | 1296×960 | 81×60 | 540 | `$24.74` |
  | Arm A (6×6 at 560 budget) | 1248×960 | 78×60 | 130 | `24.74` |

  ⚠️ Arm A's resolution differs slightly from stock-560 (96-px vs 48-px rounding). For the fixed-resolution arms, use one custom resize on the 192-px grid (project convention) for every arm, so A/B/CA/Conv/Attn/prune all see identical patches.
- **k=6 pooling is numerically correct.** HF k=6 vs an fp32 6×6 reference from the same encoder output: per-token relative L2 ≤ 2.1e-3, min cosine 0.999998. The max absolute gap (~55) comes from bf16 rounding: `_avg_pool_by_positions` casts back to bf16 (L662) **before** scaling, and ViT outlier channels reach |x| ≈ 3×10⁴ after scaling.
- ⚠️ **Rule 2's example tolerance can't be met in pooled space.** "max abs diff < 1e-3" fails under bf16 at these magnitudes. Proposal (needs sign-off, since it changes a hard-rule example): run the step-0 check in **fp32** and require the trainable residual to be exactly zero at init (zero-init `W_o` or α = 0 makes it bitwise zero), plus per-token relative L2 < 1e-5 vs the fp32 k×k average. Then a bf16 end-to-end check: identical greedy outputs on a small set.
- **The vision tower returns a flat `[N_valid, 768]` tensor** (padding stripped at L2055), not `[B, H, W, 768]`. The merger wrapper must rebuild the grid from `pixel_position_ids` (inside the pooler, before stripping, is the easiest place).
- LLM-side image-token count and vision output must match exactly (`torch_compilable_check`, L2330–2334), so the processor and model `k` must always change together.

## Facts for the in-encoder foveation gate (read in source on 2026-11-16, `transformers` 5.15.0 `models/gemma4/modeling_gemma4.py`; runtime checks in `scripts/45_fovea_gate1.py --mode selftest`)

| Fact | Status | Evidence |
|---|---|---|
| The learned absolute x / y position tables are added ONCE, in the patch embedder, before layer 0 (integer lookup, positions clamped at 0, padding zeroed) | ✅ | `Gemma4VisionPatchEmbedder._position_embeddings` L590–610, `forward` L612–621 |
| The encoder computes the 2-D RoPE tables once from `pixel_position_ids` and passes the same `(cos, sin)` and positions to every layer | ✅ | `Gemma4VisionEncoder.forward` L1050 (`self.rotary_emb(hidden_states, pixel_position_ids)`), loop L1053–1060 |
| RoPE accepts non-integer positions: each axis's positions are cast to float and multiplied by `inv_freq` | ✅ | `Gemma4VisionRotaryEmbedding.forward` L760–768 (`dim_position_ids[:, None, :].float()`, `freqs = inv_freq @ positions`); `rope_type` is "default", so `dynamic_rope_update` does nothing (`modeling_rope_utils.py`, wrapper only acts for dynamic / longrope) |
| `apply_multidimensional_rope` uses `position_ids` only for its last dimension (number of axes, 2): head_dim 64 split into an x half and a y half | ✅ | L880–905 |
| Vision attention is non-causal, `scaling = 1.0` (q_norm / k_norm RMSNorm instead), v_norm without scale | ✅ | `Gemma4VisionAttention` L918–928, L943–955 |
| Mask = `create_bidirectional_mask` over valid tokens; with no padding every token attends to every token, so a sequence's order matters only through bf16 summation order | ✅ | L1042–1046 |
| `Gemma4VisionModel.forward` = patch embedder → encoder → pooler → strip padding (→ standardize, off for E4B); nothing else between encoder and pooler | ✅ | L2035–2060 |
| Consequence for foveation: a merge after layer L ≥ 1 needs only (a) the merged hidden states and (b) new positions for the merged tokens, with RoPE recomputed for the mixed sequence (`src/merger/fovea.py::Fovea._run`); a merge at L = 0 also averages the absolute position embeddings | ✅ (source) | as above |
| Patch-grid alignment to 6: calling the processor with `max_soft_tokens=280, pooling_kernel_size=6` gives `max_patches = 280 · 36 = 10,080` (= Stock-1120's 1120 · 9) and rounds both sides down to multiples of 96 px instead of 48 | ✅ | `image_processing_gemma4.py` `get_aspect_ratio_preserving_size` L33–80 (`side_mult = pooling_kernel_size * patch_size`, L51), `_preprocess` L220 (`max_patches = max_soft_tokens * pooling_kernel_size**2`) |

## Do prompt tokens need layers 24–41? (read 2026-11-17, `transformers` 5.15.0, `models/gemma4/modeling_gemma4.py` unless noted; runtime check `scripts/54_prefill_zoom.py --mode selftest`)

| Fact | Status | Evidence |
|---|---|---|
| Layers ≥ `num_hidden_layers − num_kv_shared_layers` (= 24 for E4B) are KV-shared; the last non-shared layer of each attention type (sliding 22, full 23) is marked `store_full_length_kv` | ✅ | `Gemma4TextAttention.__init__` L1186–1191 |
| Shared layers have no `k_proj` / `v_proj` / `k_norm` / `v_norm` | ✅ | L1198–1212 (and the load-time ignore list L1619–1625) |
| A shared layer takes its keys/values from `shared_kv_states[layer_type]` ALWAYS, also when a cache is passed (comment: sliding caches forget states past the window) | ✅ | `forward` L1237–1244 |
| Only non-shared layers write to the cache; layers 22/23 publish the keys/values returned by the cache update (cached + new positions) into `shared_kv_states` | ✅ | L1256–1259 |
| A decoder layer is per-position except for its attention, whose query side is the only use of the position's own hidden state; the per-layer (PLE) input is computed once from the input embeddings before the layer loop, not from layer outputs | ✅ | `Gemma4TextDecoderLayer.forward` L1388–1445; `Gemma4TextModel.forward` L1661–1664 (PLE), L1699–1714 (loop, one `shared_kv_states` dict for all layers), L1716 (final norm, per position) |
| Logits are computed only for the kept positions | ✅ | `Gemma4ForConditionalGeneration.forward` L2583–2586 (`logits_to_keep`) |
| **Consequence: the outputs of layers 24–41 at prompt positions are read by nothing except that same position's next layer and its own logits.** Later tokens (in the same forward or in later decode steps) see prompt tokens only through layers 0–23 (their own layers 0–23 K/V and the layer-22/23 K/V shared upward). So a prompt can be prefilled through layers 0–23 only; only the position whose output is read needs 24–41 (24–29 for the layer-29 read-out) | ✅ source; ✅ runtime | selftest 2026-11-17 (commit `e230cdf`, RTX PRO 4500 Server Edition): zeroing every non-last position at the output of layers 24–41 leaves the last logits **bitwise identical on 120 of 120 checks** (60 pages × 2 budgets, max |Δ| 0.0) |
| Chunked continuation of a cache is valid past the sliding window: `DynamicSlidingWindowLayer.update` returns cached (≤ 511) + new states and keeps the last 511; `get_mask_sizes` offsets the mask accordingly; `get_seq_length` is the cumulative length (used for position ids, L2383–2386) | ✅ | `cache_utils.py` L229–277 |
| A 2-D `attention_mask` shorter than past + current length is right-padded with **zeros** (masked), not ones | ✅ source; ✅ runtime | `masking_utils.py` `prepare_padding_mask` L205–214, `padding_mask_function` L168–177 (comment: the mask must cover all kv positions). Runtime: passing a suffix-length all-ones mask on top of a filled cache (what F25's `_kv` variant did) keeps the first token on only 7 of 120 checks (median |Δ logit| 32.5). Pass no mask (single un-padded sequence) or a full-length one. |

## What follows the last ViT layer (read 2026-11-17, `transformers` 5.15.0 `models/gemma4/modeling_gemma4.py`, laptop copy sha256 `a0a5aaae…db2c`; the pod's copy is fingerprinted by `scripts/56_encoder_exit.py --mode selftest`)

| Fact | Status | Evidence |
|---|---|---|
| `Gemma4VisionEncoder` holds only `rotary_emb` and `layers` (no final norm module); `forward` = bidirectional mask → 2-D RoPE → layer loop → `return BaseModelOutputWithPast(last_hidden_state=hidden_states)` with nothing between the loop and the return | ✅ source | `__init__` L1022–1029, loop L1053–1060, return L1062 |
| Each encoder layer ends with its own `post_feedforward_layernorm` inside the residual branch (`residual + norm(mlp(...))`), so the stream leaving layer 16 is un-normalised, like every other layer's output | ✅ source | `Gemma4VisionEncoderLayer.forward` L991–1018 |
| `Gemma4VisionModel.forward`: patch embedder → encoder (L2040) → pooler (L2047: `masked_fill` of padding L677, 3×3 average by position, `× sqrt(768)` in fp32 L687) → strip padding (L2055) → `standardize` (L2059; **off** for E4B) → cast (L2061) → return (L2063); then `get_image_features` applies `embed_vision` (scale-free RMSNorm → Linear 768→2560, L2209) | ✅ source | L2022–2063, L624–688, L2193–2216 |
| **Consequence for the encoder-exit test:** "layer-k output fed into whatever follows layer 16" = h[k] straight into the pooler; the adapter's target is the raw layer-16 output (no final norm to apply) | ✅ source | as above |

## Thinking mode: how it is switched on and parsed (read 2026-11-17 for P0; hub repo `google/gemma-4-E4B-it` revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, `chat_template.jinja` sha256 `0a2c8073…c5b5`, `tokenizer_config.json` sha256 `9f4fec4b…2633`; `transformers` 5.15.0)

| Fact | Status | Evidence |
|---|---|---|
| Thinking is switched on by the chat-template variable `enable_thinking` (default false). When true, the template opens a leading system turn and writes `<\|think\|>` at its very top: `<bos><\|turn>system\n<\|think\|>\n<turn\|>\n<\|turn>user\n…<turn\|>\n<\|turn>model\n`. Without it (and without a system message or tools) there is no system turn. This matches the report's Table 11 description (as quoted in the coordinator's brief; not re-read here) | ✅ source; ✅ rendered | `chat_template.jinja` L186 (`enable_thinking \| default(false)`), L190–196 (system turn + `'<\|think\|>\n'`), L215 (`'<turn\|>\n'` closes it); rendered by `tokenizer.apply_chat_template(..., enable_thinking=True)` on the laptop (tokenizer only) |
| The generation prompt is `<\|turn>model\n` in both modes; the template does not pre-open a thought channel (only after a tool response with thinking on) | ✅ source | L380–385 |
| The model's thinking output is `<\|channel>thought\n … <channel\|>` followed by the answer and `<turn\|>`; ids `<\|channel>` 100, `<channel\|>` 101, `<\|think\|>` 98, `<turn\|>` 106, `<eos>` 1; generation EOS ids [1, 106, 50] (`50` = `<\|tool_response>`) | ✅ config | `tokenizer_config.json` (`soc_token`, `eoc_token`, `think_token`, `response_template.fields.thinking` open `<\|channel>thought\n` close `<channel\|>`); `generation_config.json` `eos_token_id` |
| The template's own parser is `tokenizer.parse_response(text, prefix=prompt)` driven by `response_template` (fields `thinking`, `content`, `tool_calls`); on `<\|channel>thought\nX<channel\|>42<turn\|>` it returns `{thinking: "X", content: "42"}`; on an unclosed thought channel it returns no `content` | ✅ source; ✅ run on strings | `transformers/tokenization_utils_base.py` L3337–3419 (`parse_response`, requires `prefix`); `utils/chat_parsing.py`; laptop string test 2026-11-17 |
| Decoding a thinking output with `skip_special_tokens=True` (our non-thinking answer extraction) would keep the channel text (`"thought\nX42"`), so thinking rows must be parsed with `parse_response`, not the old decode | ✅ run on strings | laptop string test 2026-11-17 |
| Left-padded batched `generate` is position-correct: when `position_ids` is not given, `generate` builds them from the attention mask (`cumsum − 1`, padding set to 0) and extends them per step | ✅ source | `generation/utils.py` L751–773 (`_prepare_position_ids_for_generation`), L2564–2567, L975–985 |
| Every image is padded to `max_soft_tokens · 9` patches (position −1) at any batch size, so batching images does not change an image's vision-tower input; `get_image_features` splits the pooled output per image by its non-padding count | ✅ source | `modeling_gemma4.py` L2193–2216 |

## Gemma 4 E2B: layers and cross-layer KV sharing (read 2026-11-17 for P4; hub repo `google/gemma-4-E2B-it` revision `4adf15748de9e1a0097b6274cee9c15836c41c37`, `config.json` sha256 `1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330`; `transformers` 5.15.0 `models/gemma4/modeling_gemma4.py`, laptop copy sha256 `a0a5aaae…db2c`, the same file as the E4B rows above; runtime check `scripts/72_paper_p4.py --mode selftest`)

| Fact | Status | Evidence |
|---|---|---|
| Text model: 35 decoder layers (`num_hidden_layers` 35), `num_kv_shared_layers` 20, hidden 1536, 8 query heads, 1 KV head, head_dim 256 (sliding) / `global_head_dim` 512 (full), sliding window 512, `use_double_wide_mlp` true | ✅ config | `config.json` text_config L69–70, L72, L118–120, L134, L139 |
| Layer types: full attention at 4, 9, 14, 19, 24, 29, 34 (every 5th, last layer full); all others sliding. (E4B: 42 layers, 18 shared, full at 5, 11, 17, 23, 29, 35, 41) | ✅ config | `config.json` text_config `layer_types` L76–111 |
| First KV-shared layer = `num_hidden_layers − num_kv_shared_layers` = **15**; layers 15–34 are shared (no `k_proj`/`v_proj`/`k_norm`/`v_norm`) and read `shared_kv_states[layer_type]` always, also with a cache | ✅ source | `Gemma4TextAttention.__init__` L1186–1187, L1199–1212; `forward` L1240–1244 (same code path as E4B) |
| The layers that publish the shared K/V are the last non-shared layer of each type: **13** (sliding) and **14** (full) | ✅ source (rule) + config | `store_full_length_kv` L1188–1191 applied to `layer_types[:15]` |
| `use_double_wide_mlp` doubles the MLP width in the shared layers only; the MLP is per-position, so it does not create any cross-position dependency | ✅ source | `Gemma4TextMLP.__init__` L1065–1073, `forward` L1079–1080 |
| **Band layer by the P4 rule (first full-attention layer inside the sharing region) = 19.** The same rule gives 29 on E4B (asserted in `scripts/72`) | ✅ config + source | as above |
| Vision tower, processor config and chat template: vision hidden 768, 16 layers, patch 16, `pooling_kernel_size` 3 (as E4B); `processor_config.json` and `chat_template.jinja` byte-identical to E4B's (sha256 `32bdf45d…`, `0a2c8073…c5b5`) | ✅ config | `config.json` vision_config L157, L172, L177; file hashes |
| **Runtime self-test on E2B** (commit `9ec524c`, RTX PRO 4500 Blackwell): zeroing every non-last position at the outputs of layers 15–34 leaves the last logits **bitwise identical on 120 / 120 checks** (60 pages × 2 budgets, stock prompt and full c1 sequence, max \|Δ\| 0.0); step-1 band = two-pass band 120 / 120 | ✅ runtime | `outputs/results/paper_p4/selftest_a/selftest_summary.json` |
| SDPA last-row defect with ONE KV head: transformers' `repeat_kv` (`integrations/sdpa_attention.py` L15–24, `expand` + `reshape`) returns K/V with a stride-0 head dim when `num_key_value_heads` = 1, and SDPA is called with an explicit mask whenever `use_gqa_in_sdpa` is false (L27–37, L97–100: mask present or head_dim > 256). On torch 2.8.0+cu128 / RTX PRO 4500 Blackwell the last query row is then wrong for every query length ≡ 1 (mod 32); contiguous K/V fix it; never seen with 2 KV heads (E4B). Affects E2B sliding-layer prefills > 512 tokens and multi-token cache continuations | ✅ source + runtime | diagnostics `outputs/results/paper_p4/pre_sdpa_fix/diagnostics/dbg5.log`, `dbg4.log`; fix in `scripts/72_paper_p4.py` (decisions.md 2026-11-17 19:30 UTC) |
