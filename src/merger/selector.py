"""First-look features for a trained row selector on frozen Gemma 4 (no weights changed).

`LookFeatures` hooks the language model and, while `.on` is True, records for the LAST prompt
position of a pass:
  - `.att[l]`: its attention over all keys at full-attention layer l, per head ([B, heads, K],
    float32, rows sum to 1). Supported layers: 23 (the layer whose keys/values are shared) and the
    KV-shared full-attention layers 29, 35, 41, which all attend over the layer-23 keys
    (notes/gemma4_internals.md, item 1; same computation as merger.prefill.Readout);
  - `.hid[l]`: its hidden state after layer l ([B, D]);
and, for the positions in `.qpos` (set by the caller, e.g. the question's tokens):
  - `.qatt[l]`: their attention over all keys at the non-shared full-attention layers l (17, 23),
    mean over heads ([B, P, K]). Reading the question's content words instead of the answer
    position follows HiDe (arXiv 2510.00054). These layers run on every position anyway, so the
    maps cost one small extra product in the first pass.
Works with the normal forward and with merger.prefill.FastPrefill. Build it while `lm.layers`
holds the original layers.
"""

import functools

import torch
from transformers.models.gemma4 import modeling_gemma4 as G


def last_position_attention(mod: torch.nn.Module, kwargs: dict) -> torch.Tensor:
    """Attention of the last position at a full-attention layer, from its query projection and
    the keys in `shared_kv_states` (valid when that position may see every key)."""
    h = kwargs["hidden_states"][:, -1:]
    cos, sin = kwargs["position_embeddings"]
    q = mod.q_norm(mod.q_proj(h).view(h.shape[0], 1, -1, mod.head_dim))
    q = G.apply_rotary_pos_emb(q, cos[:, -1:], sin[:, -1:], unsqueeze_dim=2).transpose(1, 2)
    k = kwargs["shared_kv_states"][mod.layer_type][0].to(q.device)
    w = torch.matmul(q, G.repeat_kv(k, mod.num_key_value_groups).transpose(2, 3)) * mod.scaling
    return torch.softmax(w.float(), dim=-1)[:, :, 0]


def positions_attention(mod: torch.nn.Module, kwargs: dict, pos: torch.Tensor) -> torch.Tensor:
    """Attention of the query positions `pos` (LongTensor [P]) over all keys at a NON-shared
    full-attention layer, recomputed from the layer's own projections with a causal mask.
    Returns [B, heads, P, K] float32. Needs a pass without a cache and without padding."""
    h = kwargs["hidden_states"]
    cos, sin = kwargs["position_embeddings"]
    B, T = h.shape[:2]
    rot = lambda x, idx: G.apply_rotary_pos_emb(x, cos[:, idx], sin[:, idx], unsqueeze_dim=2).transpose(1, 2)
    q = rot(mod.q_norm(mod.q_proj(h[:, pos]).view(B, pos.numel(), -1, mod.head_dim)), pos)
    k = rot(mod.k_norm(mod.k_proj(h).view(B, T, -1, mod.head_dim)), slice(None))
    w = torch.matmul(q, G.repeat_kv(k, mod.num_key_value_groups).transpose(2, 3)).float() * mod.scaling
    future = torch.arange(T, device=h.device)[None, :] > pos[:, None]
    return torch.softmax(w.masked_fill(future, float("-inf")), dim=-1)


class LookFeatures:
    """Forward hooks on the language model `lm` that record first-look features (module docstring)."""

    def __init__(
        self,
        lm: torch.nn.Module,
        att_layers: tuple[int, ...] = (23, 29, 35, 41),
        hid_layers: tuple[int, ...] = (29, 41),
        q_layers: tuple[int, ...] = (17, 23),
    ) -> None:
        self.on, self.att, self.hid, self.qatt, self.qpos = False, {}, {}, {}, None
        self.att_layers, self.hid_layers, self.q_layers = tuple(att_layers), tuple(hid_layers), tuple(q_layers)
        for l in self.q_layers:
            m = lm.layers[l].self_attn
            assert not m.is_sliding and not m.is_kv_shared_layer, f"layer {l} is not a non-shared full-attention layer"
            m.register_forward_hook(functools.partial(self._q_hook, l), with_kwargs=True)
        for l in self.att_layers:
            m = lm.layers[l].self_attn
            assert not m.is_sliding and (m.is_kv_shared_layer or m.store_full_length_kv), (
                f"layer {l} does not attend over the shared full-attention keys"
            )
            m.register_forward_hook(functools.partial(self._att_hook, l), with_kwargs=True)
        for l in self.hid_layers:
            lm.layers[l].register_forward_hook(functools.partial(self._hid_hook, l))

    def _att_hook(self, l, mod, args, kwargs, output):
        if self.on:
            self.att[l] = last_position_attention(mod, kwargs)

    def _q_hook(self, l, mod, args, kwargs, output):
        if self.on and self.qpos is not None and self.qpos.numel():
            self.qatt[l] = positions_attention(mod, kwargs, self.qpos).mean(1)

    def _hid_hook(self, l, mod, args, output):
        if self.on:
            self.hid[l] = (output[0] if isinstance(output, tuple) else output)[:, -1].float()
