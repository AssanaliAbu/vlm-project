"""Prefill shortcuts that Gemma 4's shared keys/values allow (frozen model, no weights changed).

Facts used, verified in transformers 5.15.0 `models/gemma4/modeling_gemma4.py` and recorded in
notes/gemma4_internals.md (2026-11-13):
  - layers >= num_hidden_layers - num_kv_shared_layers (E4B: 42 - 18 = 24) have no k/v
    projections; they attend over the keys/values of the last non-shared layer of their type
    (sliding: layer 22, full attention: layer 23), handed down in `shared_kv_states`
    (Gemma4TextAttention.forward, L1240-1259);
  - so in layers 24..41 a position's output depends on its own hidden state and on those shared
    keys/values only. Other positions' hidden states above layer 23 are never read.
Consequences:
  1. the first generated token needs layers 24..41 on the LAST position only (`FastPrefill`);
  2. the attention of the last position at layer 29 (a shared, full-attention layer) needs the
     context through 24 layers and the last position through 6 more (`FastPrefill(stop_after=29)`
     plus `Readout`);
  3. a cache of layers 0..23 for a prompt prefix is all a later pass needs (`crop_cache`).
The same shortcuts apply to the stock model, so latency comparisons must give them to both sides.
"""

import contextlib

import torch
from transformers.models.gemma4 import modeling_gemma4 as G


class _Last(torch.nn.Module):
    """Runs a decoder layer on the last position only (same call signature as the layer)."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(
        self,
        hidden_states,
        per_layer_input=None,
        shared_kv_states=None,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        **kw,
    ):
        cos, sin = position_embeddings
        return self.layer(
            hidden_states[:, -1:],
            None if per_layer_input is None else per_layer_input[:, -1:],
            shared_kv_states=shared_kv_states,
            position_embeddings=(cos[:, -1:], sin[:, -1:]),
            attention_mask=None if attention_mask is None else attention_mask[..., -1:, :],
            position_ids=None if position_ids is None else position_ids[:, -1:],
            past_key_values=past_key_values,
            **kw,
        )


class _Skip(torch.nn.Module):
    """Identity stand-in for a skipped decoder layer."""

    def forward(self, hidden_states, *args, **kw):
        return hidden_states


class FastPrefill:
    """`with fast():` the KV-shared layers run on the last position only;
    `with fast(stop_after=29):` layers after 29 are skipped as well (attention read-out pass).
    The language model then returns hidden states for one position: [B, 1, D]."""

    def __init__(self, lm: torch.nn.Module) -> None:
        cfg = lm.config
        self.lm, self.n = lm, len(lm.layers)
        self.first = cfg.num_hidden_layers - getattr(cfg, "num_kv_shared_layers", 0)
        assert 0 < self.first < self.n, f"no KV-shared layers (first shared = {self.first} of {self.n})"
        self.orig = list(lm.layers)
        assert all(self.orig[i].self_attn.is_kv_shared_layer == (i >= self.first) for i in range(self.n))
        self.last = {i: _Last(self.orig[i]) for i in range(self.first, self.n)}
        self.skip = _Skip()

    @contextlib.contextmanager
    def __call__(self, stop_after: int | None = None):
        assert stop_after is None or self.first - 1 <= stop_after < self.n
        try:
            for i in range(self.first, self.n):
                self.lm.layers[i] = self.skip if (stop_after is not None and i > stop_after) else self.last[i]
            yield self
        finally:
            for i in range(self.first, self.n):
                self.lm.layers[i] = self.orig[i]


class Readout:
    """Attention of the LAST position over all keys at one KV-shared full-attention layer,
    recomputed in a forward hook from the layer's own query projection and the shared keys.
    No eager attention is needed. Set `.on = True` around the pass; result in `.att`
    ([B, heads, K] float32, rows sum to 1). Valid when the last position may see every key
    (causal mask, no padding), which holds for a single un-padded prompt."""

    def __init__(self, lm: torch.nn.Module, layer: int) -> None:
        self.mod = lm.layers[layer].self_attn
        assert self.mod.is_kv_shared_layer and not self.mod.is_sliding, (
            f"layer {layer} is not a shared full-attention layer"
        )
        self.on, self.att = False, None
        self.mod.register_forward_hook(self._hook, with_kwargs=True)

    def _hook(self, mod, args, kwargs, output):
        if not self.on:
            return
        h = kwargs["hidden_states"][:, -1:]
        cos, sin = kwargs["position_embeddings"]
        q = mod.q_norm(mod.q_proj(h).view(h.shape[0], 1, -1, mod.head_dim))
        q = G.apply_rotary_pos_emb(q, cos[:, -1:], sin[:, -1:], unsqueeze_dim=2).transpose(1, 2)  # [B, heads, 1, d]
        k = kwargs["shared_kv_states"][mod.layer_type][0].to(q.device)  # [B, kv heads, K, d]
        w = torch.matmul(q, G.repeat_kv(k, mod.num_key_value_groups).transpose(2, 3)) * mod.scaling
        self.att = torch.softmax(w.float(), dim=-1)[:, :, 0]


def crop_cache(cache, n_remove: int):
    """Drop the last `n_remove` positions from every filled cache layer (the shared layers never
    fill theirs, and `Cache.crop` would fail on them). Only valid below the sliding window."""
    if n_remove > 0:
        for layer in cache.layers:
            if getattr(layer, "keys", None) is not None:
                layer.crop(-n_remove)
    return cache
