"""First-look features for a trained row selector on frozen Gemma 4 (no weights changed).

`LookFeatures` hooks the language model and, while `.on` is True, records for the LAST prompt
position of a pass:
  - `.att[l]`: its attention over all keys at full-attention layer l, per head ([B, heads, K],
    float32, rows sum to 1). Supported layers: 23 (the layer whose keys/values are shared) and the
    KV-shared full-attention layers 29, 35, 41, which all attend over the layer-23 keys
    (notes/gemma4_internals.md, item 1; same computation as merger.prefill.Readout);
  - `.hid[l]`: its hidden state after layer l ([B, D]).
Works with the normal forward and with merger.prefill.FastPrefill. Build it while `lm.layers`
holds the original layers.
"""
import functools

import torch
from transformers.models.gemma4 import modeling_gemma4 as G


def last_position_attention(mod, kwargs):
    """Attention of the last position at a full-attention layer, from its query projection and
    the keys in `shared_kv_states` (valid when that position may see every key)."""
    h = kwargs["hidden_states"][:, -1:]
    cos, sin = kwargs["position_embeddings"]
    q = mod.q_norm(mod.q_proj(h).view(h.shape[0], 1, -1, mod.head_dim))
    q = G.apply_rotary_pos_emb(q, cos[:, -1:], sin[:, -1:], unsqueeze_dim=2).transpose(1, 2)
    k = kwargs["shared_kv_states"][mod.layer_type][0].to(q.device)
    w = torch.matmul(q, G.repeat_kv(k, mod.num_key_value_groups).transpose(2, 3)) * mod.scaling
    return torch.softmax(w.float(), dim=-1)[:, :, 0]


class LookFeatures:
    def __init__(self, lm, att_layers=(23, 29, 35, 41), hid_layers=(29, 41)):
        self.on, self.att, self.hid = False, {}, {}
        self.att_layers, self.hid_layers = tuple(att_layers), tuple(hid_layers)
        for l in self.att_layers:
            m = lm.layers[l].self_attn
            assert not m.is_sliding and (m.is_kv_shared_layer or m.store_full_length_kv), \
                f"layer {l} does not attend over the shared full-attention keys"
            m.register_forward_hook(functools.partial(self._att_hook, l), with_kwargs=True)
        for l in self.hid_layers:
            lm.layers[l].register_forward_hook(functools.partial(self._hid_hook, l))

    def _att_hook(self, l, mod, args, kwargs, output):
        if self.on:
            self.att[l] = last_position_attention(mod, kwargs)

    def _hid_hook(self, l, mod, args, output):
        if self.on:
            self.hid[l] = (output[0] if isinstance(output, tuple) else output)[:, -1].float()
