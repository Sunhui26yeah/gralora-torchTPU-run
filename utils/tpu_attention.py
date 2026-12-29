"""Attention for the TPU with the numerics of FlashAttention 2, which the original training run uses on the GPU.

transformers' `eager` attention is the fallback without flash-attn, but it differs from FlashAttention in two ways:

1. Padding. FlashAttention removes padding tokens and returns zeros at their positions. `eager` lets a padding position
   attend to masked positions only, which gives the average of all values. With left padding this matters, because the
   loss of the first real token is computed from the last padding position.
2. Precision. FlashAttention keeps the attention scores in fp32, `eager` rounds them to bf16 before the softmax.
"""
import math

import torch
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv


def _forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, output_attentions=False,
             use_cache=False, cache_position=None):
    assert past_key_value is None and attention_mask is not None and self.attention_dropout == 0
    batch, length, _ = hidden_states.shape
    q, k, v = (
        proj(hidden_states).view(batch, length, -1, self.head_dim).transpose(1, 2)
        for proj in (self.q_proj, self.k_proj, self.v_proj)
    )
    cos, sin = self.rotary_emb(v, seq_len=length)
    q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)
    k, v = repeat_kv(k, self.num_key_value_groups), repeat_kv(v, self.num_key_value_groups)

    scores = torch.matmul(q.float(), k.float().transpose(2, 3)) / math.sqrt(self.head_dim)
    scores = scores + attention_mask.float()
    out = torch.matmul(torch.softmax(scores, dim=-1), v.float())
    # A token that may not attend to itself is padding
    is_token = attention_mask.diagonal(dim1=-2, dim2=-1) == 0
    out = (out * is_token[..., None]).to(v.dtype)
    return self.o_proj(out.transpose(1, 2).reshape(batch, length, -1)), None, None


def use_flash_attention_numerics(causal_lm):
    for layer in causal_lm.model.layers:
        layer.self_attn.forward = _forward.__get__(layer.self_attn)
