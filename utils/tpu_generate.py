"""Beam search on the TPU with fixed tensor shapes.

`generate()` runs unchanged on the CPU (beam bookkeeping and scores in fp32, as on the GPU). Only the model call goes to
the TPU: `TPUGenerationProxy.forward` pads the prompt on the left to a multiple of 64 and keeps a key/value cache of
fixed length, so one prefill and one decode graph per prompt bucket are compiled, instead of one graph per token.
"""
import torch
from transformers import PreTrainedModel
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast

BUCKET = 64
MAX_NEW_TOKENS = 32


class _FixedCache(Cache):
    """Key/value tensors of fixed length, written at `cache_position`."""

    def __init__(self, keys, values):
        super().__init__()
        self.keys, self.values = list(keys), list(values)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        pos = cache_kwargs["cache_position"]
        self.keys[layer_idx] = self.keys[layer_idx].index_copy(2, pos, key_states)
        self.values[layer_idx] = self.values[layer_idx].index_copy(2, pos, value_states)
        return self.keys[layer_idx], self.values[layer_idx]

    def get_seq_length(self, layer_idx=0):
        return 0

    def get_usable_length(self, new_seq_length, layer_idx=0):
        return self.keys[0].shape[2] - new_seq_length

    def get_max_length(self):
        return self.keys[0].shape[2]


class _ProxyCache:
    """What `generate()` sees as past_key_values: the TPU tensors and the beam order to apply before the next step."""

    def __init__(self, keys, values, valid, pad, length):
        self.keys, self.values, self.valid, self.pad, self.length = keys, values, valid, pad, length
        self.beam_idx = torch.arange(valid.shape[0])

    def reorder_cache(self, beam_idx):
        self.beam_idx = beam_idx.cpu()


class TPUGenerationProxy(PreTrainedModel):
    main_input_name = "input_ids"
    _supports_cache_class = False

    def __init__(self, model, causal_lm):
        super().__init__(causal_lm.config)
        self.generation_config = causal_lm.generation_config
        self._anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)  # makes self.device the CPU
        self.__dict__["causal_lm"] = causal_lm
        self.__dict__["peft_model"] = model
        # The mask is built in _step; the original function reads tensor values, which breaks the graph
        causal_lm.model._update_causal_mask = lambda attention_mask, *args, **kwargs: attention_mask
        self.__dict__["_compiled"] = torch.compile(self._step, backend="tpu", dynamic=False)

    def _step(self, tokens, valid, pos, position_ids, beam_idx, keys, values):
        lm = self.causal_lm
        cache = _FixedCache([k.index_select(0, beam_idx) for k in keys], [v.index_select(0, beam_idx) for v in values])
        visible = valid[:, None, None, :] & (torch.arange(valid.shape[1], device=pos.device)[None] <= pos[:, None])[None, None]
        mask = torch.zeros_like(visible, dtype=lm.dtype).masked_fill(~visible, torch.finfo(lm.dtype).min)
        hidden = lm.model(
            input_ids=tokens, attention_mask=mask, position_ids=position_ids, past_key_values=cache,
            use_cache=True, cache_position=pos,
        )[0]
        return lm.lm_head(hidden[:, -1:]).float(), cache.keys, cache.values

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        return {"input_ids": input_ids, "attention_mask": attention_mask, "past_key_values": past_key_values}

    @torch.no_grad()
    def forward(self, input_ids, attention_mask=None, past_key_values=None, **kwargs):
        batch, length = input_ids.shape
        cfg, dev = self.config, torch.device("tpu")
        if past_key_values is None:
            bucket = -(-length // BUCKET) * BUCKET
            pad = bucket - length
            total = bucket + MAX_NEW_TOKENS
            valid = torch.zeros(batch, total, dtype=torch.bool)
            valid[:, pad:bucket] = attention_mask.bool()
            shape = (batch, cfg.num_key_value_heads, total, cfg.hidden_size // cfg.num_attention_heads)
            zeros = [torch.zeros(shape, dtype=self.causal_lm.dtype, device=dev) for _ in range(cfg.num_hidden_layers)]
            cache = _ProxyCache(zeros, zeros, valid, pad, 0)
            tokens = torch.nn.functional.pad(input_ids, (pad, 0), value=cfg.eos_token_id)
            pos = torch.arange(bucket)
        else:
            cache = past_key_values
            pos = torch.tensor([cache.pad + length - 1])
            cache.valid = cache.valid.index_select(0, cache.beam_idx).clone()
            cache.valid[:, pos] = True
            tokens = input_ids[:, -1:]
        position_ids = (cache.valid.long().cumsum(-1) - 1).clamp(min=0)[:, pos]
        logits, cache.keys, cache.values = self._compiled(
            tokens.to(dev), cache.valid.to(dev), pos.to(dev), position_ids.to(dev), cache.beam_idx.to(dev),
            cache.keys, cache.values,
        )
        cache.beam_idx = torch.arange(batch)
        return CausalLMOutputWithPast(logits=logits.cpu(), past_key_values=cache)
