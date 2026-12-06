"""Qwen4 text-only, short-context eager serving on the V0 Ascend pipeline."""

import os

import torch
from torch import nn

from vllm.distributed import get_pp_group
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.sampler import Sampler
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid, SupportsPP
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.sequence import IntermediateTensors

from .qwen4_text import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRotaryEmbedding,
)


class TextCache:
    def __init__(self):
        self.conv = {}
        self.recurrent = {}
        self.attention = {}

    def get_conv_state(self, layer, state_idx):
        return self.conv.get((layer, state_idx))

    def update_conv_state(self, states, layer, state_idx, conv_kernel_size):
        key = (layer, state_idx)
        previous = self.conv.get(key)
        history = states if previous is None else torch.cat((previous, states), dim=-1)
        if history.shape[-1] < conv_kernel_size:
            storage = torch.nn.functional.pad(history, (conv_kernel_size - history.shape[-1], 0))
        else:
            storage = history[..., -conv_kernel_size:].contiguous()
        self.conv[key] = storage
        return history

    def increase_count(self, layer, state_idx):
        pass

    def is_recording_past(self, layer):
        return False

    def get_recurrent_states_to_keep(self, layer):
        return 0

    def get_recurrent_state(self, layer, state_idx):
        return self.recurrent.get(layer)

    def update_recurrent_state(self, states, layer):
        self.recurrent[layer] = states

    def update(self, keys, values, layer, **kwargs):
        previous = self.attention.get(layer)
        if previous is not None:
            keys = torch.cat((previous[0], keys), dim=-2)
            values = torch.cat((previous[1], values), dim=-2)
        self.attention[layer] = (keys, values)
        return keys, values


class AscendQwen4(nn.Module, HasInnerState, IsHybrid, SupportsPP):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        torch.npu.set_compile_mode(jit_compile=False)
        self.config = config = vllm_config.model_config.hf_config.get_text_config()
        self.group = get_pp_group()
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or self.group.world_size != 4:
            raise ValueError("This Qwen4 adapter requires PP=4 and TP=1")
        if vllm_config.model_config.max_model_len > config.indexer_budget:
            raise ValueError("Qwen4 short-context eager serving requires max_model_len <= indexer_budget")
        self.hidden_size = config.hidden_size * config.hc_count
        lo, hi = get_pp_indices(config.num_hidden_layers, self.group.rank_in_group,
                                self.group.world_size)
        self.model = nn.Module()
        self.model.language_model = lm = nn.Module()
        lm.layers = nn.ModuleDict({str(i): Qwen4MoeTextDecoderLayer(config, i)
                                   for i in range(lo, hi)})
        if self.group.is_first_rank:
            lm.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        if self.group.is_last_rank:
            lm.hyper_connection_mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
            self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
            self.logits_processor = LogitsProcessor(config.vocab_size)
            self.sampler = Sampler()
        self.rotary = Qwen4MoeTextRotaryEmbedding(config)
        self.caches = {}
        self.trace_prefills = int(os.getenv("QWEN4_TRACE_PREFILL", "0"))
        self.trace_this_forward = False
        self.previous_trace = {}

    def make_empty_intermediate_tensors(self, batch_size, dtype, device):
        return IntermediateTensors({"hidden_states": torch.empty(
            batch_size, self.hidden_size, dtype=dtype, device=device)})

    def load_weights(self, weights):
        lm = self.model.language_model
        tables = {f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding.":
                  layer.ple.ple_embedding.ngram_embedding
                  for i, layer in lm.layers.items() if layer.ple is not None}

        metadata = {}
        for i, layer in lm.layers.items():
            if layer.ple is None:
                continue
            embedding = layer.ple.ple_embedding
            prefix = f"model.language_model.layers.{i}.ple.ple_embedding."
            for field in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
                metadata[prefix + field] = (embedding, field)

        def main_weights():
            for name, tensor in weights:
                if name in metadata:
                    embedding, field = metadata[name]
                    setattr(embedding, field, tensor.cpu())
                    continue
                for prefix, table in tables.items():
                    if name.startswith(prefix):
                        part = name.removeprefix(prefix).removeprefix("shard_").removesuffix(".weight")
                        table.add_shard(int(part), tensor)
                        break
                else:
                    yield name, tensor

        loaded = AutoWeightsLoader(
            self,
            skip_prefixes=[
                "model.visual.", "mtp.",
                *([] if self.group.is_first_rank else ["model.language_model.embed_tokens."]),
                *([] if self.group.is_last_rank else ["model.language_model.hyper_connection_mixer.", "lm_head."]),
                *(f"model.language_model.layers.{i}."
                  for i in range(self.config.num_hidden_layers) if str(i) not in lm.layers),
            ],
            skip_substrs=[".self_attn.indexer."],
        ).load_weights(main_weights())
        for table in tables.values():
            if len(table.shards) != table.parts:
                raise ValueError(f"Loaded {len(table.shards)} of {table.parts} Qwen4 PLE shards")
        logger.info("Qwen4 rank %s loaded layers %s through %s",
                    self.group.rank_in_group, next(iter(lm.layers)), list(lm.layers)[-1])
        return loaded

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None,
                finished_requests_ids=None, request_ids_to_seq_ids=None, **kwargs):
        finished = set(finished_requests_ids or ())
        for key in list(self.caches):
            if key[0] in finished:
                del self.caches[key]
        metadata = get_forward_context().attn_metadata
        keys = [(request_id, seq_id) for request_id, ids in request_ids_to_seq_ids.items()
                for seq_id in ids]
        if len(keys) != len(metadata.query_lens) or len(keys) != len(metadata.seq_lens):
            raise RuntimeError("Qwen4 sequence metadata length mismatch")
        if inputs_embeds is not None:
            raise ValueError("Qwen4 text serving requires token IDs")
        lm = self.model.language_model
        if self.group.is_first_rank:
            hidden = lm.embed_tokens(input_ids).repeat(1, self.config.hc_count)
        else:
            hidden = intermediate_tensors["hidden_states"].to(positions.device)
        if positions.ndim == 2:
            positions = positions[0]
        outputs = []
        self.trace_this_forward = False
        offset = 0
        for key, width, length in zip(keys, metadata.query_lens, metadata.seq_lens):
            past = length - width
            cache, cached_length = self.caches[key] if past else (TextCache(), 0)
            if past != cached_length:
                raise RuntimeError("Qwen4 cache length differs from scheduler")
            end = offset + width
            hidden_row = hidden[offset:end].unsqueeze(0)
            rope = self.rotary(hidden_row, positions[offset:end].view(1, 1, -1))
            ids = input_ids[offset:end].unsqueeze(0) if self.group.is_first_rank else None
            indices = torch.arange(length, device=hidden.device)
            forbidden = indices[None, :] > indices[past:, None]
            mask = hidden.new_zeros((1, 1, width, length)).masked_fill_(
                forbidden, torch.finfo(hidden.dtype).min)
            trace = self.trace_prefills > 0 and not past and key[0] not in finished
            if trace:
                self._trace_tensor("input", hidden_row)
            for index, layer in lm.layers.items():
                hooks = []
                if trace and index in ("0", "1"):
                    def record(name):
                        def hook(module, inputs, output):
                            value = output[0] if isinstance(output, tuple) else output
                            self._trace_tensor(name, value)
                        return hook

                    for name in ("attn_hyper_connection", "linear_attn", "mlp_hyper_connection", "mlp"):
                        hooks.append(getattr(layer, name).register_forward_hook(record(f"layer {index} {name}")))
                try:
                    hidden_row = layer(hidden_row, position_embeddings=rope, attention_mask=mask,
                                       cache=cache, ple_input_ids=ids)
                finally:
                    for hook in hooks:
                        hook.remove()
                if trace:
                    self._trace_tensor(f"layer {index}", hidden_row)
            if trace:
                self.trace_prefills -= 1
                self.trace_this_forward = True
            if key[0] not in finished:
                self.caches[key] = (cache, length)
            outputs.append(hidden_row.squeeze(0))
            offset = end
        hidden = torch.cat(outputs, dim=0)
        if self.group.is_last_rank:
            return lm.hyper_connection_mixer(hidden)
        return IntermediateTensors({"hidden_states": hidden.cpu()})

    def _trace_tensor(self, name, tensor):
        cpu = tensor.detach().float().cpu()
        finite = torch.isfinite(cpu)
        previous = self.previous_trace.get(name)
        difference = (cpu - previous).abs().max().item() if previous is not None and cpu.shape == previous.shape else None
        self.previous_trace[name] = cpu
        logger.info("Qwen4 trace rank %d %s finite=%d/%d absmax=%g repeat_diff=%s",
                    self.group.rank_in_group, name, finite.sum().item(), cpu.numel(),
                    cpu.abs().max().item(), difference)

    def compute_logits(self, hidden_states, sampling_metadata):
        logits = self.logits_processor(self.lm_head, hidden_states, sampling_metadata)
        if self.trace_this_forward and logits is not None:
            self._trace_tensor("logits", logits)
            values, tokens = logits.detach().float().cpu()[-1].topk(5)
            logger.info("Qwen4 trace raw top5 ids=%s scores=%s", tokens.tolist(), values.tolist())
        return logits

    def sample(self, logits, sampling_metadata):
        return self.sampler(logits, sampling_metadata)
