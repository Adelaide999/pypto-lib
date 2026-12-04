# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Load the three-layer 1017 DSpark drafter into rank-local BF16/INT8 allocations."""

import math

import torch

from .config import FLASH as M, TP_SIZE, EP_SIZE, DSPARK as S
from .weights import ResidentWeights, bf16_nz_shape, pack_bf16_nz, pack_projection_int8_nz
from .weights import pack_shared_gate_up, projection_int8_nz_shape


class DraftWeights:
    """Stream independent MTP weights with TP4 heads and EP16 routed experts."""

    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        text = checkpoint.config["text_config"]
        expected = {"num_nextn_predict_layers": S.layers, "rms_norm_eps": M.rms_norm_eps}
        for key, value in expected.items():
            if text.get(key) != value:
                raise ValueError(f"DSpark checkpoint {key}: expected {value}, got {text.get(key)}")
        if checkpoint.attention_format.input_dtype != "BF16":
            raise ValueError("DSpark requires the 1017 BF16 Q-A/KV checkpoint")
        self.tensor_layouts = self._layouts()

    @staticmethod
    def _layouts():
        layers, d, inter = S.layers, M.hidden_size, M.moe_intermediate_size
        heads, groups = M.num_attention_heads // TP_SIZE, M.o_groups // TP_SIZE
        layouts = {
            "main_proj": (bf16_nz_shape(1, S.tap_width, d), torch.bfloat16),
            "main_norm": ((d,), torch.bfloat16),
            "hc_attn_fn": ((layers * M.mix_hc, M.hc_dim), torch.float32),
            "hc_attn_scale": ((layers * 3,), torch.float32),
            "hc_attn_base": ((layers * M.mix_hc,), torch.float32),
            "attn_norm_weight": ((layers * d,), torch.bfloat16),
            "q_norm_weight": ((layers * M.q_lora_rank,), torch.bfloat16),
            "kv_norm_weight": ((layers * M.head_dim,), torch.bfloat16),
            "attn_sink": ((layers * heads,), torch.float32),
            "wo_a": (bf16_nz_shape(layers * groups, M.num_attention_heads * M.head_dim // M.o_groups, M.o_lora_rank), torch.bfloat16),
            "wo_b": (bf16_nz_shape(layers, groups * M.o_lora_rank, d), torch.bfloat16),
            "hc_ffn_fn": ((layers * M.mix_hc, M.hc_dim), torch.float32),
            "hc_ffn_scale": ((layers * 3,), torch.float32),
            "hc_ffn_base": ((layers * M.mix_hc,), torch.float32),
            "ffn_norm_weight": ((layers * d,), torch.bfloat16),
            "gate_weight": ((layers * S.experts, d), torch.float32),
            "correction_bias": ((layers * S.experts,), torch.float32),
            "final_norm_weight": ((d,), torch.bfloat16),
            "lm_head_weight": ((M.vocab_size // TP_SIZE, d), torch.bfloat16),
        }
        projections = {
            "wq_a": (layers, d, M.q_lora_rank), "wkv": (layers, d, M.head_dim),
            "wq_b": (layers, M.q_lora_rank, heads * M.head_dim),
            "shared_w2": (layers, inter, d),
            "routed_w1": (layers * S.local_experts, d, inter),
            "routed_w2": (layers * S.local_experts, inter, d),
            "routed_w3": (layers * S.local_experts, d, inter),
        }
        for name, (count, rows, columns) in projections.items():
            if name in ("wq_a", "wkv"):
                layouts[name] = (bf16_nz_shape(count, rows, columns), torch.bfloat16)
            else:
                shape = ((count, columns, rows) if name.startswith("routed_")
                         else projection_int8_nz_shape(count, rows, columns))
                layouts[name] = (shape, torch.int8)
            layouts[name + "_scale"] = ((count, columns), torch.float32)
        layouts["shared_w13"] = (projection_int8_nz_shape(layers, d, 2 * inter), torch.int8)
        layouts["shared_w1_scale"] = ((layers, inter), torch.float32)
        layouts["shared_w3_scale"] = ((layers, inter), torch.float32)
        return layouts

    @property
    def bytes_per_rank(self):
        return sum(math.prod(shape) * torch.empty((), dtype=dtype).element_size()
                   for shape, dtype in self.tensor_layouts.values())

    @property
    def manifest(self):
        return {"layout": S.weight_layout, "layers": S.layers, "experts": S.experts, "top_k": S.top_k,
                "head_storage": "FP32", "head_runtime": "BF16", "tap_layers": list(S.tap_layers),
                "tap_semantics": "pre_layer_fp32_hc_mean_to_bf16", "query_rows": S.query_rows,
                "verify_rows": S.verify_rows, "context_dtype": "BF16", "context_pages": S.context_pages,
                "rms_norm_eps": M.rms_norm_eps, "checkpoint_identity": self.checkpoint.identity}

    def upload(self, runtime, rank, handles):
        if rank not in range(EP_SIZE):
            raise ValueError("rank must be in [0, 16)")
        checkpoint = self.checkpoint
        lane = rank % TP_SIZE
        heads, groups = M.num_attention_heads // TP_SIZE, M.o_groups // TP_SIZE

        def copy(name, value, slot=0, slots=1):
            shape, dtype = self.tensor_layouts[name]
            count = math.prod(shape) // slots
            if value.dtype != dtype or value.numel() != count:
                raise ValueError(f"invalid drafter payload for {name}: {value.shape}, {value.dtype}")
            value = value.contiguous()
            size = count * value.element_size()
            runtime.copy_to(handles[name].data_ptr, value.data_ptr(), size, dst_offset=slot * size, worker_id=rank)

        copy("main_proj", pack_bf16_nz(checkpoint.tensor("mtp.0.main_proj.weight").t()))
        copy("main_norm", checkpoint.tensor("mtp.0.main_norm.weight"))
        for layer in range(S.layers):
            prefix = f"mtp.{layer}."
            for target, suffix in ResidentWeights.layer_projections:
                value = checkpoint.tensor(prefix + suffix)
                if target == "attn_sink":
                    value = value[lane * heads:(lane + 1) * heads]
                if target in ("attn_sink", "gate_weight", "correction_bias"):
                    value = value.float()
                copy(target, value, layer, S.layers)
            for target, suffix in ResidentWeights.input_projections:
                output = slice(lane * heads * M.head_dim, (lane + 1) * heads * M.head_dim)
                weight, scale = checkpoint.projection(prefix + suffix, output_slice=output if target == "wq_b" else None)
                copy(target, pack_bf16_nz(weight) if scale is None else pack_projection_int8_nz(weight), layer, S.layers)
                shape, dtype = self.tensor_layouts[target + "_scale"]
                scale = torch.ones((1, shape[-1]), dtype=dtype) if scale is None else scale
                copy(target + "_scale", scale, layer, S.layers)
            shared = prefix + "ffn.shared_experts"
            gate, gate_scale = checkpoint.projection(shared + ".w1", output_major=True)
            up, up_scale = checkpoint.projection(shared + ".w3", output_major=True)
            copy("shared_w13", pack_shared_gate_up(gate, up), layer, S.layers)
            copy("shared_w1_scale", gate_scale, layer, S.layers)
            copy("shared_w3_scale", up_scale, layer, S.layers)
            wo_a = checkpoint.tensor(prefix + "attn.wo_a.weight").reshape(M.o_groups, M.o_lora_rank, -1)
            copy("wo_a", pack_bf16_nz(wo_a[lane * groups:(lane + 1) * groups].transpose(-1, -2)), layer, S.layers)
            width = groups * M.o_lora_rank
            wo_b = checkpoint.tensor(prefix + "attn.wo_b.weight")[:, lane * width:(lane + 1) * width].t()
            copy("wo_b", pack_bf16_nz(wo_b), layer, S.layers)
            for local in range(S.local_experts):
                expert = rank * S.local_experts + local
                for projection in ("w1", "w2", "w3"):
                    weight, scale = checkpoint.projection(prefix + f"ffn.experts.{expert}.{projection}", output_major=True)
                    slot = layer * S.local_experts + local
                    copy("routed_" + projection, weight, slot, S.layers * S.local_experts)
                    copy("routed_" + projection + "_scale", scale, slot, S.layers * S.local_experts)
        copy("final_norm_weight", checkpoint.tensor("mtp.2.norm.weight"))
        vocab = M.vocab_size // TP_SIZE
        head = checkpoint.tensor_rows("mtp.2.head.weight", torch.arange(lane * vocab, (lane + 1) * vocab))
        if head.dtype != torch.float32:
            raise ValueError("1017 draft head must be stored as FP32")
        copy("lm_head_weight", head.bfloat16())

    def lookup_rows(self, token_ids):
        return self.checkpoint.tensor_rows("mtp.0.embed.weight", token_ids).bfloat16()

    def markov_weights(self):
        return {name: self.checkpoint.tensor("mtp.2." + suffix) for name, suffix in (
            ("embed", "markov_head.embed.weight"), ("head", "markov_head.head.weight"),
            ("confidence", "confidence_head.proj.weight"))}
