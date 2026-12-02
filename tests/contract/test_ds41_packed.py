# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Serving contract for packed A3 requests."""

import ctypes
import json
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from models.deepseek_v4_1_flash_a3 import config as c
from models.deepseek_v4_1_flash_a3.host import prepare_prefill_inputs
from models.deepseek_v4_1_flash_a3.packed import PackedSession
from models.deepseek_v4_1_flash_a3.checkpoint_format import AttentionFormat
from models.deepseek_v4_1_flash_a3.weights import ENGRAM_K, Checkpoint, forward_weight_layouts


@pytest.mark.parametrize("finish_b", [True, False])
@pytest.mark.parametrize("sampled_ids", [False, True])
def test_packed_prefill_returns_completed_requests_and_expires_released_handles(finish_b, sampled_ids):
    capacity = c.BLOCK_SIZE
    context = 2 * c.BLOCK_SIZE
    slots = 2
    template = prepare_prefill_inputs(
        torch.empty(0, c.FLASH.hidden_size, dtype=torch.bfloat16),
        capacity, max_seq_len=context, request_slots=slots,
    )
    fields = (
        "embedding", "position_ids", "logit_rows", "engram_lookup", "window_slots", "window_indices",
        "c1a_index_block_table", "c2a_index_block_table", "state_block_table",
    )
    inputs = {name: template[name] for name in fields}
    staging = {"prefill_" + name: torch.stack((value, value)) for name, value in inputs.items()}
    device_inputs = [{name: value.clone() for name, value in inputs.items()} for _ in range(c.TP_SIZE)]
    device_logits = torch.zeros(slots, 3, dtype=torch.float32)
    sampled = torch.zeros(slots, 8, dtype=torch.int32)
    initial_cache = torch.zeros(1, slots * context // capacity, capacity, dtype=torch.bfloat16)
    device_cache = initial_cache.clone()
    ranks = [{name: SimpleNamespace(data_ptr=field.data_ptr()) for name, field in image.items()}
             for image in device_inputs]
    ranks[0]["sampled_ids"] = SimpleNamespace(data_ptr=sampled.data_ptr())
    ranks[0]["logits"] = SimpleNamespace(data_ptr=device_logits.data_ptr())
    ranks[0]["window_cache"] = SimpleNamespace(data_ptr=device_cache.data_ptr())

    def copy_to(dst, src, size, *, worker_id, dst_offset=0):
        ctypes.memmove(dst + dst_offset, src, size)

    def copy_from(dst, src, size, *, worker_id, src_offset=0):
        ctypes.memmove(dst, src + src_offset, size)

    def run(program, sample_dp_mask, *, config):
        owner = device_inputs[0]
        assert sample_dp_mask == int((owner["logit_rows"][:slots] >= 0).any())
        cache = device_cache.flatten()
        for index, row in enumerate(owner["logit_rows"][:slots].tolist()):
            if row >= 0:
                device_logits[index, 0] = owner["position_ids"][0, row]
                device_logits[index, 1] = owner["embedding"][row, 0]
                device_logits[index, 2] = cache[owner["window_indices"][0, row, 0]]
        sampled[:, 0] = device_logits.argmax(dim=1)
        destinations = owner["window_slots"][0]
        active = destinations >= 0
        cache[destinations[active]] = owner["embedding"][active, 0]

    def embed(ids):
        return ids[:, None].expand(-1, c.FLASH.hidden_size).to(torch.bfloat16)

    graphs = SimpleNamespace(
        host_io={"idle_inputs": (inputs, {}), "logits": torch.empty(1, 3), "sampled_ids": torch.empty(8, dtype=torch.int32), **staging},
        host_cache=[{"window_cache": initial_cache}] + [{} for _ in range(c.TP_SIZE - 1)], ranks=[ranks],
        runtime=SimpleNamespace(copy_to=copy_to, copy_from=copy_from, run=run),
        weights=SimpleNamespace(lookup_rows=embed),
        engram=SimpleNamespace(lookup=lambda ids, n, offset, **kw: torch.zeros(2, n, ENGRAM_K), history={}),
        programs=("prefill",), arguments=({"sample_dp_mask": 0},), names=(("sample_dp_mask",),), config=None,
    )
    session = PackedSession(graphs, slots, context, (capacity, 16))
    a = session.admit("a", 0, capacity + 1)
    b = session.admit("b", 0, 2 if finish_b else 3)
    assert session.advance_batch("prefill", [(a, [11] * capacity)]) == {}
    with pytest.raises(ValueError, match="completed Prefill"):
        session.advance_batch("decode", [(a, [99])])
    completed = session.advance_batch("prefill", [(a, [33]), (b, [22, 23])], sampled_ids=sampled_ids)
    assert list(completed) == ([a, b] if finish_b else [a])
    assert (completed[a] == 0 if sampled_ids else completed[a].tolist() == [capacity, 33, 11])
    if finish_b:
        assert (completed[b] == 1 if sampled_ids else completed[b].tolist() == [1, 23, 0])
    session.release(a)
    replacement = session.admit("a", 0, 1)
    with pytest.raises(ValueError, match="Expired"):
        session.advance_batch("decode", [(a, [1])])
    queries = [(replacement, [44])]
    if not finish_b:
        queries.append((b, [24]))
    completed = session.advance_batch("prefill", queries)
    assert completed[replacement].tolist() == [0, 44, 0]
    if not finish_b:
        assert completed[b].tolist() == [2, 24, 22]


def test_mixed_projection_layouts_and_metadata():
    config = {"quantization_config": {"quant_method": "ascend"},
              "text_config": {"num_hidden_layers": 2, "rms_norm_eps": 1e-20}}
    description = {"model_quant_type": "W8A8_DYNAMIC"}
    for layer in range(2):
        for name in ("wq_a", "wkv"):
            description[f"layers.{layer}.attn.{name}.weight"] = "FLOAT"
    precision = AttentionFormat.from_metadata(config, description)
    assert precision == AttentionFormat("BF16", 1e-20)
    layouts = forward_weight_layouts(attention_format=precision)
    for name in ("wq_a", "wkv"):
        shape, dtype = layouts[name]
        assert shape[-2:] == (16, 16) and dtype == torch.bfloat16
    assert layouts["wq_b"][0][-2:] == (16, 32)
    assert layouts["wq_b"][1] == torch.int8
    description["layers.1.attn.wkv.weight"] = "W8A8_DYNAMIC"
    with pytest.raises(ValueError, match="inconsistent Q-A/KV"):
        AttentionFormat.from_metadata(config, description)


def test_e8m0_selected_rows_match_float32_encoding(tmp_path):
    name = "layers.1.engram.embed.scale"
    header = json.dumps({name: {"dtype": "F8_E8M0", "shape": [3, 2], "data_offsets": [0, 6]}}).encode()
    header += b" " * (-len(header) % 8)
    shard = tmp_path / "scale.safetensors"
    shard.write_bytes(struct.pack("<Q", len(header)) + header + bytes([0, 1, 126, 127, 254, 255]))
    checkpoint = Checkpoint.__new__(Checkpoint)
    checkpoint.root = tmp_path
    checkpoint.weight_map = {name: shard.name}
    checkpoint._headers = {}
    checkpoint._row_tables = {}
    expected = torch.tensor([[2.**-127, 2.**-126], [0.5, 1.0], [2.**127, float("nan")]])
    rows = torch.tensor([[2, 0], [0, 1]])
    torch.testing.assert_close(checkpoint.tensor_rows(name, rows), expected[rows], rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(checkpoint.tensor(name), expected, rtol=0, atol=0, equal_nan=True)


def test_graph_reuse_checks_projection_precision(tmp_path):
    from models.deepseek_v4_1_flash_a3.driver import load_manifest, manifest

    precision = AttentionFormat("BF16", 1e-20)
    info = manifest("prefill", 16, 256, attention_format=precision)
    (tmp_path / "a3_manifest.json").write_text(json.dumps(info))
    assert load_manifest(tmp_path, mode="prefill", attention_format=precision) == info
    with pytest.raises(ValueError, match="incompatible qa_kv_dtype"):
        load_manifest(tmp_path, mode="prefill", attention_format=AttentionFormat())
    with pytest.raises(ValueError, match="incompatible rms_norm_eps"):
        load_manifest(tmp_path, mode="prefill", attention_format=AttentionFormat("BF16", 1e-6))


def test_checkpoint_selection_binds_forward_abis_before_import(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "ascend"},
        "text_config": {"num_hidden_layers": 1, "rms_norm_eps": 1e-20},
    }))
    (tmp_path / "quant_model_description.json").write_text(json.dumps({
        "model_quant_type": "W8A8_DYNAMIC",
        "layers.0.attn.wq_a.weight": "FLOAT", "layers.0.attn.wkv.weight": "FLOAT",
    }))
    script = """
import importlib, sys, torch
from models.deepseek_v4_1_flash_a3.checkpoint_format import configure
configure(sys.argv[1])
from models.deepseek_v4_1_flash_a3 import config as C
from models.deepseek_v4_1_flash_a3.driver import build_specs
assert C.ATTENTION_FORMAT.input_dtype == 'BF16'
assert C.FLASH.rms_norm_eps == 1e-20
for phase in ('prefill', 'decode'):
    module = importlib.import_module('models.deepseek_v4_1_flash_a3.' + phase + '_fwd')
    specs = build_specs(getattr(module, 'l3_' + phase + '_fwd'), mode=phase, capacity=16)
    specs = {spec.name: spec for spec in specs}
    for name in ('wq_a', 'wkv'):
        assert specs[name].dtype == torch.bfloat16
        assert specs[name].shape[-2:] == [16, 16]
    assert specs['wq_b'].dtype == torch.int8
configure(sys.argv[1])
"""
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr

@pytest.mark.parametrize("sizes", [(6144, 2048), (2048, 6144)])
def test_packed_scheduler_finishes_both_prompts_in_one_prefill(sizes):
    from threading import Event
    from models.deepseek_v4_1_flash_a3.batch import BatchScheduler
    from models.deepseek_v4_1_flash_a3.packed import RequestHandle

    calls = []

    def advance(phase, queries, *, sampled_ids):
        assert sampled_ids
        calls.append((phase, [len(ids) for _, ids in queries]))
        return {handle: len(ids) for handle, ids in queries}

    packed = SimpleNamespace(slots=2, capacities=(8192, 16), advance_batch=advance,
                             admit=lambda key, dp, n: RequestHandle(key, dp, int(key)), release=lambda handle: None)
    scheduler = BatchScheduler(packed, dp_size=1, max_active=2, page_size=128, history_pages=128,
                               chunk_size=8192, eos_id=3, metrics={})
    jobs = [SimpleNamespace(key=str(i), tokens=[1] * n, max_tokens=1, ignore_eos=True, cancelled=Event())
            for i, n in enumerate(sizes)]
    assert scheduler.step(jobs) == [event for job, n in zip(jobs, sizes)
                                    for event in [(job, "token", n), (job, "done", None)]]
    assert calls == [("prefill", list(sizes))]
