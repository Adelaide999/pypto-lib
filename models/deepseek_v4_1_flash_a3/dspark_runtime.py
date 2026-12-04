# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile and replay the serial single-request DSpark stages on one resident worker."""

import copy
import hashlib
import inspect
import json
import resource
import time
from pathlib import Path

import torch
from pypto.runtime import DeviceTensor

from .config import FLASH as M, DSPARK as S, TP_SIZE
from .device_views import resident_graph_argument
from .dspark_state import accept, context_slots, draft_metadata, use_drafter
from .dspark_weights import DraftWeights
from .replay import DecodeInputs
from .weights import bf16_nz_shape, pack_bf16_nz

STAGES = ("drafter", "context_prefill", "context_decode", "markov")


def artifact_manifest(checkpoint):
    root = Path(__file__).parent
    return dict(format="dspark-a3-v3", weights=DraftWeights(checkpoint).manifest,
                sources={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sorted(root.glob("*.py"))})


def compile_stages(directory, checkpoint, devices):
    from golden import TensorSpec, ScalarSpec, run
    from pypto.ir import DistributedConfig
    from .driver import build_specs
    from .dspark_context import l3_context
    from .dspark_drafter import l3_drafter
    from .dspark_markov import l3_markov

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    snapshot = artifact_manifest(checkpoint)
    for stage in STAGES:
        output = directory / stage
        if output.exists():
            raise ValueError(f"Compile DSpark stages into a new directory: {output}")
        function = l3_drafter if stage == "drafter" else l3_markov if stage == "markov" else l3_context
        if stage == "drafter":
            specs = build_specs(function, mode="decode", capacity=16, prepare_windows=True)
        else:
            specs = []
            for name, parameter in inspect.signature(function._func).parameters.items():
                if name == "owner":
                    specs.append(ScalarSpec(name, torch.int32, 0, compile_runtime=True))
                    continue
                annotation = parameter.annotation
                shape = [dim if isinstance(dim, int) else (128 if stage == "context_prefill" else 16)
                         for dim in annotation.shape]
                dtype = {"FP32": torch.float32, "BF16": torch.bfloat16,
                         "INT32": torch.int32, "INT64": torch.int64}[
                             str(annotation.dtype).split(".")[-1].upper().replace("BFLOAT16", "BF16").replace("FLOAT32", "FP32")]
                if name in ("main_proj", "wkv"):
                    ranks, layers, rows, columns = shape
                    shape = bf16_nz_shape(ranks * layers, rows, columns)
                elif name == "head":
                    shape = bf16_nz_shape(1, *shape)
                specs.append(TensorSpec(name, shape, dtype))
        result = run(function, specs, compile_only=True,
                     config=dict(platform="a2a3", save_kernels=True, save_kernels_dir=str(output.resolve()),
                                 distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0)))
        if not result.passed:
            raise RuntimeError(result.error)
    if artifact_manifest(checkpoint) != snapshot:
        raise RuntimeError("DSpark sources changed during compilation")
    (directory / "dspark_manifest.json").write_text(json.dumps(snapshot, indent=2) + "\n")


def stage_directories(directory, checkpoint):
    directory = Path(directory)
    actual = json.loads((directory / "dspark_manifest.json").read_text())
    if actual != artifact_manifest(checkpoint):
        raise ValueError("DSpark artifact checkpoint, layout or source snapshot differs")
    return [directory / stage for stage in STAGES]


class DSparkHostInputs:
    """Shared input images and readback buffers registered before the worker fork."""

    def __init__(self):
        self.draft = DecodeInputs(dict(
            x_hc=torch.zeros((16, M.hc_mult, M.hidden_size)), pre_mix=torch.zeros((16, M.hc_mult)),
            token_rope_cos=torch.zeros((16, M.qk_rope_head_dim // 2)),
            token_rope_sin=torch.zeros((16, M.qk_rope_head_dim // 2)),
            window_slots=torch.full((16,), -1, dtype=torch.int64),
            window_indices=torch.full((16, S.attention_indices), -1, dtype=torch.int32),
            logit_row_indices=torch.full((16,), -1, dtype=torch.int32),
        ))
        self.context = [DecodeInputs(dict(
            rope_cos=torch.zeros((capacity, M.qk_rope_head_dim // 2)),
            rope_sin=torch.zeros((capacity, M.qk_rope_head_dim // 2)),
            slots=torch.full((capacity,), -1, dtype=torch.int64),
        )) for capacity in (128, 16)]
        self.read_ids = torch.empty((16, 8), dtype=torch.int32).share_memory_()
        self.read_confidence = torch.empty((S.query_rows, 8), dtype=torch.float32).share_memory_()
        self.anchor = torch.zeros(8, dtype=torch.int32).share_memory_()

    @property
    def tensors(self):
        return [self.draft.images, *[inputs.images for inputs in self.context],
                self.read_ids, self.read_confidence, self.anchor]


class DSparkSession:
    """Bind private draft state and publish only committed target rows."""

    def __init__(self, graphs, programs, owner, uploads):
        self.graphs, self.programs, self.owner = graphs, programs, owner
        self.runtime, self.config = graphs.runtime, graphs.config
        self.host, self.uploads = graphs.dspark_inputs, uploads
        self.weights = DraftWeights(graphs.weights.checkpoint)
        self.parameters = [{p.name.removesuffix("__ssa_v0"): p for p in program._get_metadata()[0]}
                           for program in programs]
        self.ranks = [{} for _ in range(16)]
        self.arguments = []
        self.timings = {name: [] for name in (*STAGES, "target", "host")}
        self.read_ids = self.host.read_ids
        self.read_confidence = self.host.read_confidence
        self._allocate()

    def alloc(self, value, rank):
        return self.runtime.alloc_tensor(value.shape, value.dtype, init=value, worker_id=rank)

    def upload(self, handle, value, rank):
        value = value.contiguous()
        self.runtime.copy_to(handle.data_ptr, value.data_ptr(), value.nbytes, worker_id=rank)

    def _allocate(self):
        d, capacity = M.hidden_size, 16
        self.inputs = self.host.draft.fields[1]
        layouts = self.weights.tensor_layouts | {
            "draft_cache": ((S.layers, S.context_pages * 128, M.head_dim), torch.bfloat16),
            "draft_hidden": ((capacity, d), torch.bfloat16),
            "logits": ((capacity, M.vocab_size), torch.float32),
            "sampled_ids": ((capacity, 8), torch.int32),
        }
        for rank in range(16):
            for name, (shape, dtype) in layouts.items():
                self.ranks[rank][name] = self.runtime.alloc_tensor(shape, dtype, worker_id=rank)
            self.ranks[rank].update(self.host.draft.bind(self.runtime, rank))
        list(self.uploads.map(lambda rank: self.weights.upload(self.runtime, rank, self.ranks[rank]), range(16)))
        draft_args = {name: resident_graph_argument([rank[name] for rank in self.ranks], tuple(range(16)), param)
                      for name, param in self.parameters[0].items()
                      if name not in ("execute_layers", "moe_num_tokens", "attention_num_tokens")}
        draft_args.update({name: self.graphs.arguments[1][name] for name in ("moe_num_tokens", "attention_num_tokens")})
        draft_args["execute_layers"] = 1
        self.arguments.append(draft_args)
        self.context_metadata = []
        for phase, capacity in enumerate((128, 16)):
            metadata = []
            for rank in range(16):
                fields = self.host.context[phase].bind(self.runtime, rank)
                fields.update(taps=self.graphs.ranks[phase][rank]["target_hidden"],
                              cache=self.ranks[rank]["draft_cache"])
                fields.update({name: self.ranks[rank][name] for name in ("main_proj", "main_norm", "wkv", "kv_norm_weight")})
                metadata.append(fields)
            # This control buffer is inherited before the worker fork and read-only during dispatch.
            count = self.graphs.host_io["dspark_context_count"]
            params = self.parameters[phase + 1]
            args = {name: resident_graph_argument([rank[name] for rank in metadata], tuple(range(16)), param)
                    for name, param in params.items() if name not in ("owner", "count")}
            args.update(owner=self.owner, count=count)
            self.arguments.append(args)
            self.context_metadata.append(metadata)
        markov = self.weights.markov_weights()
        self.markov = {name: self.alloc(value, self.owner) for name, value in {
            "embedding": markov["embed"],
            "head": pack_bf16_nz(markov["head"].t()).reshape(bf16_nz_shape(1, S.markov_rank, M.vocab_size)),
            "confidence_weight": markov["confidence"].float(),
            "anchor": torch.zeros(8, dtype=torch.int32),
            "draft_ids": torch.zeros((S.query_rows, 8), dtype=torch.int32),
            "confidence": torch.zeros((S.query_rows, 8), dtype=torch.float32),
        }.items()}
        # Resident NZ arguments carry their logical shape over the packed allocation.
        head = self.markov["head"]
        self.markov["head"] = DeviceTensor(
            head.data_ptr, (S.markov_rank, M.vocab_size), head.dtype,
            buffer=head.buffer, byte_offset=head.byte_offset,
        )
        self.markov.update(hidden=self.ranks[self.owner]["draft_hidden"],
                           base_logits=self.ranks[self.owner]["logits"], owner=self.owner)
        self.arguments.append(self.markov)
        reserve = dict(draft_args, execute_layers=0)
        self.runtime.run(self.programs[0], *[reserve[name] for name in self.parameters[0]], config=self.config)

    def dispatch(self, stage):
        start = time.monotonic()
        args = self.arguments[stage]
        self.runtime.run(self.programs[stage], *[args[name] for name in self.parameters[stage]], config=self.config)
        self.timings[STAGES[stage]].append(time.monotonic() - start)

    def prepare(self, values, position, count):
        first = max(position, self.prompt_length - S.context_rows)
        selected = max(0, position + count - first)
        indices = values["tap_row_indices"]
        indices.fill_(-1)
        if selected:
            indices[:selected] = torch.arange(first - position, count, dtype=torch.int32)
        self.pending_positions = torch.arange(first, first + selected, dtype=torch.int64)

    def publish(self, phase, positions):
        if not len(positions):
            return
        cosine, sine = self.graphs.rope_tables
        inputs = self.host.context[phase]
        values = inputs.fields[1]
        slots = values["slots"]
        slots.fill_(-1)
        slots[:len(positions)] = context_slots(positions)
        for name, table in (("rope_cos", cosine), ("rope_sin", sine)):
            value = values[name]
            value.zero_()
            value[:len(positions)] = table[0, positions]
        inputs.images[2].copy_(inputs.images[1])
        list(self.uploads.map(lambda rank: inputs.upload(self.runtime, rank, self.owner),
                              range(self.owner, self.owner + TP_SIZE)))
        self.graphs.host_io["dspark_context_count"][0] = len(positions)
        self.dispatch(phase + 1)

    def after_prefill(self):
        self.publish(0, self.pending_positions)

    def draft(self, anchor, position):
        ids = torch.tensor([anchor] + [S.noise_token] * (S.query_rows - 1), dtype=torch.int64)
        positions, slots, indices = draft_metadata(position)
        values = self.inputs
        values["x_hc"].zero_()
        values["x_hc"][:S.query_rows] = self.weights.lookup_rows(ids)[:, None, :].float()
        values["pre_mix"].zero_()
        values["pre_mix"][:, 0] = 1
        values["window_slots"].fill_(-1)
        values["window_slots"][:S.query_rows] = slots
        values["window_indices"].fill_(-1)
        values["window_indices"][:S.query_rows] = indices
        for name, table in zip(("token_rope_cos", "token_rope_sin"), self.graphs.rope_tables):
            values[name].zero_()
            values[name][:S.query_rows] = table[0, positions.long()]
        values["logit_row_indices"].fill_(-1)
        self.host.draft.images[2].copy_(self.host.draft.images[1])
        self.host.draft.fields[2]["logit_row_indices"][:S.query_rows] = torch.arange(S.query_rows, dtype=torch.int32)
        list(self.uploads.map(lambda rank: self.host.draft.upload(self.runtime, rank, self.owner),
                              range(self.owner, self.owner + TP_SIZE)))
        self.counts(S.query_rows)
        validate = self.validate_drafter and self.drafter_check is None
        if validate:
            cache = torch.empty((S.layers, S.context_pages * 128, M.head_dim), dtype=torch.bfloat16)
            self.runtime.copy_from(cache.data_ptr(), self.ranks[self.owner]["draft_cache"].data_ptr,
                                   cache.nbytes, worker_id=self.owner)
        self.dispatch(0)
        if validate:
            self.check_drafter(ids, position, cache)
        self.host.anchor.fill_(anchor)
        self.upload(self.markov["anchor"], self.host.anchor, self.owner)
        self.dispatch(3)
        self.runtime.copy_from(self.read_ids.data_ptr(), self.markov["draft_ids"].data_ptr,
                               S.query_rows * 8 * 4, worker_id=self.owner)
        self.runtime.copy_from(self.read_confidence.data_ptr(), self.markov["confidence"].data_ptr,
                               self.read_confidence.nbytes, worker_id=self.owner)
        return self.read_ids[:S.query_rows, 0].tolist(), self.read_confidence[:, 0].tolist()

    def check_drafter(self, ids, position, cache):
        from golden.validation import ratio_allclose
        from .dspark_drafter import golden_drafter

        hidden, logits, head_difference = golden_drafter(
            self.weights.checkpoint, ids.tolist(), position, cache, self.graphs.rope_tables)
        checks = {}
        for name, expected in (("draft_hidden", hidden), ("logits", logits)):
            actual = torch.empty_like(expected)
            self.runtime.copy_from(actual.data_ptr(), self.ranks[self.owner][name].data_ptr,
                                   actual.nbytes, worker_id=self.owner)
            checked = ratio_allclose(atol=0.05, rtol=0.02, max_error_ratio=0.005)(
                actual, expected, actual_outputs={name: actual}, expected_outputs={name: expected},
                inputs={}, rtol=0.02, atol=0.05,
            )
            checks[name] = dict(passed=bool(checked[0]), detail=str(checked[1]),
                                max_abs=float((actual.float() - expected.float()).abs().max()))
            if not checked[0]:
                raise RuntimeError(f"DSpark full drafter {name} differs from CPU reference: {checks[name]}")
        self.drafter_check = dict(checks=checks, fp32_to_bf16_head=head_difference)
        print("DSPARK_DRAFTER_REFERENCE_PASS", json.dumps(self.drafter_check), flush=True)

    def counts(self, count):
        for name in ("moe_num_tokens", "attention_num_tokens"):
            value = self.graphs.arguments[1][name]
            value.zero_()
            value[self.owner:self.owner + TP_SIZE] = count

    def verify(self, tokens, position):
        graphs = self.graphs
        graphs.decode_inputs.stage_tokens(graphs.weights, graphs.engram, tokens, position, self.owner)
        self.counts(len(tokens))
        list(self.uploads.map(lambda rank: graphs.decode_inputs.upload(self.runtime, rank, self.owner), range(16)))
        start = time.monotonic()
        self.runtime.run(graphs.programs[1], *[graphs.arguments[1][name] for name in graphs.names[1]], config=self.config)
        self.timings["target"].append(time.monotonic() - start)
        self.runtime.copy_from(self.read_ids.data_ptr(), graphs.ranks[1][self.owner]["sampled_ids"].data_ptr,
                               len(tokens) * 8 * 4, worker_id=self.owner)
        result = self.read_ids[:len(tokens), 0].tolist()
        if any(token < 0 or token >= M.vocab_size for token in result):
            raise RuntimeError("Invalid target greedy ID")
        return result

    def generate(self, tokenizer, request, memory, report, options):
        graphs = self.graphs
        self.timings = {name: [] for name in (*STAGES, "target", "host")}
        self.validate_drafter = options.dspark_validate_drafter
        self.drafter_check = None
        graphs.reset()
        self.prompt_length = len(request["input_ids"])
        bootstrap_options = copy.copy(options)
        bootstrap_options.max_new_tokens = 1
        bootstrap_options.sampled_id_only = True
        bootstrap = {}
        start = time.monotonic()
        graphs.replay(tokenizer, request, memory, bootstrap, options=bootstrap_options, prefill_taps=self, label="dspark_bootstrap")
        generated = bootstrap["output_sequences"][0]["token_ids"].copy()
        first_token = time.monotonic()
        anchor, position = generated[-1], self.prompt_length
        config = json.loads((graphs.weights.checkpoint.root / "tokenizer_config.json").read_text())
        eos = config["eos_token"]
        eos_id = tokenizer.token_to_id(eos["content"] if isinstance(eos, dict) else eos)
        rounds = []
        while len(generated) < options.max_new_tokens and (options.ignore_eos or anchor != eos_id):
            before = time.monotonic()
            remaining = options.max_new_tokens - len(generated)
            drafts, confidence = (self.draft(anchor, position) if use_drafter(
                position, remaining=remaining, context_capacity=options.context_capacity) else ([], []))
            target = self.verify([anchor, *drafts], position)
            outcome = accept(position, drafts, target, remaining=remaining,
                             eos_ids=() if options.ignore_eos else (eos_id,))
            generated.extend(outcome.emitted_ids)
            if not outcome.finished:
                self.publish(1, torch.arange(position, position + outcome.committed_rows, dtype=torch.int64))
            rounds.append(dict(position=position, draft_ids=drafts, target_ids=target, confidence=confidence,
                               accepted=outcome.matched_drafts, emitted=list(outcome.emitted_ids),
                               seconds=time.monotonic() - before))
            print("DSPARK_ROUND", json.dumps(rounds[-1]), flush=True)
            anchor, position = outcome.anchor_id, outcome.anchor_position
            if outcome.finished:
                break
        end = time.monotonic()
        report.update(status="executed_pending_numerical_acceptance", numerical_acceptance="not checked",
                      output_sequences=[dict(request_id=request["request_id"], token_ids=generated)],
                      text=tokenizer.decode(generated, skip_special_tokens=False), dspark_rounds=rounds,
                      dspark_stage_seconds=self.timings, prefill_calls=bootstrap["prefill_calls"],
                      drafter_reference=self.drafter_check,
                      decode_calls=len(rounds), committed_positions=position,
                      ttft_seconds=first_token - start, tpot_seconds=(end - first_token) / max(1, len(generated) - 1),
                      end_to_end_seconds=end - start, draft_weight_bytes_per_rank=self.weights.bytes_per_rank)
        return report

    def benchmark(self, tokenizer, request, memory, report, options):
        """Warm and measure repeated requests, alternating with optional greedy verification."""
        baseline_options = copy.copy(options)
        baseline_options.sampled_id_only = True
        baseline_options.resident_decode_inputs = False
        replays = {"dspark": [], "normal": []}
        expected = None
        for iteration in range(options.warmup_requests + options.measured_requests):
            label = ("warmup" if iteration < options.warmup_requests else "measured") + f"_{iteration}"
            order = ("normal", "dspark") if iteration % 2 == 0 else ("dspark", "normal")
            for mode in order:
                if mode == "normal" and not options.dspark_check_baseline:
                    continue
                current = {"label": label}
                replays[mode].append(current)
                engram = self.graphs.engram
                before = host_snapshot(engram)
                if mode == "normal":
                    self.graphs.reset()
                    self.graphs.replay(tokenizer, request, memory, current, options=baseline_options, label=label)
                else:
                    self.generate(tokenizer, request, memory, current, options)
                after = host_snapshot(engram)
                current["host_telemetry"] = {key: after[key] - value for key, value in before.items()}
                actual = current["output_sequences"][0]["token_ids"]
                if expected is None:
                    expected = actual.copy()
                elif actual != expected:
                    report.update(status="failed", request_replays=replays, expected_token_ids=expected,
                                  actual_token_ids=actual)
                    raise RuntimeError(f"Token sequence changed in {mode} {label}")
                print("DSPARK_REQUEST_COMPLETE", json.dumps(dict(
                    mode=mode, label=label, tpot_seconds=current["tpot_seconds"],
                    ttft_seconds=current["ttft_seconds"], host_telemetry=current["host_telemetry"],
                )), flush=True)
        report.update(replays["dspark"][-1])
        report["request_replays"] = replays["dspark"]
        report["benchmark"] = summarize_requests(replays["dspark"], options)
        if options.dspark_check_baseline:
            report.update(status="passed", numerical_acceptance="exact sequential greedy IDs in every request")
            report["sequential_baseline"] = dict(
                request_replays=replays["normal"], benchmark=summarize_requests(replays["normal"], options),
            )
        return report


def host_snapshot(engram):
    usage = resource.getrusage(resource.RUSAGE_SELF)
    values = dict(major_faults=usage.ru_majflt, minor_faults=usage.ru_minflt,
                  cpu_seconds=usage.ru_utime + usage.ru_stime,
                  engram_cache_hits=engram.cache_hits, engram_cache_misses=engram.cache_misses)
    path = Path("/proc/self/io")
    if path.exists():
        counters = dict(line.split(":", 1) for line in path.read_text().splitlines())
        values["storage_read_bytes"] = int(counters["read_bytes"])
    return values


def summarize_requests(replays, options):
    measured = replays[options.warmup_requests:]
    summary = dict(warmup_requests=options.warmup_requests, measured_requests=options.measured_requests,
                   clock="host monotonic", sample_labels=[item["label"] for item in measured])
    for metric in ("ttft_seconds", "tpot_seconds", "end_to_end_seconds"):
        values = torch.tensor([item[metric] for item in measured], dtype=torch.float64)
        summary[metric] = dict(median=float(values.quantile(0.5)), p95=float(values.quantile(0.95)),
                               samples=values.tolist())
    return summary
