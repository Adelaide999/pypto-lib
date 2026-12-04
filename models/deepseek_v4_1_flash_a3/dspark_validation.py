# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare six-row target verification and rejected suffixes with sequential greedy decode."""

import copy

import torch
from golden.validation import ratio_allclose

from .config import FLASH as M, TP_SIZE, DSPARK as S
from .dspark_state import accept


def validate_target(graphs, tokenizer, request, memory, report, options):
    """Exercise every accepted draft prefix against one unchanged greedy token history."""
    owner = request["dp_rank"] * TP_SIZE
    prompt_length = len(request["input_ids"])
    if prompt_length + 8 > options.context_capacity:
        raise ValueError("target validation needs eight positions beyond the prompt")
    if options.device_decode_step:
        raise ValueError("target verification requires the ordinary decode graph")
    baseline_options = copy.copy(options)
    baseline_options.max_new_tokens = 8
    baseline_options.ignore_eos = True
    baseline_options.sampled_id_only = False
    baseline_options.resident_decode_inputs = False
    graphs.reset()
    baseline_report = {}
    graphs.replay(tokenizer, request, memory, baseline_report, options=baseline_options, label="dspark_baseline")
    tokens = baseline_report["output_sequences"][0]["token_ids"]
    baseline_logits = graphs.host_io["logits"][:8].clone()
    bootstrap_options = copy.copy(baseline_options)
    bootstrap_options.max_new_tokens = 1
    sampled = torch.empty((16, 8), dtype=torch.int32)
    logits = torch.empty((16, M.vocab_size), dtype=torch.float32)
    checks = []
    comparator = ratio_allclose(atol=0.05, rtol=0.01, max_error_ratio=0.0)

    def compare(actual, expected):
        return comparator(actual, expected, actual_outputs={}, expected_outputs={}, inputs={},
                          rtol=0.01, atol=0.05)

    def dispatch(ids, position):
        graphs.decode_inputs.stage_tokens(graphs.weights, graphs.engram, ids, position, owner)
        for name in ("moe_num_tokens", "attention_num_tokens"):
            counts = graphs.arguments[1][name]
            counts.zero_()
            counts[owner:owner + TP_SIZE] = len(ids)
        for rank in range(16):
            graphs.decode_inputs.upload(graphs.runtime, rank, owner)
        graph_args = [graphs.arguments[1][name] for name in graphs.names[1]]
        graphs.runtime.run(graphs.programs[1], *graph_args, config=graphs.config)
        for name, value in (("sampled_ids", sampled), ("logits", logits)):
            graphs.runtime.copy_from(value.data_ptr(), graphs.ranks[1][owner][name].data_ptr,
                                     value.nbytes, worker_id=owner)
        return sampled[:len(ids), 0].tolist(), logits[:len(ids)].clone()

    for matched in range(S.query_rows + 1):
        graphs.reset()
        graphs.replay(tokenizer, request, memory, {}, options=bootstrap_options, label=f"dspark_bootstrap_{matched}")
        drafts = tokens[1:6].copy()
        if matched < S.query_rows:
            drafts[matched] = (drafts[matched] + 1) % M.vocab_size
        target_ids, verified = dispatch([tokens[0]] + drafts, prompt_length)
        outcome = accept(prompt_length, drafts, target_ids, remaining=20)
        if outcome.matched_drafts != matched:
            raise RuntimeError(f"target prefix mismatch: expected {matched}, got {outcome.matched_drafts}")
        expected = baseline_logits[1:matched + 2]
        if not compare(verified[:matched + 1], expected)[0]:
            raise RuntimeError(f"verification logits differ from sequential decode at k={matched}")
        next_ids, next_logits = dispatch([outcome.anchor_id], outcome.anchor_position)
        if next_ids != [tokens[matched + 2]]:
            raise RuntimeError(f"rejected candidate leaked into next greedy token at k={matched}")
        if not compare(next_logits[0], baseline_logits[matched + 2])[0]:
            raise RuntimeError(f"next-step logits differ after rejected suffix at k={matched}")
        checks.append(dict(matched_drafts=matched, committed_rows=outcome.committed_rows,
                           anchor_position=outcome.anchor_position, next_token=next_ids[0]))
        print("DSPARK_TARGET_PREFIX_PASS", checks[-1], flush=True)
    report.update(status="passed", acceptance_scope="dspark_six_row_target", checks=checks,
                  baseline_token_ids=tokens, prompt_length=prompt_length)
    return report
