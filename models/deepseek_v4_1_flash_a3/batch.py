# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Schedule packed requests on the same thread as the resident A3 graphs."""

from collections import deque
from dataclasses import dataclass


def _prefill_grants(demands, budget):
    """Share one DP's budget fairly, returning unused shares to unfinished requests."""
    if sum(demands) <= budget:
        return demands
    grants = [0] * len(demands)
    pending = list(range(len(demands)))
    while budget and pending:
        share = max(1, budget // len(pending))
        unfinished = []
        for index in pending:
            count = min(share, demands[index] - grants[index], budget)
            grants[index] += count
            budget -= count
            if grants[index] < demands[index]:
                unfinished.append(index)
        pending = unfinished
    return grants


@dataclass
class ActiveRequest:
    job: object
    handle: object
    reserved_pages: int
    cursor: int = 0
    prefill_steps: int = 0
    generated: int = 0
    next_token: int | None = None


class BatchScheduler:
    def __init__(self, packed, *, dp_size, max_active, page_size, history_pages, chunk_size, eos_id, metrics):
        self.packed = packed
        self.max_active = max_active
        self.page_size = page_size
        self.history_pages = history_pages
        self.chunk_size = chunk_size
        self.eos_id = eos_id
        self.metrics = metrics
        self.pending = deque()
        self.active = [dict() for _ in range(dp_size)]
        self.reserved = [0] * dp_size

    def _release(self, state, kind, events):
        handle = state.handle
        self.packed.release(handle)
        del self.active[handle.dp][handle]
        self.reserved[handle.dp] -= state.reserved_pages
        events.append((state.job, kind, None))

    def _admit(self, events):
        pending = deque()
        active_count = sum(map(len, self.active))
        for job in self.pending:
            if job.cancelled.is_set():
                events.append((job, "cancelled", None))
                continue
            # Prefill emits the first token. The final emitted token is never written to KV.
            positions = len(job.tokens) + job.max_tokens - 1
            pages = (positions + self.page_size - 1) // self.page_size
            if pages > self.history_pages:
                raise ValueError("Request cannot fit the configured history pool")
            owners = [
                dp for dp, states in enumerate(self.active)
                if len(states) < self.packed.slots and self.reserved[dp] + pages <= self.history_pages
            ]
            if active_count == self.max_active or not owners:
                pending.append(job)
                continue
            dp = min(owners, key=lambda dp: (len(self.active[dp]), self.reserved[dp]))
            handle = self.packed.admit(job.key, dp, len(job.tokens))
            self.active[dp][handle] = ActiveRequest(job, handle, pages)
            self.reserved[dp] += pages
            active_count += 1
        self.pending = pending

    def _emit(self, states, outputs, events):
        for state in states:
            if state.job.cancelled.is_set():
                self._release(state, "cancelled", events)
            elif state.handle in outputs:
                token = outputs[state.handle]
                if token < 0:
                    raise RuntimeError("Native sampler returned an invalid token")
                state.next_token = token
                state.generated += 1
                events.append((state.job, "token", token))
                if (state.generated == state.job.max_tokens
                        or (token == self.eos_id and not state.job.ignore_eos)):
                    self._release(state, "done", events)

    def step(self, submitted):
        """Admit work and dispatch at most one Decode and one Prefill graph per step."""
        events = []
        self.pending.extend(submitted)
        for group in self.active:
            for state in list(group.values()):
                if state.job.cancelled.is_set():
                    self._release(state, "cancelled", events)
        self._admit(events)

        decoding = [s for group in self.active for s in group.values() if s.next_token is not None]
        if decoding:
            outputs = self.packed.advance_batch(
                "decode", [(s.handle, [s.next_token]) for s in decoding], sampled_ids=True,
            )
            if len(outputs) != len(decoding):
                raise RuntimeError("Decode did not sample every live request")
            self.metrics["last_decode_batch"] = len(decoding)
            self.metrics["peak_decode_batch"] = max(self.metrics["peak_decode_batch"], len(decoding))
            self._emit(decoding, outputs, events)

        queries, planned = [], []
        for group in self.active:
            waiting = sorted(
                (s for s in group.values() if s.next_token is None and not s.job.cancelled.is_set()),
                key=lambda state: state.prefill_steps,
            )
            demands = [min(self.chunk_size, len(s.job.tokens) - s.cursor) for s in waiting]
            for state, count in zip(waiting, _prefill_grants(demands, self.packed.capacities[0])):
                if not count:
                    continue
                end = state.cursor + count
                queries.append((state.handle, state.job.tokens[state.cursor:end]))
                planned.append((state, end))
        if queries:
            outputs = self.packed.advance_batch("prefill", queries, sampled_ids=True)
            if outputs.keys() != {s.handle for s, end in planned if end == len(s.job.tokens)}:
                raise RuntimeError("Prefill did not sample every completed prompt")
            for state, end in planned:
                state.cursor = end
                state.prefill_steps += 1
            self._emit((state for state, _ in planned), outputs, events)

        self.metrics["active_requests"] = sum(map(len, self.active))
        self.metrics["waiting_requests"] = len(self.pending)
        return events
