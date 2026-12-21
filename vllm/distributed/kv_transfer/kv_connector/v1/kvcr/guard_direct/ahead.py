# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded lookahead for cyclic, local TP reuse. Only previously seen keys."""

import json
import time
from dataclasses import dataclass, field

from .placement import PACKED_BLOCK_TOKENS, launched_size

WIDTH = 4  # Sessions per local replay group, independent of the TP size.
MAX_HISTORY = 64
MAX_PAGES = 1800
RESERVE = 3000


def log(event, **values):
    record = dict(event=event, ns=time.monotonic_ns(), wall=time.time(), **values)
    print("KVCR_AHEAD", json.dumps(record), flush=True)


@dataclass
class Reservation:
    request: object
    blocks: list
    hashes: tuple
    remaining: int = field(default_factory=launched_size)
    failed: bool = False


class CyclicPrefetch:
    """Scheduler-owned. Each short-gap revisit predicts the next wave's slot.

    No future prompts, client hints, session indices, or information about
    how many passes the replay will run are part of the predictor.
    """

    def __init__(self, pool):
        self.pool = pool
        self.order = []
        self.recent = {}
        self.sequence = 0
        self.queue = {}
        self.pending = {}
        self.ready = {}
        self.inflight = set()
        if pool.hash_block_size != PACKED_BLOCK_TOKENS or not pool.enable_caching:
            raise ValueError(
                f"Predictive Direct requires {PACKED_BLOCK_TOKENS}-token prefix caching"
            )
        log("init", width=WIDTH, hash_block_size=pool.hash_block_size)

    def observe(self, req):
        max_tokens = MAX_PAGES * self.pool.hash_block_size
        if not req.block_hashes or not 8192 <= req.num_prompt_tokens <= max_tokens:
            return
        root = req.block_hashes[0]
        if root not in self.recent:
            if len(self.order) >= MAX_HISTORY:
                return
            self.order.append(root)
        self.sequence += 1
        self.queue.pop(root, None)
        issued = self.ready.pop(root, None)
        if issued is not None:
            job, ts, n, last = issued
            # The terminal chained hash authenticates the prefix. Actual
            # consumption comes from vLLM's GPU token counters, not this test.
            match = len(req.block_hashes) >= n and req.block_hashes[n - 1] == last
            log(
                "return",
                job=job,
                request=req.request_id,
                match=match,
                lead_ms=(time.monotonic_ns() - ts) / 1e6,
                blocks=n,
            )
        previous = self.recent.get(root)
        self.recent[root] = (self.sequence, req)
        if (
            previous is None
            or self.sequence - previous[0] >= 2 * WIDTH
            or len(self.order) < 3 * WIDTH
        ):
            return
        # First-observed order within each group can vary. Advancing by
        # one group collectively predicts its members regardless of ordering.
        slot = (self.order.index(root) + WIDTH) % len(self.order)
        target = self.order[slot]
        if (
            target in self.ready
            or target in self.inflight
            or self.sequence - self.recent[target][0] < 2 * WIDTH
            or len(self.queue) >= WIDTH
        ):
            return
        self.queue[target] = (self.recent[target][1], req.request_id)

    def admit(self, scheduler, output):
        if (
            not self.queue
            or not scheduler._offloading_enabled
            or scheduler._current_batch_load_jobs
            or len(self.pending) >= WIDTH
            # Only admit on decode or idle steps without new demand loads.
            or output.total_num_scheduled_tokens > WIDTH * 6
            or output.scheduled_new_reqs
        ):
            return
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            TransferJob,
        )
        from vllm.v1.kv_offload.base import GPULoadStoreSpec, make_offload_key

        from .spec import DirectSpec

        root = next(iter(self.queue))
        req, trigger = self.queue.pop(root)
        pool = self.pool
        tokens = req.num_prompt_tokens - max(1, pool.num_hash_lookahead_tokens)
        n = min(len(req.block_hashes), tokens // pool.hash_block_size)
        if n <= 0 or n > MAX_PAGES or pool.get_num_free_blocks() < n + RESERVE:
            log("skip", reason="space", blocks=n)
            return
        if pool.get_cached_block(root, [0]) is not None:
            log("skip", reason="resident", blocks=n)
            return
        hashes = tuple(req.block_hashes[:n])
        keys = tuple(make_offload_key(h, 0) for h in hashes)
        scheduler._acquire_step()
        if not scheduler.manager.all_local_ready(keys):
            log("skip", reason="not_ready", blocks=n)
            return
        # The normal store fence sees the new pages before creating its
        # metadata. Unpublished blocks remain pinned through all rank replies.
        blocks = pool.get_new_blocks(n)
        ids = [b.block_id for b in blocks]
        scheduler._current_batch_allocated_block_ids.update(ids)
        job = scheduler._generate_job_id()
        name = f"__kvcr_ahead_{job}"
        scheduler._current_batch_load_jobs[job] = TransferJob(
            req_id=name,
            src_spec=DirectSpec(keys, name, prefetch=True),
            dst_spec=GPULoadStoreSpec(ids, [n], [0]),
            sync=False,
        )
        self.pending[job] = Reservation(req, blocks, hashes)
        self.inflight.add(root)
        log(
            "submit",
            job=job,
            prior=req.request_id,
            trigger=trigger,
            blocks=n,
            step_tokens=output.total_num_scheduled_tokens,
        )

    def complete(self, meta):
        if meta is None or not self.pending:
            return
        for job in tuple(self.pending):
            count = meta.completed_jobs.pop(job, 0)
            if not count:
                continue
            state = self.pending[job]
            state.remaining -= count
            state.failed |= job in meta.failed_jobs
            meta.failed_jobs.discard(job)
            if state.remaining < 0:
                raise RuntimeError("Repeated speculative completion")
            if state.remaining:
                continue
            del self.pending[job]
            root = state.hashes[0]
            self.inflight.remove(root)
            n = len(state.blocks)
            ok = (
                not state.failed
                and self.recent[root][1] is state.request
                and tuple(state.request.block_hashes[:n]) == state.hashes
                and self.pool.get_cached_block(root, [0]) is None
            )
            if ok:
                self.pool.cache_full_blocks(
                    state.request, state.blocks, 0, n, self.pool.hash_block_size, 0
                )
                self.ready[root] = (job, time.monotonic_ns(), n, state.hashes[-1])
            self.pool.free_blocks(reversed(state.blocks))
            log("complete", job=job, blocks=n, success=ok, failed=state.failed)
