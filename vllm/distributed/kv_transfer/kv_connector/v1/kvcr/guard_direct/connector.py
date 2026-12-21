# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapt the direct connector to vLLM 0.35's native TP job and failure fences."""

import json
import os

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)


class _LocalPrefix:
    """Fast read-only pass over *existing* replies in the scheduler step.

    vLLM 0.35 calls this with a slice of the group's offload keys. Retain
    the original method for every side-effecting suffix. No new cache, no
    inference of hits from inventory alone and no claims held across calls.
    """

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.native = scheduler._maximal_prefix_lookup
        self.calls = self.fast_keys = self.hit_walks = self.pending_walks = 0
        self.expired = self.native_suffixes = 0
        self.report("start")

    def report(self, phase):
        counters = dict(
            phase=phase,
            calls=self.calls,
            fast_keys=self.fast_keys,
            hit_walks=self.hit_walks,
            pending_walks=self.pending_walks,
            expired=self.expired,
            native_suffixes=self.native_suffixes,
        )
        print("DIRECT_BATCH_LOOKUP", json.dumps(counters), flush=True)

    def __call__(self, keys, req_context, req, group_config, start_chunk_idx):
        self.calls += 1
        if self.calls % 64 == 0:
            self.report("sample")
        s = self.scheduler
        m = s.manager
        events = s._events_tracker.self_describing_enabled
        state = m.local_prefix_state(keys, req_context, events)
        if state is None:
            return self.native(keys, req_context, req, group_config, start_chunk_idx)

        prefix = m.scan_local_prefix(state, keys, req_context, events)
        if prefix is None:
            self.expired += 1
            return self.native(keys, req_context, req, group_config, start_chunk_idx)
        n, pending, event_indices = prefix
        if n == 0:
            return 0
        if event_indices is not None:
            record = s._events_tracker.record_lookup
            for i in event_indices:
                record(req, group_config, start_chunk_idx + i, keys[i])
        self.fast_keys += n - 1
        if n < len(keys):
            # Includes the first possible miss, any new/unconfirmed key,
            # FETCHING, nonlocal tiers and all remaining query side effects.
            self.native_suffixes += 1
            tail = self.native(
                keys[n:], req_context, req, group_config, start_chunk_idx + n
            )
            if tail is None:
                return None
            n += tail
        if pending:
            self.pending_walks += 1
            return None
        self.hit_walks += 1
        return n


class KVCRDirectGuardConnector(OffloadingConnector):
    """0.35 propagates failed_recving and per-job worker failures natively."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.ahead = None
        self.ahead_requests = set()
        self._batch_lookup = None
        if (
            self.connector_scheduler is not None
            and os.getenv("DIRECT_BATCH_LOOKUP") == "1"
        ):
            self._batch_lookup = _LocalPrefix(self.connector_scheduler)
            self.connector_scheduler._maximal_prefix_lookup = self._batch_lookup

    def shutdown(self):
        if self._batch_lookup is not None:
            self._batch_lookup.report("stop")
            self._batch_lookup = None
        super().shutdown()

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        if os.getenv("DIRECT_MLA_PREFETCH") == "1":
            from .ahead import CyclicPrefetch
            from .placement import launched_size

            cfg = self.scheduler.config
            if (
                os.getenv("DIRECT_MLA_FANOUT") != "nixl"
                or os.getenv("DIRECT_MLA_SINGLE") != "1"
                or cfg.num_workers != launched_size()
                or len(cfg.kv_group_configs) != 1
                or cfg.kv_group_configs[0].group_idx != 0
                or cfg.kv_group_configs[0].hashes_per_chunk != 1
            ):
                raise ValueError("Prefetch requires packed single-copy NIXL TP")
            self.ahead = CyclicPrefetch(kv_cache_manager.block_pool)

    def on_new_request(self, request):
        super().on_new_request(request)
        if self.ahead is not None:
            self.ahead.observe(request)

    def build_connector_meta(self, scheduler_output):
        if self.ahead is not None:
            self.ahead.admit(self.scheduler, scheduler_output)
        return super().build_connector_meta(scheduler_output)

    def has_pending_push_work(self):
        return (
            bool(self.ahead and (self.ahead.pending or self.ahead.queue))
            or super().has_pending_push_work()
        )

    def reset_cache(self):
        if self.ahead is not None:
            if self.ahead.pending:
                return False
            from .ahead import CyclicPrefetch

            self.ahead = CyclicPrefetch(self.ahead.pool)
        return super().reset_cache()

    def get_transfer_results(self, finished_req_ids):
        result = super().get_transfer_results(finished_req_ids)
        # Internal jobs still contribute all TP status votes and their
        # transfer stats. They are never user-visible waiting requests.
        if self.ahead_requests:
            internal = self.ahead_requests.intersection(result.finished_recving)
            result.finished_recving.difference_update(internal)
            result.failed_recving.difference_update(internal)
            self.ahead_requests.difference_update(internal)
        return result

    @classmethod
    def kv_cache_access(cls, kv_transfer_config):
        from vllm.config.kv_transfer import KVCacheAccess

        # NIXL registers these GPU addresses with UCX. v0.35 must back each
        # extensible KV segment with a single physical allocation.
        if os.getenv("DIRECT_MLA_FANOUT") == "nixl":
            return KVCacheAccess.REGISTERS | KVCacheAccess.EXPORTS_FABRIC
        return KVCacheAccess.REGISTERS

    def update_connector_output(self, connector_output):
        assert self.connector_scheduler is not None
        if self.ahead is not None:
            self.ahead.complete(connector_output.kv_connector_worker_meta)
        for request_id in connector_output.failed_recving or ():
            self.connector_scheduler.manager.mark_load_failure(request_id)
        super().update_connector_output(connector_output)

    def start_load_kv(self, forward_context, **kwargs) -> None:
        # vLLM 0.35 waits for sync jobs here and keeps async destinations
        # reserved until all ranks report finished_recving.
        jobs = self._connector_metadata.load_jobs
        for job in jobs.values():
            if job.src_spec.prefetch:
                self.ahead_requests.add(job.req_id)
        super().start_load_kv(forward_context, **kwargs)
        if jobs:
            worker = self.connector_worker.worker
            if worker.actor.single and not worker.overlap_nixl:
                # NCCL fanout must stay ordered with model collectives.
                # NIXL uses an independent agent and a peer completion barrier.
                demand = {i for i, job in jobs.items() if not job.src_spec.prefetch}
                if demand:
                    worker.wait(demand)
