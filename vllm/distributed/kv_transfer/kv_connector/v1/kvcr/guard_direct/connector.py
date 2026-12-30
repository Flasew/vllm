# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapt the direct connector to vLLM 0.35's native TP job and failure fences."""

from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)


class KVCRDirectGuardConnector(OffloadingConnector):
    """0.35 propagates failed_recving and per-job worker failures natively."""

    @classmethod
    def kv_cache_access(cls, kv_transfer_config):
        from vllm.config.kv_transfer import KVCacheAccess

        # NIXL registers these GPU addresses with UCX. v0.35 must back each
        # extensible KV segment with a single physical allocation.
        if kv_transfer_config.kv_connector_extra_config.get("direct_mla_single"):
            return KVCacheAccess.REGISTERS | KVCacheAccess.EXPORTS_FABRIC
        return KVCacheAccess.REGISTERS

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config) -> bool:
        return False

    def unregister_kv_caches(self) -> None:
        # A cache-only release can bypass the sleep-mode check.
        raise RuntimeError("Guard GPU pages must stay registered until shutdown")

    def reset_cache(self) -> bool:
        # The external Guard pool outlives the scheduler. A scheduler reset
        # cannot invalidate those pages or safely discard outstanding jobs.
        return False

    def update_connector_output(self, connector_output):
        assert self.connector_scheduler is not None
        for request_id in connector_output.failed_recving or ():
            self.connector_scheduler.manager.mark_load_failure(request_id)
        super().update_connector_output(connector_output)

    def start_load_kv(self, forward_context, **kwargs) -> None:
        # vLLM 0.35 waits for sync jobs here and keeps async destinations
        # reserved until all ranks report finished_recving.
        jobs = self._connector_metadata.load_jobs
        super().start_load_kv(forward_context, **kwargs)
        if jobs:
            worker = self.connector_worker.worker
            if worker.actor.single and not worker.overlap_nixl:
                # Synchronous NIXL redistribution must finish before compute.
                worker.wait(set(jobs))
