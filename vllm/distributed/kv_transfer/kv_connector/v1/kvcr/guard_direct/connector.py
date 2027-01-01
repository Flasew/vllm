# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Move KV blocks directly between GPU pages and KVCR Guard."""

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)

from .manager import DirectGuardManager
from .worker import DirectGuardWorker


class KVCRDirectGuardConnector(OffloadingConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        if kv_cache_config.hisparse_host_num_blocks is not None:
            raise ValueError("Direct Guard does not support HiSparse host pools")
        super().__init__(vllm_config, role, kv_cache_config)

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config) -> str:
        return "BLHNC"

    @classmethod
    def kv_cache_access(cls, kv_transfer_config):
        from vllm.config.kv_transfer import KVCacheAccess

        # NIXL needs one physical allocation per extensible KV segment.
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

    def on_new_request(self, request) -> None:
        super().on_new_request(request)
        # GPU hits bypass lookup. Only the connector sees the prompt at arrival.
        scheduler = self.scheduler
        manager = scheduler.manager
        assert isinstance(manager, DirectGuardManager)
        with manager.lock:
            manager.refresh_arrival(request, scheduler.config, scheduler.access_mode)

    def start_load_kv(self, forward_context, **kwargs) -> None:
        super().start_load_kv(forward_context, **kwargs)
        assert self.connector_worker is not None
        worker = self.connector_worker.worker
        assert isinstance(worker, DirectGuardWorker)
        if worker.wait_for_fanout:
            # Submit the whole batch before waiting for TP redistribution.
            metadata = self._get_connector_metadata()
            assert isinstance(metadata, OffloadingConnectorMetadata)
            if metadata.load_jobs:
                worker.wait(set(metadata.load_jobs))
