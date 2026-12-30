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
