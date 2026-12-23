# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM offloading without a framework CPU primary."""

import mmap
from dataclasses import dataclass

from vllm.v1.kv_offload.base import LoadStoreSpec, OffloadingSpec

from .layout import validate_page_span
from .placement import GIB, INSTANCE_MODE, MAX_HOST_GIB, from_config


@dataclass
class DirectSpec(LoadStoreSpec):
    keys: tuple[bytes, ...]
    request_id: str
    local_only: tuple[int, ...] = ()
    stale: bool = False


class KVCRDirectGuardSpec(OffloadingSpec):
    def __init__(self, config):
        super().__init__(config)
        extra = self.extra_config
        parallel = config.parallel
        tp = from_config(parallel)
        axes = ("pp_size", "pcp_size", "dcp_size", "data_parallel_size")
        if any(getattr(parallel, axis) != 1 for axis in axes):
            raise ValueError("Direct requires DP1/PP1/PCP1/DCP1")
        ports = extra.get("control_ports", ())
        if ("direct_private_base" in extra) != INSTANCE_MODE or len(ports) != (
            1 if INSTANCE_MODE else tp
        ):
            raise ValueError("Direct requires matching control topology")
        if self.blocks_per_chunk != 1:
            raise ValueError("direct Guard requires blocks_per_chunk=1")
        if config.canonical_layout:
            raise ValueError("Direct requires local packed pages")
        if extra.get("cpu_bytes_to_use", 0) != 0:
            raise ValueError("direct Guard requires zero CPU primary bytes")
        budget = extra.get("guard_pool_bytes")
        if (
            type(budget) is not int
            or budget % mmap.PAGESIZE
            or not 0 < budget * tp <= MAX_HOST_GIB * GIB
        ):
            raise ValueError("Invalid page-aligned Guard share or aggregate budget")
        single = extra.get("direct_mla_single", False)
        rank_local = extra.get("direct_rank_local", False)
        if type(single) is not bool or type(rank_local) is not bool:
            raise ValueError("Direct layout flags must be boolean")
        if rank_local and (single or not INSTANCE_MODE):
            raise ValueError("Rank-local Guard requires its own single endpoint")
        block = validate_page_span(config, required=single or rank_local)
        # Never set spec.replicated_layout. Every rank has rows to store.
        if (single or rank_local) and (
            self.tokens_per_block != (block,) or config.replicated_layout is not single
        ):
            mode = "Single-copy MLA" if single else "Rank-local Guard"
            raise ValueError(f"{mode} requires one matching {block}-token group")
        for name in ("guard_socket_path", "compatibility_digest"):
            if not isinstance(extra.get(name), str) or not extra[name]:
                raise ValueError(f"direct Guard requires {name}")
        self._manager = None
        self._worker = None

    def get_manager(self):
        if self._manager is None:
            from .manager import DirectGuardManager

            self._manager = DirectGuardManager(self.config)
        return self._manager

    def get_worker(self, kv_caches):
        if self._worker is None:
            from .worker import DirectGuardWorker

            self._worker = DirectGuardWorker(self.config, kv_caches)
        return self._worker
