# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM offloading without a framework CPU primary."""

import mmap
from dataclasses import dataclass

from vllm.v1.kv_offload.base import LoadStoreSpec, OffloadingSpec
from vllm.v1.kv_offload.config import get_bool_option

from .placement import (
    GIB,
    INSTANCE_MODE,
    MAX_HOST_GIB,
    PACKED_BLOCK_TOKENS,
    from_config,
    rank_ports,
)


@dataclass
class DirectSpec(LoadStoreSpec):
    keys: tuple[bytes, ...]
    request_id: str


class KVCRDirectGuardSpec(OffloadingSpec):
    extra_config_keys = OffloadingSpec.extra_config_keys | {
        "compatibility_digest",
        "control_advertise_host",
        "control_ports",
        "cpu_bytes_to_use",
        "direct_keys_per_operation",
        "direct_mla_single",
        "direct_persistent",
        "direct_private_base",
        "direct_rank_local",
        "direct_rank_nics",
        "direct_rank_ports",
        "direct_refresh_on_arrival_min_blocks",
        "direct_refresh_on_finish",
        "guard_pool_bytes",
        "guard_socket_path",
        "metadata_inventory_gate",
        "metadata_max_keys_per_request",
        "metadata_max_pending",
        "metadata_max_requests",
        "metadata_query_batch_keys",
        "metadata_status_ttl_ms",
        "router_hint_block_size",
    }

    def __init__(self, config):
        super().__init__(config)
        extra = self.extra_config
        parallel = config.parallel
        tp = from_config(parallel)
        axes = ("pp_size", "pcp_size", "dcp_size", "data_parallel_size")
        if any(getattr(parallel, axis) != 1 for axis in axes):
            raise ValueError("Direct requires DP1/PP1/PCP1/DCP1")
        ports = extra.get("control_ports", ())
        num_ports = 1 if INSTANCE_MODE else tp
        if rank_ports(extra) is not INSTANCE_MODE or len(ports) != num_ports:
            raise ValueError("Direct requires matching control topology")
        if self.blocks_per_chunk != 1:
            raise ValueError("direct Guard requires blocks_per_chunk=1")
        if extra.get("cpu_bytes_to_use", 0) != 0:
            raise ValueError("direct Guard requires zero CPU primary bytes")
        budget = extra.get("guard_pool_bytes")
        if (
            type(budget) is not int
            or budget % mmap.PAGESIZE
            or not 0 < budget * tp <= MAX_HOST_GIB * GIB
        ):
            raise ValueError("Invalid page-aligned Guard share or aggregate budget")
        single = get_bool_option(extra, "direct_mla_single", False)
        rank_local = get_bool_option(extra, "direct_rank_local", False)
        if rank_local and (single or not INSTANCE_MODE):
            raise ValueError("Rank-local Guard requires its own single endpoint")
        block = extra.get("router_hint_block_size")
        unit = self.tokens_per_hash
        if (single or rank_local or block is not None) and (
            type(block) is not int
            or block <= 0
            or type(unit) is not int
            or unit <= 0
            or block % unit
            or self.tokens_per_block != (block,)
            or (not rank_local and block != PACKED_BLOCK_TOKENS)
        ):
            raise ValueError(
                "Direct needs one aligned group matching router_hint_block_size"
            )
        # Never set spec.replicated_layout. Every rank has rows to store.
        if (single or rank_local) and config.replicated_layout is not (
            single and tp > 1
        ):
            mode = "Single-copy MLA" if single else "Rank-local Guard"
            raise ValueError(f"{mode} requires one matching {block}-token group")
        for name in ("guard_socket_path", "compatibility_digest"):
            if not isinstance(extra.get(name), str) or not extra[name]:
                raise ValueError(f"direct Guard requires {name}")
        self._manager = None
        self._worker = None

    def get_manager(self, offloading_parent):
        if self._manager is None:
            from .manager import DirectGuardManager

            self._manager = DirectGuardManager(self.config)
        return self._manager

    def get_worker(self, kv_caches):
        if self._worker is None:
            from .worker import DirectGuardWorker

            self._worker = DirectGuardWorker(self.config, kv_caches)
        return self._worker
