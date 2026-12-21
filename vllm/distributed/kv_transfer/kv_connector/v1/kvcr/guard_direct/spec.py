# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Out-of-tree pinned vLLM spec; no framework CPU data allocation."""

import mmap
from dataclasses import dataclass

from vllm.v1.kv_offload.base import LoadStoreSpec, OffloadingSpec

from .hint_scope import validate_hint_block_size
from .metrics import metric_definitions
from .placement import GIB, INSTANCE_MODE, MAX_HOST_GIB, from_config


@dataclass
class DirectSpec(LoadStoreSpec):
    keys: tuple[bytes, ...]
    request_id: str
    hint: dict | None = None
    prefetch: bool = False
    local_only: tuple[int, ...] = ()


class KVCRDirectGuardSpec(OffloadingSpec):
    @classmethod
    def build_metric_definitions(cls, extra_config):
        return metric_definitions(extra_config)

    def __init__(self, config):
        super().__init__(config)
        extra = self.extra_config
        parallel = config.parallel
        tp = from_config(parallel)
        if (
            any(
                getattr(parallel, name) != 1
                for name in ("pp_size", "pcp_size", "dcp_size", "data_parallel_size")
            )
            or ("direct_private_base" in extra) != INSTANCE_MODE
            or len(extra.get("control_ports", ())) != (1 if INSTANCE_MODE else tp)
        ):
            raise ValueError(
                "Direct requires DP1/PP1/PCP1/DCP1 and matching control topology"
            )
        if self.blocks_per_chunk != 1:
            raise ValueError("direct Guard requires blocks_per_chunk=1")
        if config.canonical_layout:
            raise ValueError(
                "direct Guard requires canonical_layout=False "
                "for certified packed pages"
            )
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
        if type(single) is not bool:
            raise ValueError("direct_mla_single must be a boolean")
        rank_local = extra.get("direct_rank_local", False)
        if type(rank_local) is not bool:
            raise ValueError("direct_rank_local must be a boolean")
        if rank_local and (single or "direct_private_base" not in extra):
            raise ValueError("Rank-local Guard requires its own single endpoint")
        block_size = validate_hint_block_size(config, required=single or rank_local)
        if rank_local and (
            config.replicated_layout or self.tokens_per_block != (block_size,)
        ):
            raise ValueError("Rank-local Guard requires one sharded KV group")
        # Leave spec.replicated_layout false. vLLM otherwise suppresses
        # submit_store on the other ranks, which also own rows in this layout.
        if single and (
            config.replicated_layout is not True
            or self.tokens_per_block != (block_size,)
        ):
            raise ValueError(
                f"Single-copy MLA requires one replicated {block_size}-token group"
            )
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
