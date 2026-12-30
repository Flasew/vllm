# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A native completion alone does not release GPU pages for reuse."""

import time
from dataclasses import dataclass, field

from vllm.v1.kv_offload.base import TransferResult


class GPUHazards:
    """A failed transfer can still touch both source and destination rows."""

    def __init__(self, agent, labels):
        self.agent, self.labels = agent, frozenset(labels)
        self.active = {}

    def observe(self, error):
        from kvcr.types import TransferError

        if not isinstance(error, TransferError):
            raise error
        if error.state not in ("uncertain", "quiesced"):
            raise ValueError("Unknown transfer hazard state")
        refs = []
        if error.destination_owner == "framework":
            refs.extend(error.destination_regions or ())
        owners = error.source_owners or {}
        for key, regions in (error.source_blocks or {}).items():
            if owners.get(key) == "framework":
                refs.extend(regions)
        if not refs:
            return
        indices = set()
        for ref in refs:
            if ref.end_point_name != self.agent or ref.label not in self.labels:
                raise RuntimeError("Unrecognized framework GPU hazard reference")
            indices.add(int(ref.element_index))
        if error.state == "uncertain":
            self.active.setdefault(error.op_handle, set()).update(indices)
        else:
            self.active.pop(error.op_handle, None)

    def blocks(self, indices):
        return any(not held.isdisjoint(indices) for held in self.active.values())


@dataclass
class IOJob:
    job_id: int
    kind: str
    request_id: str
    mapping: dict
    ready_event: object
    page_bytes: int
    submitted: float = field(default_factory=time.monotonic)
    expedited: bool = False
    failed: bool = False

    def __post_init__(self):
        self.pending_keys = set(self.mapping)
        self.unsent = list(self.mapping)

    def ready(self):
        if self.ready_event is not None and self.ready_event.query():
            self.ready_event = None
        return self.ready_event is None

    def try_result(self, hazards, visibility):
        if self.pending_keys or hazards.blocks(self.mapping.values()):
            return None
        if self.kind == "load":
            visibility.complete_reads()
        if self.failed:
            return TransferResult(self.job_id, False)
        return TransferResult(
            self.job_id,
            True,
            len(self.mapping) * self.page_bytes,
            time.monotonic() - self.submitted,
        )
