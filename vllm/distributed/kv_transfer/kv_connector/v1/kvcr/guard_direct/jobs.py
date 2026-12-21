# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-key API completion is distinct from safe GPU reservation release."""

import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field


class GPUHazards:
    """Keep the framework's pages reserved until a failed transfer quiesces."""

    def __init__(self, agent, labels):
        self.labels = frozenset(labels)
        self.agent = agent
        self.active = {}

    def observe(self, error):
        if error.state not in ("uncertain", "quiesced"):
            raise ValueError("Unknown transfer hazard state")
        regions = []
        if error.destination_owner == "framework":
            regions.extend(error.destination_regions or ())
        owners = error.source_owners or {}
        for key, refs in (error.source_blocks or {}).items():
            if owners.get(key) == "framework":
                regions.extend(refs)
        if not regions:
            return
        indices = set()
        for ref in regions:
            if ref.end_point_name != self.agent or ref.label not in self.labels:
                raise RuntimeError("Unrecognized framework GPU hazard reference")
            indices.add(int(ref.element_index))
        token = error.op_handle
        if error.state == "uncertain":
            self.active.setdefault(token, set()).update(indices)
        else:
            self.active.pop(token, None)

    def blocks(self, indices):
        return any(not held.isdisjoint(indices) for held in self.active.values())


@dataclass
class DirectResult:
    job_id: int
    success: bool
    transfer_size: int
    transfer_time: float
    kind: str
    failed_block_ids: tuple[int, ...] = ()
    failed_keys: tuple[bytes, ...] = ()


@dataclass
class IOJob:
    job_id: int
    kind: str
    request_id: str
    mapping: dict
    ready_event: object
    hint: object
    page_bytes: int
    submitted_ns: int = field(default_factory=time.monotonic_ns)
    ready_ns: int | None = None
    first_api_ns: int | None = None
    last_api_ns: int | None = None
    pending_keys: set = field(init=False)
    batches: dict = field(default_factory=dict)
    failed: set = field(default_factory=set)
    unsent: list = field(init=False)
    full_mapping: dict | None = None
    stripes: deque[dict] = field(default_factory=deque)
    exchanges: list[Future] = field(default_factory=list)
    exchange_failed: bool = False
    local_remaining: int = 0

    def __post_init__(self):
        self.pending_keys = set(self.mapping)
        self.unsent = list(self.mapping)

    def add_operation(self, handle, keys):
        keys = set(keys)
        if handle in self.batches or not keys <= self.pending_keys:
            raise ValueError("Invalid native batch ownership")
        self.batches[handle] = keys
        if self.first_api_ns is None:
            self.first_api_ns = time.monotonic_ns()

    def complete(self, handle, entries):
        remaining = self.batches.get(handle)
        if remaining is None or not set(entries) <= remaining:
            raise ValueError("Unknown/duplicate native completion key")
        for key, entry in entries.items():
            if not entry.success:
                self.failed.add(key)
            self.pending_keys.remove(key)
            remaining.remove(key)
        self.last_api_ns = time.monotonic_ns()
        if not remaining:
            del self.batches[handle]

    @property
    def successful(self):
        return len(self.mapping) - len(self.pending_keys) - len(self.failed)

    def try_result(self, hazards, visibility):
        """Release a vLLM job only after DMA and all local TP writes finish."""
        if self.pending_keys or self.batches or self.stripes:
            return None
        rows = self.full_mapping or self.mapping
        if hazards.blocks(rows.values()) or any(not f.done() for f in self.exchanges):
            return None
        if self.full_mapping is None and self.kind == "load":
            visibility.complete_reads()
        # Inspect every future so a rank failure never masks a transport error.
        for future in self.exchanges:
            if not future.result():
                self.exchange_failed = True
        failed = rows if self.exchange_failed else self.failed
        return DirectResult(
            self.job_id,
            not failed,
            self.successful * self.page_bytes,
            (time.monotonic_ns() - self.submitted_ns) / 1e9,
            self.kind,
            tuple(sorted({rows[k] for k in failed})) if self.kind == "load" else (),
            tuple(k for k in rows if k in failed) if failed else (),
        )
