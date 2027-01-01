# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-local Guard lookup results. Only the scheduler updates them."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from .metadata import LOCAL, MISS, PENDING, REMOTE, Response


@dataclass(slots=True)
class RequestState:
    read_local: bool
    peer: Literal["allow", "only"] | None = None
    hint_id: str | None = None
    pending_hint: dict | None = None

    # A key goes from queued to inflight to either a hit or a miss.
    # PENDING allows a fresh query. peer_hits is always a subset of hits.
    queued: dict[bytes, None] = field(default_factory=dict)
    inflight: set[bytes] = field(default_factory=set)
    hits: set[bytes] = field(default_factory=set)
    peer_hits: set[bytes] = field(default_factory=set)
    misses: set[bytes] = field(default_factory=set)
    gate_misses: bool = False

    # Arrival touches can overlap queries. Charge each distinct key once.
    known: set[bytes] = field(default_factory=set)
    touched: dict[bytes, None] = field(default_factory=dict)
    finish_keys: dict[int, bytes] | None = None
    restored: set[bytes] | None = None
    load_failed: bool = False

    epoch: int = 0
    expires_at: float = 0.0
    retried_expiry: bool = False
    hit_retries_left: int = 8
    rechecks_left: int = 64
    rechecking: tuple[bytes, ...] = ()

    def stop_rechecks(self):
        self.rechecks_left = 0
        self.rechecking = ()

    def retry_late(self, keys):
        # Retry late worker replies and expired peer confirmations only once.
        if self.retried_expiry:
            self.misses.update(keys)
        else:
            self.retried_expiry = True
            self.forget_unused(keys)

    def forget_unused(self, keys):
        for key in keys:
            if (
                key not in self.hits
                and key not in self.misses
                and key not in self.queued
                and key not in self.inflight
                and key not in self.touched
            ):
                self.known.discard(key)

    def expire_hits(self):
        expired, self.hits = self.hits, set()
        # A hinted request can still hit entirely in local memory.
        if self.peer_hits:
            self.peer_hits.clear()
            self.retry_late(expired)
        elif self.hit_retries_left:
            self.hit_retries_left -= 1
            self.forget_unused(expired)
        else:
            self.misses.update(expired)

    def invalidate(self, changed: set[bytes], removed: bool) -> None:
        # Publication invalidates a miss. Only a query grants a hit.
        cached = self.hits if removed else self.misses
        overlaps = not cached.isdisjoint(changed)
        if removed and (
            not self.inflight.isdisjoint(changed) or (self.rechecking and overlaps)
        ):
            self.epoch += 1  # Reject replies sent before the withdrawal.
        if overlaps:
            expired = cached & changed
            cached.difference_update(expired)
            self.peer_hits.difference_update(expired)
            self.forget_unused(expired)

    def record(self, keys: tuple[bytes, ...], rows: list[int], renewal: bool) -> None:
        # RankQuorum validated the rows. Keep homogeneous batches in C.
        if self.read_local and rows.count(LOCAL) == len(keys):
            if not renewal:
                self.hits.update(keys)
            return
        if renewal:
            self.hits.clear()
        if rows.count(MISS) == len(keys):
            self.misses.update(keys)
            return
        for key, status in zip(keys, rows, strict=True):
            if status == LOCAL and self.read_local:
                self.hits.add(key)
            elif status == REMOTE and self.peer:
                self.hits.add(key)
                self.peer_hits.add(key)
            elif status == PENDING:
                if key not in self.touched:
                    self.known.discard(key)
            else:
                self.misses.add(key)


@dataclass(slots=True)
class PendingQuery:
    """A normal lookup adds observations. A renewal replaces an exact snapshot."""

    request_id: str
    state: RequestState
    keys: tuple[bytes, ...]
    epoch: int
    deadline: float
    renew_from: float | None = None

    def accept(
        self, reply: Response, clock: Callable[[], float], inventory_gate: bool
    ) -> None:
        state = self.state
        renewal = self.renew_from is not None
        if renewal:
            if not state.rechecking:
                return
            state.rechecking = ()
            if (
                state.queued
                or state.inflight
                or state.expires_at != self.renew_from
                or len(state.hits) != len(self.keys)
                or not state.hits.issuperset(self.keys)
            ):
                return
        else:
            state.inflight.difference_update(self.keys)
        if state.load_failed or reply.error is not None or self.epoch != state.epoch:
            state.forget_unused(self.keys)
            return

        deadline = self.deadline
        if reply.peer_expiry is not None and REMOTE in reply.statuses:
            deadline = min(deadline, reply.peer_expiry)
        if clock() >= deadline:
            if not renewal:
                state.retry_late(self.keys)
            return

        state.gate_misses = inventory_gate and state.hint_id is None
        # Only a renewal of the full set can extend its lifetime.
        if not renewal and state.hits:
            deadline = min(deadline, state.expires_at)
        state.expires_at = deadline
        state.record(self.keys, reply.statuses, renewal)
