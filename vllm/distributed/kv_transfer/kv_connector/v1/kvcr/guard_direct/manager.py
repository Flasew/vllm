# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side metadata. The workers own storage and transfer lifetimes."""

from collections import deque
from dataclasses import dataclass, field
from itertools import islice
from time import monotonic
from uuid import uuid4

import msgspec

from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingManager,
    PrepareStoreOutput,
    RequestOffloadingContext,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from .metadata import LOCAL, PENDING, REMOTE, RankQuorum, query_rows
from .spec import DirectSpec


@dataclass(slots=True)
class _RequestState:
    read_local: bool
    peer: str | None = None
    peer_hits: set[bytes] = field(default_factory=set)
    hits: set[bytes] = field(default_factory=set)
    misses: set = field(default_factory=set)
    queued: dict = field(default_factory=dict)
    inflight: set = field(default_factory=set)
    touched: dict = field(default_factory=dict)
    known: set = field(default_factory=set)
    pending_hint: dict | None = None
    hint_id: str | None = None
    load_failed: bool = False
    observations_expire_at: float = 0.0
    epoch: int = 0
    retried_expiry: bool = False
    hit_retries_left: int = 8
    gate_misses: bool = False
    rechecks_left: int = 64
    rechecking: bool = False

    def expire(self, keys):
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


class DirectGuardManager(OffloadingManager):
    def __init__(self, config, *, client=None, clock=None):
        self.config = config
        extra = config.extra_config
        self._clock = clock if clock is not None else monotonic
        self._max_requests = int(extra.get("metadata_max_requests", 4096))
        self._max_keys = int(extra.get("metadata_max_keys_per_request", 65536))
        self._query_batch_keys = int(extra.get("metadata_query_batch_keys", 32768))
        if min(self._max_requests, self._max_keys) <= 0:
            raise ValueError("metadata bounds must be positive")
        if not 1 <= self._query_batch_keys <= 65536:
            raise ValueError("metadata_query_batch_keys must be in [1, 65536]")
        ttl = extra.get("metadata_status_ttl_ms", 5000)
        if type(ttl) is not int or not 1 <= ttl <= 5000:
            raise ValueError("metadata_status_ttl_ms must be an integer in [1, 5000]")
        self._status_ttl = ttl / 1000
        self._refresh_on_finish = extra.get("direct_refresh_on_finish", False)
        if type(self._refresh_on_finish) is not bool:
            raise ValueError("direct_refresh_on_finish must be a boolean")
        threshold = extra.get("direct_refresh_on_arrival_min_blocks", 0)
        if type(threshold) is not int or not 0 <= threshold <= self._max_keys:
            raise ValueError("direct_refresh_on_arrival_min_blocks outside key budget")
        self._arrival_min_blocks = threshold
        if client is None:
            client = RankQuorum(
                config, max_pending=int(extra.get("metadata_max_pending", 1024))
            )
        self._client = client
        self._requests: dict[str, _RequestState] = {}
        self._queries = {}  # Pending reply ID -> query context, or None for a barrier.
        self._rechecks = {}  # Optional work never keeps the engine alive.
        self._finishes = deque()
        self._events = []
        self._poll_id = None
        self._inventory_gate = bool(extra.get("metadata_inventory_gate"))
        self._local_ready = set()
        self._initial_inventory = self._inventory_gate and extra.get(
            "direct_persistent", False
        )
        self._active_stores = 0
        self._post_store_poll = False
        self._closed = False

    def _state(self, req_context):
        if self._closed:
            raise RuntimeError("direct manager is closed")
        rid = req_context.req_id
        state = self._requests.get(rid)
        if state is not None:
            return state
        if len(self._requests) + len(self._finishes) >= self._max_requests:
            raise BufferError("direct metadata request bound exceeded")
        tiers = req_context.load_tier_filter
        state = _RequestState(tiers.allows(Medium.CPU, Locality.LOCAL))
        if req_context.kv_hints is not None and self._client.remote:
            hint = msgspec.to_builtins(req_context.kv_hints)
            if tiers.allows(Medium.CPU, Locality.REMOTE):
                state.peer = "allow" if state.read_local else "only"
            # A cancelled job may still drain after vLLM reuses its ID.
            state.hint_id = f"direct-{uuid4().hex}"
            state.pending_hint = hint
        # Standalone prefetch may finish between any two requests. A poll
        # from an earlier request cannot establish that a key is absent.
        state.gate_misses = self._inventory_gate and not self._client.remote
        self._requests[rid] = state
        return state

    def _expire_observations(self, state):
        if state.hits and self._clock() >= state.observations_expire_at:
            expired, state.hits = state.hits, set()
            # A hint can allow peer reads even if every hit was local.
            if state.peer_hits:
                state.peer_hits.clear()
                state.expire(expired)
            elif state.hit_retries_left:
                state.hit_retries_left -= 1
                state.forget_unused(expired)
            else:
                state.misses.update(expired)

    def lookup(self, key, req_context):
        state = self._state(req_context)
        if (
            state.rechecking
            and state.hits
            and self._clock() >= state.observations_expire_at
        ):
            # vLLM may have counted earlier keys during this same scan.
            # If a queued reply invalidates one, force a fresh prefix scan.
            previous = state.hits.copy()
            self._drain()
            if not previous <= state.hits:
                return LookupResult.RETRY
        self._expire_observations(state)
        if state.load_failed or key in state.misses:
            return LookupResult.MISS
        if not state.read_local and not state.peer:
            return LookupResult.MISS
        if self._initial_inventory:
            return LookupResult.RETRY
        # vLLM keeps scanning on RETRY. Recompute an untracked suffix.
        if key not in state.known and (
            len(state.known) >= self._max_keys
            or (
                state.gate_misses and not state.hint_id and key not in self._local_ready
            )
        ):
            return LookupResult.MISS
        if key in state.hits:
            return LookupResult.HIT
        if key not in state.inflight:
            state.known.add(key)
            state.queued[key] = None
        return LookupResult.RETRY

    def get_load_source(self, key, req_context):
        state = self._requests.get(req_context.req_id)
        if state and not state.load_failed:
            self._expire_observations(state)
            if key in state.hits:
                return (
                    CacheHitSource.P2P
                    if key in state.peer_hits
                    else CacheHitSource.HOST
                )
        return CacheHitSource.EXTERNAL_UNSPECIFIED

    def mark_load_failure(self, request_id):
        state = self._requests.get(request_id)
        if state:
            state.load_failed = True
            state.hits.clear()
            state.peer_hits.clear()
            state.misses.clear()
            state.queued.clear()
            state.known.intersection_update(state.inflight | state.touched.keys())

    def on_new_request(self, req_context):
        state = self._state(req_context)
        if self._arrival_min_blocks:
            from .refresh import arrival_prefix

            prefix = arrival_prefix(req_context, state, self)
            if prefix:
                self.touch(prefix, req_context)
        return RequestOffloadingContext()

    def prepare_load(self, keys, req_context):
        state = self._state(req_context)
        if state.load_failed:
            raise ValueError("cannot load a quarantined request")
        state.rechecks_left = 0
        return DirectSpec(tuple(keys), state.hint_id or req_context.req_id)

    def prepare_store(self, keys, req_context, *, trigger):
        keys = list(keys)
        if state := self._requests.get(req_context.req_id):
            state.rechecks_left = 0
        if self._inventory_gate:
            self._drain()
            if keys:
                self._active_stores += 1
        return PrepareStoreOutput(keys, DirectSpec(tuple(keys), req_context.req_id), [])

    def complete_store(self, keys, req_context, *, trigger, success=True):
        if self._inventory_gate and keys:
            if not self._active_stores:
                raise RuntimeError("Unpaired direct store completion")
            self._active_stores -= 1
            if not self._active_stores:
                self._post_store_poll = True  # Even a failed store can evict a row.

    def touch(self, keys, req_context):
        state = self._state(req_context)
        keys = dict.fromkeys(keys)
        if len(state.known) + len(keys.keys() - state.known) > self._max_keys:
            raise BufferError("direct metadata key bound exceeded")
        state.known.update(keys)
        state.touched.update(keys)

    def on_request_finished(self, req_context):
        rid = req_context.req_id
        state = self._requests.pop(rid, None)
        if state is None:
            return
        prefix = ()
        if self._refresh_on_finish and not state.load_failed:
            from .refresh import completed_prefix

            prefix = completed_prefix(req_context, self._max_keys)
        if state.hint_id or prefix:
            self._finishes.append((state.hint_id or rid, state.pending_hint, prefix))

    def _recheck_waiters(self):
        # Under load, the next slot can open long after the lookup TTL.
        # Spend at most one normal batch of keys per step on deferred hits.
        # Bound outstanding checks too, even when workers stop replying.
        now = self._clock()
        budget = self._query_batch_keys
        for rid, state in self._requests.items():
            if len(self._rechecks) >= 8:
                break
            if (
                not state.hits
                or state.rechecking
                or not state.rechecks_left
                or state.queued
                or state.inflight
                or state.hint_id
                or len(state.hits) > budget
                or not 0 < state.observations_expire_at - now <= self._status_ttl / 2
            ):
                continue
            keys = tuple(state.hits)
            qid = self._client.request("query", rid, keys, peer=None)
            state.rechecking = True
            state.rechecks_left -= 1
            budget -= len(keys)
            query = (rid, state, keys, state.epoch, now + self._status_ttl)
            self._rechecks[qid] = query, state.observations_expire_at

    def _accept_query(self, query, response):
        rid, state, keys, epoch, deadline = query
        state.inflight.difference_update(keys)
        if (
            self._requests.get(rid) is not state
            or state.load_failed
            or response.error is not None
            or epoch != state.epoch
        ):
            state.forget_unused(keys)
            return
        rows = query_rows(response, len(keys))
        if self._clock() >= deadline:
            state.expire(keys)
            return
        # The first query reply carries inventory from every rank.
        state.gate_misses = self._inventory_gate
        if state.hits:
            deadline = min(deadline, state.observations_expire_at)
        state.observations_expire_at = deadline
        if state.read_local and not state.hits and rows.count(LOCAL) == len(keys):
            state.hits.update(keys)
            return
        for key, status in zip(keys, rows, strict=True):
            if status == PENDING:
                continue
            if status == REMOTE and state.peer:
                state.hits.add(key)
                state.peer_hits.add(key)
            elif status == LOCAL and state.read_local:
                state.hits.add(key)
            else:
                state.misses.add(key)
                state.hits.discard(key)
        state.forget_unused(keys)

    def _inventory_event(self, event):
        keys, removed = event["keys"], event["removed"]
        if self._inventory_gate:
            if removed:
                self._local_ready.difference_update(keys)
            else:
                self._local_ready.update(keys)
        changed = set(keys)
        for state in self._requests.values():
            if removed and not state.inflight.isdisjoint(changed):
                state.epoch += 1
            # A publication invalidates a miss. Only a new query grants a hit.
            cached = state.hits if removed else state.misses
            if cached.isdisjoint(changed):
                continue
            expired = cached & changed
            cached.difference_update(expired)
            state.peer_hits.difference_update(expired)
            state.forget_unused(expired)
        if self.config.enable_kv_cache_events and not event.get("recovered"):
            self._events.append(
                OffloadingEvent(
                    keys, Medium.CPU, removed, ownership="kvcr", removal_expected=True
                )
            )

    def _drain(self):
        for reply in self._client.drain():
            if self._initial_inventory and not self._client.inventory_complete:
                # Even requests queued during startup must query the workers.
                self._inventory_gate = False
                for state in self._requests.values():
                    state.gate_misses = False
            if reply.id == self._poll_id:
                self._poll_id = None
            query = self._queries.pop(reply.id, None)
            if reply.id in self._rechecks:
                query, previous = self._rechecks.pop(reply.id)
                rid, state, keys, epoch, deadline = query
                state.rechecking = False
                # A withdrawal or foreground retry supersedes this check.
                # Replace the old answer only if it is still exactly the
                # one we checked. Never extend it on inventory alone.
                if (
                    self._requests.get(rid) is state
                    and state.epoch == epoch
                    and state.observations_expire_at == previous
                    and not (state.inflight or state.queued or state.load_failed)
                    and reply.error is None
                    and self._clock() < deadline
                    and len(state.hits) == len(keys)
                    and state.hits.issuperset(keys)
                ):
                    state.hits.clear()
                else:
                    query = None
            if query is not None:
                self._accept_query(query, reply)
            for event in reply.events:
                self._inventory_event(event)
            if reply.error is not None:
                raise RuntimeError(f"direct worker metadata error: {reply.error}")
            self._initial_inventory = False

    def _control(self, *args, **kwargs):
        self._queries[self._client.request(*args, **kwargs)] = None

    def _submit_request(self, rid, state):
        native = state.hint_id or rid
        if state.pending_hint is not None:
            self._control("hint", native, hint=state.pending_hint)
            state.pending_hint = None
        if state.queued:
            keys = tuple(islice(state.queued, self._query_batch_keys))
            deadline = self._clock() + self._status_ttl
            qid = self._client.request("query", native, keys, peer=state.peer)
            self._queries[qid] = (rid, state, keys, state.epoch, deadline)
            state.inflight.update(keys)
            for key in keys:
                del state.queued[key]
        if state.touched:
            keys = tuple(state.touched)
            self._control("touch", rid, keys)
            state.touched.clear()
            state.forget_unused(keys)

    def on_schedule_end(self, context):
        if self._closed:
            return
        self._drain()
        try:
            # Finish old request generations first. Never replay an accepted hint.
            while self._finishes:
                rid, pending, prefix = self._finishes[0]
                if pending is not None:
                    self._control("hint", rid, hint=pending)
                    self._finishes[0] = (rid, None, prefix)
                self._control("finish", rid, prefix)
                self._finishes.popleft()
            for rid, state in self._requests.items():
                self._submit_request(rid, state)
            if self._poll_id is None:
                self._poll_id = self._client.request("poll")
                if self._initial_inventory or self._post_store_poll:
                    self._queries[self._poll_id] = None
                    self._post_store_poll = False
            self._recheck_waiters()
        except BufferError:
            pass  # Retry unsent work after the transport drains.
        self._client.flush()
        self._drain()

    def take_events(self):
        events, self._events = self._events, []
        return events

    def has_pending_work(self):
        if self._closed:
            return False
        if self._finishes or self._post_store_poll or self._queries:
            return True
        return any(
            s.queued or s.touched or s.pending_hint is not None
            for s in self._requests.values()
        )

    def shutdown(self):
        if not self._closed:
            self._closed = True
            self._client.close()
            self._requests.clear()
            self._queries.clear()
            self._rechecks.clear()
            self._finishes.clear()
            self._events.clear()
