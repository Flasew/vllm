# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side metadata. The workers own storage and transfer lifetimes."""

from collections import deque
from dataclasses import dataclass, field
from itertools import islice
from time import monotonic
from typing import TYPE_CHECKING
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
    make_offload_key,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from .layout import BlockPositions, validate_page_span
from .metadata import RankQuorum, query_rows
from .placement import owner, router_hash
from .spec import DirectSpec

if TYPE_CHECKING:
    from kvcr.hints.readiness import RequestReadiness

_LOCAL_HIT = ("HIT", "LOCAL_G2")
_REMOTE_HIT = ("FETCHABLE", "REMOTE_G2")
_READY = (_LOCAL_HIT, _REMOTE_HIT)


@dataclass(slots=True)
class _RequestState:
    read_local: bool
    read_remote: bool
    statuses: dict = field(default_factory=dict)
    granted: set = field(default_factory=set)  # Hinted hits in this scheduler step.
    misses: set = field(default_factory=set)
    queued: dict = field(default_factory=dict)
    inflight: set = field(default_factory=set)
    deferred_requery: set = field(default_factory=set)
    touched: dict = field(default_factory=dict)
    known: set = field(default_factory=set)
    pending_hint: dict | None = None
    readiness: "RequestReadiness | None" = None
    positions: BlockPositions | None = None
    hint_id: str | None = None
    load_failed: bool = False
    observations_expire_at: float = 0.0

    def forget_unused(self, keys):
        for key in keys:
            if (
                key not in self.statuses
                and key not in self.misses
                and key not in self.queued
                and key not in self.inflight
                and key not in self.touched
            ):
                self.known.discard(key)
                if self.positions:
                    self.positions.release(key)

    def invalidate_remote(self, keys, current=()):
        # Requery only after draining any response from the previous generation.
        for key in keys:
            if key in self.inflight:
                self.deferred_requery.add(key)
            if self.statuses.get(key, (None, None))[1] == "REMOTE_G2":
                del self.statuses[key]
            elif key not in self.misses:
                continue
            self.misses.discard(key)
            if key not in self.inflight and key not in current:
                self.queued[key] = None

    def permits_remote(self, key):
        return (
            self.read_remote
            and self.positions is not None
            and self.positions.allows(key)
            and self.readiness is not None
            and self.readiness.allows(router_hash(key))
        )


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
        self._rank_local = extra.get("direct_rank_local", False)
        sharded = self._rank_local or extra.get("direct_mla_single")
        self._shards = config.parallel.world_size if sharded else 1
        if client is None:
            client = RankQuorum(
                config, max_pending=int(extra.get("metadata_max_pending", 1024))
            )
        self._client = client
        self._requests: dict[str, _RequestState] = {}
        self._queries = {}  # Pending reply ID -> query context, or None for a barrier.
        self._finishes = deque()
        self._events = []
        self._poll_id = None
        self._epoch = 0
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
        if state is None:
            if len(self._requests) >= self._max_requests:
                raise BufferError("direct metadata request bound exceeded")
            tiers = req_context.load_tier_filter
            state = _RequestState(
                tiers.allows(Medium.CPU, Locality.LOCAL),
                tiers.allows(Medium.CPU, Locality.REMOTE),
            )
            self._requests[rid] = state
        if not state.hint_id and req_context.kv_hints is not None:
            hint = msgspec.to_builtins(req_context.kv_hints)
            try:
                from kvcr.hints.readiness import RequestReadiness
            except ImportError:
                pass  # No peer confirmation. Keep forwarding independent hints.
            else:
                state.readiness = RequestReadiness.from_hint(hint, self._max_keys)
            if state.readiness is not None:
                block = validate_page_span(self.config, required=True)
                state.positions = BlockPositions(block, self._max_keys)
            # A cancelled job may still drain after vLLM reuses its ID.
            state.hint_id = f"direct-{uuid4().hex}"
            state.pending_hint = hint
        return state

    def _expire_observations(self, state):
        if state.statuses and self._clock() >= state.observations_expire_at:
            expired, state.statuses = state.statuses, {}
            state.forget_unused(expired)

    def _remote_observation_deadline(
        self, state, proof, status, expires_at, current_keys, key
    ):
        readiness = state.readiness
        if readiness is None:
            return None
        rank = None if self._rank_local else owner(key, self._shards)
        revision = readiness.revision
        until = readiness.deadline(
            status,
            proof,
            owner=rank,
            width=self._shards,
            now=self._clock(),
            max_age=self._status_ttl,
        )
        if revision != readiness.revision:
            # An old reply may still be in flight after the sender restarts.
            keys = state.misses | state.statuses.keys() | state.inflight
            if rank is not None and self._shards > 1:
                keys = {k for k in keys if owner(k, self._shards) == rank}
            state.invalidate_remote(keys, set(current_keys))
        if until is None:
            return None
        until = min(until, expires_at)
        return until if until > self._clock() else None

    def lookup(self, key, req_context):
        state = self._state(req_context)
        if state.load_failed or key in state.misses:
            return LookupResult.MISS
        self._expire_observations(state)
        if key not in state.known and len(state.known) >= self._max_keys:
            raise BufferError("direct metadata key bound exceeded")
        if not state.read_local and not (state.read_remote and state.readiness):
            return LookupResult.MISS
        if self._initial_inventory:
            return LookupResult.RETRY
        if self._inventory_gate and not state.hint_id and key not in self._local_ready:
            return LookupResult.MISS
        if state.positions:
            state.positions.observe(key, req_context.get_offload_key_position(key))
        row = state.statuses.get(key)
        if row in _READY:
            if row == _REMOTE_HIT and not state.permits_remote(key):
                return LookupResult.MISS
            if state.positions:
                state.granted.add(key)
            return LookupResult.HIT
        if state.granted:
            state.granted.discard(key)
        if key not in state.inflight:
            state.known.add(key)
            state.queued[key] = None
        return LookupResult.RETRY

    def get_load_source(self, key, req_context):
        state = self._requests.get(req_context.req_id)
        if state and not state.load_failed:
            self._expire_observations(state)
            row = state.statuses.get(key)
            if row == _LOCAL_HIT:
                return CacheHitSource.HOST
            if row == _REMOTE_HIT and state.permits_remote(key):
                return CacheHitSource.P2P
        return CacheHitSource.EXTERNAL_UNSPECIFIED

    def mark_load_failure(self, request_id):
        state = self._requests.get(request_id)
        if state:
            state.load_failed = True
            state.deferred_requery.clear()
            state.statuses.clear()
            state.misses.clear()
            state.queued.clear()
            state.known.intersection_update(state.inflight | state.touched.keys())

    def on_new_request(self, req_context):
        state = self._state(req_context)
        if self._arrival_min_blocks:
            self._refresh_arrival(req_context, state)
        return RequestOffloadingContext()

    def _refresh_arrival(self, ctx, state):
        """Touch only a contiguous published prompt prefix before scheduling."""
        if not self._inventory_gate or self._initial_inventory or not state.read_local:
            return
        if state.hint_id or state.load_failed or state.known:
            return
        scheduler = getattr(ctx, "_scheduler", None)
        if scheduler is None or not scheduler._offloading_enabled:
            return
        if not scheduler.access_mode.can_read:
            return
        status = scheduler._req_status.get(ctx.req_id)
        if not status or status.req_context is not ctx:
            return
        req, cfg = status.req, status.config
        if status.finished_signaled or status.load_failed or req.is_finished():
            return
        if req.resumable or req.skip_reading_external_kv:
            return
        if len(cfg.kv_group_configs) != 1 or cfg.num_hash_lookahead_tokens:
            return
        group = cfg.kv_group_configs[0]
        stride = group.hashes_per_chunk
        if group.requires_cow_source or group.sliding_window_size_in_chunks is not None:
            return
        if stride <= 0 or stride * cfg.tokens_per_hash != group.tokens_per_chunk:
            return
        if group.tokens_per_chunk != group.tokens_per_block:
            return
        limit = req.num_prompt_tokens
        if status.max_load_tokens is not None:
            limit = min(limit, status.max_load_tokens)
        pages = min(limit // group.tokens_per_chunk, len(req.block_hashes) // stride)
        if not self._arrival_min_blocks <= pages <= self._max_keys:
            return
        prefix = []
        for i in range(stride - 1, pages * stride, stride):
            key = make_offload_key(req.block_hashes[i], group.group_idx)
            if key not in self._local_ready:
                break
            prefix.append(key)
        if len(prefix) >= self._arrival_min_blocks:
            self.touch(prefix, ctx)

    def prepare_load(self, keys, req_context):
        state = self._state(req_context)
        if state.load_failed:
            raise ValueError("cannot load a quarantined request")
        keys, local = tuple(keys), []
        stale = False
        if state.positions:
            self._expire_observations(state)
            for i, key in enumerate(keys):
                pair = state.statuses.get(key)
                if pair == _LOCAL_HIT:
                    local.append(i)
                elif pair is None and key in state.granted:
                    # Fail the allocated load on every rank if a grant expired.
                    stale = True
                elif pair != _REMOTE_HIT or not state.permits_remote(key):
                    raise ValueError("load key lacks confirmed remote or local READY")
        return DirectSpec(
            keys, state.hint_id or req_context.req_id, tuple(local), stale=stale
        )

    def prepare_store(self, keys, req_context, *, trigger):
        keys = list(keys)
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

    def _completed_prefix(self, ctx, state):
        if not self._refresh_on_finish or not state or state.load_failed:
            return ()
        positions = ctx._offload_key_positions
        if not positions or len(positions) > self._max_keys:
            return ()
        computed, inflight = ctx.num_computed_tokens, ctx.num_in_flight_tokens
        prompt, total = ctx.num_prompt_tokens, ctx.num_tokens
        if any(
            type(n) is not int or n < 0 for n in (computed, inflight, prompt, total)
        ):
            return ()
        limit = min(computed - inflight, max(prompt, total - 1))
        prefix = [k for k, end in positions.items() if 0 < end <= limit]
        return tuple(sorted(prefix, key=positions.__getitem__))

    def on_request_finished(self, req_context):
        if len(self._finishes) >= self._max_requests:
            raise BufferError("direct finish queue bound exceeded")
        rid = req_context.req_id
        state = self._requests.pop(rid, None)
        pending = state.pending_hint if state else None
        native = state.hint_id if state else None
        self._finishes.append(
            (native or rid, pending, self._completed_prefix(req_context, state))
        )

    def _accept_query(self, query, response):
        rid, state, keys, epoch, deadline = query
        state.inflight.difference_update(keys)
        if self._requests.get(rid) is not state or state.load_failed:
            state.forget_unused(keys)
            return
        deferred = state.deferred_requery.intersection(keys)
        if deferred:
            state.deferred_requery.difference_update(deferred)
            state.queued.update(dict.fromkeys(k for k in keys if k in deferred))
        if response.error is not None or epoch != self._epoch:
            state.forget_unused(keys)
            return
        # Use the same wire contract for the merged reply and individual ranks.
        rows = query_rows(
            response, len(keys), state.read_remote and bool(state.hint_id)
        )
        # A complete local batch shares one immutable status and query deadline.
        if (
            state.read_local
            and not state.statuses
            and not deferred
            and response.statuses.count(list(_LOCAL_HIT)) == len(keys)
            and self._clock() < deadline
        ):
            state.statuses = dict.fromkeys(keys, _LOCAL_HIT)
            state.observations_expire_at = deadline
            return
        for key, ((status, tier), proof) in zip(keys, rows, strict=True):
            if key in deferred or self._clock() >= deadline:
                continue
            until = deadline
            if status == "FETCHABLE" or (status == "MISS" and proof is not None):
                until = self._remote_observation_deadline(
                    state, proof, status, deadline, keys, key
                )
                if until is None:
                    continue
            if (
                status == "MISS"
                or (tier == "LOCAL_G2" and not state.read_local)
                or (tier == "REMOTE_G2" and not state.permits_remote(key))
            ):
                state.misses.add(key)
                state.statuses.pop(key, None)
            else:
                if state.statuses:
                    until = min(state.observations_expire_at, until)
                state.observations_expire_at = until
                state.statuses[key] = (status, tier)
        state.forget_unused(keys)

    def _inventory_event(self, event):
        tier, keys, removed = event["tier"], event["keys"], event["removed"]
        if (
            tier not in ("LOCAL_G2", "G3")
            or type(removed) is not bool
            or not all(isinstance(k, bytes) for k in keys)
        ):
            raise ValueError("invalid inventory event")
        if self._inventory_gate and tier == "LOCAL_G2":
            if removed:
                self._local_ready.difference_update(keys)
            else:
                self._local_ready.update(keys)
        if removed:
            self._epoch += 1
            for state in self._requests.values():
                for key in keys:
                    state.statuses.pop(key, None)
                state.forget_unused(keys)
        if self.config.enable_kv_cache_events and not event.get("recovered"):
            medium = Medium.CPU if tier == "LOCAL_G2" else Medium.STORAGE
            publication = OffloadingEvent(
                list(keys), medium, removed, ownership="kvcr", removal_expected=True
            )
            self._events.append(publication)

    def _drain(self):
        for reply in self._client.drain():
            if reply.id == self._poll_id:
                self._poll_id = None
            query = self._queries.pop(reply.id, None)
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
            # Independent hint actions still run for local-only requests.
            scope = native if state.read_remote else rid
            qid = self._client.request("query", scope, keys)
            self._queries[qid] = (rid, state, keys, self._epoch, deadline)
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
        for state in self._requests.values():
            state.granted.clear()
            self._expire_observations(state)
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
            self._finishes.clear()
            self._events.clear()
