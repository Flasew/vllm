# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Queue lookups during scheduling and accept worker replies between steps.

The manager owns message ordering, replica inventory and publication events.
Each request owns its observations. Workers keep the actual pages alive.
"""

from collections import Counter, deque
from time import monotonic
from uuid import uuid4

import msgspec

from vllm.v1.kv_offload.base import (
    CommittedHits,
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingManager,
    PrepareStoreOutput,
    RequestOffloadingContext,
    StepResult,
    StoreTrigger,
    TierFilter,
)
from vllm.v1.kv_offload.config import get_bool_option
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from .metadata import RankQuorum
from .refresh import arrival_prefix, completed_prefix
from .request import PendingQuery, RequestState
from .spec import DirectSpec


class DirectGuardManager(OffloadingManager):
    def __init__(self, config, *, client=None, clock=None):
        self.config = config
        extra = config.extra_config
        self._clock = monotonic if clock is None else clock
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
        self._refresh_on_finish = get_bool_option(
            extra, "direct_refresh_on_finish", False
        )
        threshold = extra.get("direct_refresh_on_arrival_min_blocks", 0)
        if type(threshold) is not int or not 0 <= threshold <= self._max_keys:
            raise ValueError("direct_refresh_on_arrival_min_blocks outside key budget")
        self._arrival_min_blocks = threshold
        if client is None:
            client = RankQuorum(
                config, max_pending=int(extra.get("metadata_max_pending", 1024))
            )
        self._client = client
        self._requests: dict[str, RequestState] = {}
        # Only foreground queries and control acknowledgements keep vLLM busy.
        self._queries: dict[int, PendingQuery | None] = {}
        self._rechecks: dict[int, PendingQuery] = {}
        self._finishes = deque()
        self._events = []
        # The event tracker assigns each lookup/store a CPU-primary residency.
        # Direct has no primary. Keep the payload until Guard has reported stores.
        self._event_refs = (
            Counter()
            if config.enable_kv_cache_events and extra.get("self_describing_kv_events")
            else None
        )
        self._unpolled_writes: list[bytes] = []
        self._polled_writes: list[bytes] = []
        self._poll_id = None
        self._inventory_gate = bool(extra.get("metadata_inventory_gate"))
        self._local_ready = set()
        self._initial_inventory = self._inventory_gate and extra.get(
            "direct_persistent", False
        )
        self._active_stores = 0
        self._post_store_poll = False
        self._closed = False

    def _state(self, req_context) -> RequestState:
        if self._closed:
            raise RuntimeError("direct manager is closed")
        rid = req_context.req_id
        state = self._requests.get(rid)
        if state is not None:
            return state
        if len(self._requests) + len(self._finishes) >= self._max_requests:
            raise BufferError("direct metadata request bound exceeded")
        tiers = req_context.load_tier_filter
        state = RequestState(tiers.allows(Medium.CPU, Locality.LOCAL))
        if req_context.kv_hints is not None and self._client.remote:
            if tiers.allows(Medium.CPU, Locality.REMOTE):
                state.peer = "allow" if state.read_local else "only"
            # A cancelled job may still drain after vLLM reuses its ID.
            state.hint_id = f"direct-{uuid4().hex}"
            state.pending_hint = msgspec.to_builtins(req_context.kv_hints)
        # A previous request's poll can predate a standalone prefetch.
        state.gate_misses = self._inventory_gate and not self._client.remote
        self._requests[rid] = state
        return state

    def _expire_observations(self, state: RequestState, key: bytes) -> bool:
        """Return whether vLLM must restart its prefix scan."""
        if not state.hits or self._clock() < state.expires_at:
            return False
        rescan = len(state.hits) > 1 or key not in state.hits
        if state.rechecking:
            # The first lookup may precede the end-of-step drain. A withdrawal
            # must restart the scan even if the next key would end it with MISS.
            previous = state.rechecking
            self._drain()
            if self._clock() < state.expires_at:
                return not state.hits.issuperset(previous)
            if not state.hits:
                return True
        state.expire_hits()
        return rescan

    def lookup(self, keys, req_context, *, record_sync=True):
        if not keys:
            return []
        state = self._state(req_context)
        hit, miss, retry = LookupResult.HIT, LookupResult.MISS, LookupResult.RETRY
        tiers = req_context.load_tier_filter
        local = state.read_local and tiers.allows(Medium.CPU, Locality.LOCAL)
        peer = state.peer and tiers.allows(Medium.CPU, Locality.REMOTE)
        if state.load_failed or not (local or peer):
            return [miss] * len(keys)
        if self._initial_inventory:
            return [retry] * len(keys)

        # Apply expiry once per batch. A withdrawal during a scan also
        # invalidates any samples vLLM collected earlier in the same walk.
        rescan = self._expire_observations(state, keys[0])
        if (
            not rescan
            and local
            and (peer or not state.peer_hits)
            and self._event_refs is None
            and state.hits.issuperset(keys)
        ):
            return [hit] * len(keys)
        results = []
        for key in keys:
            if key in state.hits:
                ready = peer if key in state.peer_hits else local
                results.append(hit if ready else miss)
                if ready and self._event_refs is not None:
                    self._event_refs.setdefault(key, 0)
                continue
            if key in state.misses:
                results.append(miss)
                continue
            if key not in state.known and (
                len(state.known) >= self._max_keys
                or (state.gate_misses and key not in self._local_ready)
            ):
                results.append(miss)
                continue
            # Defer IPC to on_schedule_end. Repeated keys share a single query.
            if key not in state.inflight and len(state.queued) < self._query_batch_keys:
                state.known.add(key)
                state.queued[key] = None
            results.append(retry)
        return [retry] * len(keys) if rescan else results

    def commit_hits(self, keys, positions, req_context):
        # No scheduler-side pins to release. Guard acquires the pages at load.
        state = self._requests.get(req_context.req_id)
        if not keys or not state or state.load_failed:
            return None
        if not state.hits.issuperset(keys):
            return None
        tiers = req_context.load_tier_filter
        if tiers is not TierFilter.ALL:
            local = tiers.allows(Medium.CPU, Locality.LOCAL)
            peer = tiers.allows(Medium.CPU, Locality.REMOTE)
            if not local and not state.peer_hits.issuperset(keys):
                return None
            if not peer and not state.peer_hits.isdisjoint(keys):
                return None
        host, p2p = CacheHitSource.HOST, CacheHitSource.P2P
        sources = (
            {k: p2p if k in state.peer_hits else host for k in keys}
            if state.peer_hits
            else dict.fromkeys(keys, host)
        )
        return CommittedHits(sources, readable=True)

    def mark_load_failure(self, request_id):
        state = self._requests.get(request_id)
        if state:
            state.stop_rechecks()
            state.restored = None
            state.load_failed = True
            state.hits.clear()
            state.peer_hits.clear()
            state.misses.clear()
            state.queued.clear()
            state.known = state.inflight | state.touched.keys()

    def on_new_request(self, req_context):
        state = self._state(req_context)
        if self._refresh_on_finish:
            state.finish_keys = {}
        return RequestOffloadingContext()

    def refresh_arrival(self, request, config, access_mode):
        if not access_mode.can_read or not self._arrival_min_blocks:
            return
        if not self._inventory_gate or self._initial_inventory:
            return
        state = self._requests.get(request.request_id)
        if not state or not state.read_local or state.hint_id:
            return
        if state.load_failed or state.known:
            return
        prefix = arrival_prefix(
            request, config, self._local_ready, self._arrival_min_blocks, self._max_keys
        )
        if prefix:
            state.touched = dict.fromkeys(prefix)
            state.known.update(state.touched)

    def on_request_keys(self, keys, positions, req_context):
        if not self._refresh_on_finish:
            return
        state = self._requests[req_context.req_id]
        # Direct supports a single group. A changed prompt supersedes the
        # old key at the same end position, including after streaming updates.
        if state.finish_keys is None:
            return
        for end, key in zip(positions, keys, strict=True):
            state.finish_keys[end] = key
            if len(state.finish_keys) > self._max_keys:
                state.finish_keys = None
                break

    def prepare_load(self, keys, positions, req_context):
        state = self._state(req_context)
        if state.load_failed:
            raise ValueError("cannot load a quarantined request")
        state.stop_rechecks()
        state.restored = set(keys) if keys else None
        return DirectSpec(tuple(keys), state.hint_id or req_context.req_id)

    def prepare_store(self, keys, positions, req_context, *, trigger, drain=False):
        state = self._requests.get(req_context.req_id)
        if state:
            state.stop_rechecks()
        # ON_HIT offers the whole prefix. Keep GPU-only pages, but don't
        # send the pages this admission just restored back to Guard.
        if trigger is StoreTrigger.ON_HIT and state and state.restored:
            keys = [key for key in keys if key not in state.restored]
            state.restored = None
        else:
            keys = list(keys)
        if self._inventory_gate:
            self._active_stores += len(keys)
        if self._event_refs is not None:
            self._event_refs.update(keys)
        return PrepareStoreOutput(keys, DirectSpec(tuple(keys), req_context.req_id), [])

    def _complete_store(self, keys):
        if not keys:
            return
        if self._inventory_gate:
            if len(keys) > self._active_stores:
                raise RuntimeError("Unpaired direct store completion")
            self._active_stores -= len(keys)
        # Even failed writes can evict pages. Poll after the last store for
        # inventory, and after every completed batch when publishing events.
        if self.config.enable_kv_cache_events or (
            self._inventory_gate and not self._active_stores
        ):
            self._post_store_poll = True
        if self._event_refs is not None:
            self._unpolled_writes.extend(keys)

    def on_request_finished(self, req_context):
        rid = req_context.req_id
        state = self._requests.pop(rid, None)
        if state is None:
            return
        prefix = ()
        if state.finish_keys and not state.load_failed:
            prefix = completed_prefix(req_context, state.finish_keys)
        if state.hint_id or prefix:
            self._finishes.append((state.hint_id or rid, state.pending_hint, prefix))

    def _recheck_waiters(self):
        # Slots can stay busy for several TTLs. Spend at most one batch per
        # step on local hits, leaving hinted requests to the foreground.
        now = self._clock()
        budget = self._query_batch_keys
        for rid, state in self._requests.items():
            if len(self._rechecks) >= 8 or not budget:
                break
            if not state.hits or state.hint_id or not state.rechecks_left:
                continue
            if state.rechecking or state.queued or state.inflight:
                continue
            remaining = state.expires_at - now
            if len(state.hits) > budget or not 0 < remaining <= self._status_ttl / 2:
                continue
            keys = tuple(state.hits)
            qid = self._client.request("query", rid, keys, peer=None)
            state.rechecking = keys
            state.rechecks_left -= 1
            budget -= len(keys)
            deadline = now + self._status_ttl
            self._rechecks[qid] = PendingQuery(
                rid, state, keys, state.epoch, deadline, renew_from=state.expires_at
            )

    def _inventory_event(self, event):
        keys, removed = event["keys"], event["removed"]
        partial = event.get("partial")
        if self._inventory_gate and not partial:
            if removed:
                self._local_ready.difference_update(keys)
            else:
                self._local_ready.update(keys)
        changed = set(keys)
        for state in self._requests.values():
            if not partial or state.peer:
                state.invalidate(changed, removed)
        if (
            not partial
            and self.config.enable_kv_cache_events
            and not event.get("recovered")
        ):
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
                if self._event_refs is not None and self._polled_writes:
                    self._event_refs.subtract(self._polled_writes)
                    self._polled_writes.clear()
            query = self._queries.pop(reply.id, None) or self._rechecks.pop(
                reply.id, None
            )
            # vLLM can reuse the same ID after cancellation.
            if query and self._requests.get(query.request_id) is query.state:
                query.accept(reply, self._clock, self._inventory_gate)
            for event in reply.events:
                self._inventory_event(event)
            if reply.error is not None:
                raise RuntimeError(f"direct worker metadata error: {reply.error}")
            self._initial_inventory = False

    def _control(self, *args, **kwargs):
        self._queries[self._client.request(*args, **kwargs)] = None

    def _submit_request(self, rid: str, state: RequestState) -> None:
        native = state.hint_id or rid
        if state.pending_hint is not None:
            self._control("hint", native, hint=state.pending_hint)
            state.pending_hint = None
        if state.queued:
            keys = tuple(state.queued)
            deadline = self._clock() + self._status_ttl
            qid = self._client.request("query", native, keys, peer=state.peer)
            self._queries[qid] = PendingQuery(rid, state, keys, state.epoch, deadline)
            state.inflight.update(keys)
            state.queued.clear()
        if state.touched:
            keys = tuple(state.touched)
            self._control("touch", rid, keys)
            state.touched.clear()
            state.forget_unused(keys)

    def _send_finishes(self):
        # BufferError can interrupt this pair. Never replay an accepted hint.
        while self._finishes:
            rid, pending, prefix = self._finishes[0]
            if pending is not None:
                self._control("hint", rid, hint=pending)
                self._finishes[0] = (rid, None, prefix)
            self._control("finish", rid, prefix)
            self._finishes.popleft()

    def _poll_inventory(self):
        if self._poll_id is not None:
            return
        self._poll_id = self._client.request("poll")
        # A poll only covers writes that completed before it was sent.
        if self._unpolled_writes:
            self._polled_writes, self._unpolled_writes = (
                self._unpolled_writes,
                self._polled_writes,
            )
        if self._initial_inventory or self._post_store_poll:
            self._queries[self._poll_id] = None
            self._post_store_poll = False

    def on_schedule_end(self, context):
        if self._closed:
            return False
        for rid in context.preempted_req_ids:
            if state := self._requests.get(rid):
                state.restored = None
        self._drain()
        try:
            self._send_finishes()
            for rid, state in self._requests.items():
                self._submit_request(rid, state)
            self._poll_inventory()
            self._recheck_waiters()
        except BufferError:
            pass  # Retry unsent work after the transport drains.
        self._client.flush()
        self._drain()
        return self._pending()

    def on_step_end(self, context):
        for transfer in context.transfers:
            if transfer.trigger is not None:
                self._complete_store(transfer.keys)
            elif not transfer.success:
                self.mark_load_failure(transfer.req_context.req_id)

        # Replies often arrive while the model runs. Make them visible to
        # the next scheduling pass without waiting for another model step.
        if self._queries or self._rechecks:
            self._drain()
        events, self._events = self._events, []
        if self._event_refs:
            done = [key for key, count in self._event_refs.items() if not count]
            if done:
                events.append(
                    OffloadingEvent(done, Medium.CPU, True, metadata_only=True)
                )
                for key in done:
                    del self._event_refs[key]
        return StepResult(pending=self._pending(), events=events)

    def _pending(self):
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
