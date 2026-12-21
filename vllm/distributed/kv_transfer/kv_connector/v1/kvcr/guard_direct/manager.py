# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata-only scheduler manager. The worker/Guard owns storage and READY."""

import logging
import math
import os
from collections import deque
from dataclasses import dataclass, field
from itertools import chain, islice
from time import monotonic
from typing import Any
from uuid import uuid4

import msgspec
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingManager,
    PrepareStoreOutput,
    RequestOffloadingContext,
    StoreTrigger,
    TierFilter,
    make_offload_key,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from .hint_scope import HintScope, validate_hint_block_size
from .metadata import RankQuorum
from .metrics import (
    METADATA_KEYS,
    METADATA_QUERIES,
    RECEIVE_FAILURES,
    STORE_OFFERED,
    STORE_SKIPPED,
    STORE_UNSETTLED,
    add_rows,
)
from .placement import PACKED_BLOCK_TOKENS, owner
from .spec import DirectSpec

logger = logging.getLogger(__name__)

_LOCAL_HIT = ("HIT", "LOCAL_G2")
_QUERY_STATUSES = ("HIT", "FETCHABLE", "FETCHING", "MISS")
_QUERY_TIERS = (None, "FW_G1", "FW_G2", "LOCAL_G2", "REMOTE_G2", "G3")
_HIT_SOURCES = {
    "LOCAL_G2": CacheHitSource.HOST,
    "REMOTE_G2": CacheHitSource.P2P,
    "G3": CacheHitSource.DISK,
}


def _report(name, **fields):
    print(name, msgspec.json.encode(fields).decode(), flush=True)


@dataclass
class _RequestState:
    statuses: dict[bytes, tuple[str, str | None]] = field(default_factory=dict)
    # A confirmed miss commits this request to local compute for that key.
    misses: set[bytes] = field(default_factory=set)
    queued: dict[bytes, None] = field(default_factory=dict)
    inflight: set[bytes] = field(default_factory=set)
    # Subset of inflight whose authorization changed after submission.
    deferred_requery: set[bytes] = field(default_factory=set)
    touched: dict[bytes, None] = field(default_factory=dict)
    # Union of live key containers, never a lifetime history.
    known: set[bytes] = field(default_factory=set)
    hint: dict[str, Any] | None = None
    hint_pending: bool = False
    hint_id: str | None = None
    read_local: bool = True
    read_remote: bool = True
    hint_scope: HintScope | None = None
    load_failed: bool = False
    observations_expire_at: float = 0.0
    # Each native owner has its own request generation and peer incarnation.
    # No allocation for the common case of purely local requests.
    remote_sources: dict[int, tuple[tuple, float]] | None = None

    def excluded_by_hint(self, key):
        return self.hint_scope is not None and not self.hint_scope.allows(key)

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
                if self.hint_scope is not None:
                    self.hint_scope.release((key,))

    def invalidate_remote(self, keys, current=()):
        """Reprobe after a scope or peer change, preserving local READY."""
        for key in keys:
            if key in self.inflight:
                # Drain the old reply before accepting any new observation.
                self.deferred_requery.add(key)
            pair = self.statuses.get(key)
            stale = pair is not None and (pair[0] == "MISS" or pair[1] == "REMOTE_G2")
            if not stale and key not in self.misses:
                continue
            if stale:
                del self.statuses[key]
            self.misses.discard(key)
            if key not in self.inflight and key not in current:
                self.queued[key] = None


class DirectGuardManager(OffloadingManager):
    def __init__(self, config, *, client=None, clock=None):
        self.config = config
        extra = config.extra_config
        validate_hint_block_size(config)
        ttl_ms = extra.get("metadata_status_ttl_ms", 5000)
        if type(ttl_ms) is not int or not 1 <= ttl_ms <= 5000:
            raise ValueError("metadata_status_ttl_ms must be an integer in [1, 5000]")
        self._status_ttl = ttl_ms / 1000
        self._clock = clock if clock is not None else monotonic
        self._max_requests = int(extra.get("metadata_max_requests", 4096))
        self._max_keys = int(extra.get("metadata_max_keys_per_request", 65536))
        self._refresh_on_finish = extra.get("direct_refresh_on_finish", False)
        if type(self._refresh_on_finish) is not bool:
            raise ValueError("direct_refresh_on_finish must be a boolean")
        self._query_batch_keys = int(extra.get("metadata_query_batch_keys", 32768))
        if not 1 <= self._query_batch_keys <= 65536:
            raise ValueError("metadata_query_batch_keys must be in [1, 65536]")
        if min(self._max_requests, self._max_keys) <= 0:
            raise ValueError("metadata bounds must be positive")
        self._arrival_min_blocks = extra.get("direct_refresh_on_arrival_min_blocks", 0)
        if (
            type(self._arrival_min_blocks) is not int
            or not 0 <= self._arrival_min_blocks <= self._max_keys
        ):
            raise ValueError(
                "direct_refresh_on_arrival_min_blocks must be a nonnegative "
                "integer within the metadata key budget"
            )
        if client is None:
            max_pending = int(extra.get("metadata_max_pending", 1024))
            client = RankQuorum(config, max_pending=max_pending)
        self._client = client
        self._requests: dict[str, _RequestState] = {}
        self._rank_local = extra.get("direct_rank_local", False)
        self._shards = (
            config.parallel.world_size
            if self._rank_local or extra.get("direct_mla_single")
            else 1
        )
        self._queries: dict[
            int, tuple[str, _RequestState, tuple[bytes, ...], int, float]
        ] = {}
        self._controls: set[int] = set()
        self._finishes: deque[tuple[str, dict | None, tuple[bytes, ...]]] = deque()
        self._poll_id: int | None = None
        self._epoch = 0
        self._events: list[OffloadingEvent] = []
        self._stats = OffloadingConnectorStats()
        self._telemetry = bool(extra.get("enable_telemetry", False))
        # Inventory events are emitted only after the local Guard owns READY
        # data.  A request without a router fetch hint cannot have a remote
        # source, so querying absent keys only burns scheduler/Guard CPU.
        self._inventory_gate = bool(extra.get("metadata_inventory_gate", False))
        self._local_ready: set[bytes] = set()
        # A new scheduler starts empty even when a surviving service has
        # handed back data. Wait for one complete rank quorum before using
        # an absent inventory entry as negative evidence.
        self._initial_inventory = self._inventory_gate and extra.get(
            "direct_persistent", False
        )
        self._post_store_poll = False
        self._skip_ready = self._inventory_gate and extra.get(
            "direct_skip_ready", False
        )
        self._active_stores = 0
        self._store_poll_id: int | None = None
        self._store_candidates: list[set[bytes]] | None = None
        if os.getenv("DIRECT_SAFE_STORE_SKIP") == "1":
            if not (
                self._skip_ready
                and extra.get("direct_mla_single") is True
                and extra.get("cpu_bytes_to_use") == 0
                and extra.get("opportunistic_query") is False
                and config.parallel.world_size == config.parallel.tp_size > 0
                and config.replicated_layout
                and [(g.group_id, g.tokens_per_block) for g in config.groups]
                == [(0, PACKED_BLOCK_TOKENS)]
                and config.cache.blocks_per_chunk == 1
                and type(self._client) is RankQuorum
                and self._client.single
                and self._client.full_mask == (1 << config.parallel.tp_size) - 1
            ):
                raise ValueError("DIRECT_SAFE_STORE_SKIP requires local TP MLA")
            # Fresh, single-writer Guard. PackedLayout checks one tensor per
            # owner and page_bytes <= worker_kv_bytes_per_block. Count every
            # distinct offer, including in-flight and never-published rows.
            self._store_limit = (
                extra["guard_pool_bytes"] // config.worker_kv_bytes_per_block
            )
            self._store_candidates = [set() for _ in range(config.parallel.tp_size)]
            self._unsettled_saves = self._unsettled_calls = 0
            self._store_report("start")
        self._closed = False
        self._early_drain = os.getenv("DIRECT_DRAIN_BEFORE_LOOKUP") == "1"
        self._drain_before_lookup = self._early_drain
        self._lookup_passes = self._lookup_replies = self._first_hits = 0
        if self._early_drain:
            self._log_lookup_drain("start")

    def _store_report(self, phase, *, disable=False):
        if self._store_candidates is None:
            return
        _report(
            "DIRECT_SAFE_STORE_SKIP",
            phase=phase,
            disabled=disable,
            slots=self._store_limit,
            charged=list(map(len, self._store_candidates)),
            skips=self._unsettled_saves,
            calls=self._unsettled_calls,
        )
        if disable:
            self._store_candidates = None

    def _charge_stores(self, keys, req_context, trigger):
        candidates = self._store_candidates
        assert candidates is not None
        if trigger != StoreTrigger.ON_COMPUTE or req_context.kv_hints is not None:
            self._store_report("unexpected-source", disable=True)
            return
        for key in keys:
            candidates[owner(key, len(candidates))].add(key)
        if max(map(len, candidates)) >= self._store_limit:
            self._store_report("capacity", disable=True)

    def _log_lookup_drain(self, phase):
        _report(
            "DIRECT_LOOKUP_DRAIN",
            phase=phase,
            passes=self._lookup_passes,
            query_replies=self._lookup_replies,
            first_hits=self._first_hits,
        )

    def _state(self, req_context) -> _RequestState:
        request_id = req_context.req_id
        if self._closed:
            raise RuntimeError("direct manager is closed")
        state = self._requests.get(request_id)
        if state is None:
            if len(self._requests) >= self._max_requests:
                raise BufferError("direct metadata request bound exceeded")
            tiers = req_context.load_tier_filter
            if tiers is TierFilter.ALL:
                state = _RequestState()
            else:
                state = _RequestState(
                    read_local=tiers.allows(Medium.CPU, Locality.LOCAL),
                    read_remote=tiers.allows(Medium.CPU, Locality.REMOTE),
                )
            self._requests[request_id] = state
        return state

    def _ensure_hint(self, state, req_context):
        if state.hint is None and req_context.kv_hints is not None:
            self._store_report("hint", disable=True)
            hint = msgspec.to_builtins(req_context.kv_hints)
            scope = HintScope.create(self.config, hint, self._max_keys)
            state.hint, state.hint_scope = hint, scope
            # A cancelled job can still be draining while vLLM reuses the ID.
            # Keep its native authority and cleanup separate from its successor.
            state.hint_id = f"direct-{uuid4().hex}"
            state.hint_pending = True

    def _expire_observations(self, state):
        # One conservative deadline for the whole request cache. Adding a
        # response can shorten it, never extend older observations. Reclaim
        # keys only once per expiration, not by scanning on every lookup.
        if state.statuses and self._clock() >= state.observations_expire_at:
            keys = tuple(state.statuses)
            state.statuses.clear()
            state.observations_expire_at = 0.0
            state.forget_unused(keys)

    def _remote_observation_deadline(
        self, state, proof, status, expires_at, current_keys, key
    ):
        if not self._rank_local:
            rank = owner(key, self._shards) if self._shards > 1 else 0
            return self._rank_deadline(
                state, proof, status, expires_at, current_keys, rank
            )
        # Sharded rows need every source lease, each with a distinct
        # incarnation, generation and validity window. One miss suffices.
        if proof is None:
            return None
        parts = proof.get("ranks")
        if not isinstance(parts, list) or len(parts) != self._shards:
            raise ValueError("Incomplete TP observation set")
        deadline = expires_at
        for rank, part in enumerate(parts):
            if part is None and status == "MISS":
                continue
            until = self._rank_deadline(
                state, part, status, expires_at, current_keys, rank
            )
            if until is None:
                return None
            deadline = min(deadline, until)
        return deadline if deadline > self._clock() else None

    def _rank_deadline(self, state, proof, status, expires_at, current_keys, rank):
        # Both clocks are the same target host's monotonic clock. Never use a
        # remote host timestamp or restart a lifetime when IPC replies drain.
        if proof is None:
            return None
        if not isinstance(proof, dict):
            raise ValueError("Invalid Guard observation")
        observed = proof.get("observed_at_monotonic")
        valid_until = proof.get("valid_until_monotonic")
        if (
            any(
                type(v) not in (int, float) or not math.isfinite(v)
                for v in (observed, valid_until)
            )
            or valid_until < observed
            or observed > self._clock()
            or proof.get("status") != status
        ):
            raise ValueError("invalid confirmed observation clock/status")
        deadline = min(expires_at, valid_until, observed + self._status_ttl)
        if deadline <= self._clock():
            return None
        if status == "MISS" and proof.get("source_incarnation") is None:
            return deadline  # A bounded timeout observation has no peer identity.
        epoch = proof.get("source_progress_epoch")
        residency = proof.get("residency_generation")
        identity = (
            proof.get("request_generation"),
            proof.get("source_endpoint"),
            proof.get("source_incarnation"),
            epoch,
        )
        if (
            any(not isinstance(v, str) or not v for v in identity[:3])
            or type(epoch) is not int
            or epoch < 0
            or (status != "MISS" and (type(residency) is not int or residency <= 0))
        ):
            raise ValueError("invalid confirmed observation identity")
        if state.hint_scope is not None:
            scope = state.hint_scope
            expected = scope.original["actions"][scope.action_index]["payload"][
                "source_control_endpoint"
            ]
            if identity[1] != expected:
                raise ValueError("confirmed observation source differs from hint")
        if state.remote_sources is None:
            state.remote_sources = {}
        previous, last_time = state.remote_sources.get(rank, (None, -1.0))
        if previous is not None and identity != previous:
            if observed <= last_time or (
                identity[1:3] == previous[1:3] and epoch < previous[3]
            ):
                return None  # Late observation cannot roll ownership backward.

            # A rank-local block depends on every rank. With a complete
            # replica per owner, only that owner's keys are affected.
            keys = chain(tuple(state.misses), tuple(state.statuses), state.inflight)
            if not self._rank_local and self._shards > 1:
                keys = (k for k in keys if owner(k, self._shards) == rank)
            state.invalidate_remote(keys, set(current_keys))
        state.remote_sources[rank] = (identity, max(last_time, observed))
        return deadline

    def lookup(self, key, req_context):
        inflight = False
        if self._drain_before_lookup:
            # Only at the first lookup of a scheduling pass, never mid-prefix.
            # Drain complete TP replies already available without waiting.
            self._drain_before_lookup = False
            state = self._requests.get(req_context.req_id)
            inflight = state is not None and key in state.inflight
            pending = len(self._queries)
            self._drain()
            self._lookup_passes += 1
            self._lookup_replies += pending - len(self._queries)
        state = self._state(req_context)
        if state.load_failed or key in state.misses:
            return LookupResult.MISS
        self._expire_observations(state)
        if key not in state.known and len(state.known) >= self._max_keys:
            raise BufferError("direct metadata key bound exceeded")
        self._ensure_hint(state, req_context)
        if not state.read_local and not (state.read_remote and state.hint_scope):
            return LookupResult.MISS
        if self._initial_inventory:
            return LookupResult.RETRY
        if self._inventory_gate and state.hint is None and key not in self._local_ready:
            return LookupResult.MISS
        if state.hint_scope is not None:
            state.hint_scope.observe(key, req_context.get_offload_key_position(key))
        observed = state.statuses.get(key)
        if observed is not None:
            status, tier = observed
            if status in ("HIT", "FETCHABLE"):
                if tier == "REMOTE_G2" and state.excluded_by_hint(key):
                    state.statuses[key] = ("MISS", None)
                    return LookupResult.MISS
                if inflight:
                    self._first_hits += 1
                return LookupResult.HIT
            if status == "MISS":
                return LookupResult.MISS
            # FETCHING is transient: never make it a permanent local RETRY.
        if key not in state.queued and key not in state.inflight:
            state.known.add(key)
            state.queued[key] = None
        return LookupResult.RETRY

    def local_prefix_state(self, keys, req_context, events):
        """Only plain local requests can skip per-key side effects."""
        if (
            type(keys) is not list
            or len(keys) < 2
            or not self._inventory_gate
            or req_context.kv_hints is not None
            or self.config.enable_kv_cache_events != events
        ):
            return None
        state = self._requests.get(req_context.req_id)
        if state is None or state.hint is not None or state.hint_scope is not None:
            return None
        return state

    def scan_local_prefix(self, state, keys, req_context, events):
        """Return the checked length, pending flag and hit indices, or expire."""
        # Keep the real first lookup, including its once-per-step mailbox
        # drain, retirements, expirations, queueing and request bounds.
        first = self.lookup(keys[0], req_context)
        if first is LookupResult.MISS:
            return 0, False, None
        pending = first is LookupResult.RETRY
        # Dynamo needs the same ordered per-hit metadata as vLLM's native
        # walker. Delay callbacks until validation so a replay cannot duplicate
        # them. RETRY is not a hit, but later confirmed keys still count.
        event_indices = ([] if pending else [0]) if events else None
        epoch = self._epoch
        ready, statuses = self._local_ready, state.statuses
        misses, inflight, queued = state.misses, state.inflight, state.queued
        n = 1
        for i in range(1, len(keys)):
            key = keys[i]
            if key in misses or key not in ready:
                break
            pair = statuses.get(key)
            if pair != _LOCAL_HIT:
                if pair is not None or (key not in inflight and key not in queued):
                    break
                pending = True
            elif event_indices is not None:
                event_indices.append(i)
            n += 1

        # No mailbox drain mid-prefix. Replay natively on expiry, before
        # emitting any events for this speculative scan.
        if self._epoch != epoch or (
            statuses and self._clock() >= state.observations_expire_at
        ):
            return None
        return n, pending, event_indices

    def get_load_source(self, key, req_context):
        """Attribute cached lookup provenance without acquiring any residency.

        HOST means physical Guard DRAM, not a framework CPU primary cache.
        P2P remains advisory query provenance, not a successful READY claim.
        """
        state = self._requests.get(req_context.req_id)
        if state is None or state.load_failed:
            return CacheHitSource.EXTERNAL_UNSPECIFIED
        self._expire_observations(state)
        status, tier = state.statuses.get(key, (None, None))
        if status not in ("HIT", "FETCHABLE"):
            return CacheHitSource.EXTERNAL_UNSPECIFIED
        if tier == "REMOTE_G2" and state.excluded_by_hint(key):
            return CacheHitSource.EXTERNAL_UNSPECIFIED
        return _HIT_SOURCES.get(tier, CacheHitSource.EXTERNAL_UNSPECIFIED)

    def mark_load_failure(self, request_id: str) -> None:
        """Recompute this live request without retrying stale remote hints.

        This changes scheduler metadata only. Existing native jobs and GPU
        reservations still complete through the connector's normal fences.
        """
        self._store_report("load-failed", disable=True)
        state = self._requests.get(request_id)
        if state is None or state.load_failed:
            return
        state.load_failed = True
        state.deferred_requery.clear()
        state.statuses.clear()
        state.misses.clear()
        state.observations_expire_at = 0.0
        state.queued.clear()
        state.known.intersection_update(state.inflight | state.touched.keys())
        if self._telemetry:
            self._stats.increase_counter(RECEIVE_FAILURES)

    def on_new_request(self, req_context):
        state = self._state(req_context)
        self._ensure_hint(state, req_context)
        if self._arrival_min_blocks:
            self._refresh_arrival(req_context, state)
        return RequestOffloadingContext()

    def _refresh_arrival(self, req_context, state):
        """Queue one LRU update for an unhinted prompt before it waits."""
        # v0.35 installs this request under the manager lock before this hook.
        # Do not synthesize positions or create state for untracked finishes.
        scheduler = getattr(req_context, "_scheduler", None)
        if (
            scheduler is None
            or not self._inventory_gate
            or self._initial_inventory
            or state.hint is not None
            or not state.read_local
            or state.load_failed
            or state.known
            or not scheduler._offloading_enabled
            or not scheduler.access_mode.can_read
        ):
            return
        status = scheduler._req_status.get(req_context.req_id)
        if status is None or status.req_context is not req_context:
            return
        req, cfg = status.req, status.config
        if (
            status.finished_signaled
            or status.load_failed
            or req.is_finished()
            or req.resumable
            or req.skip_reading_external_kv
            or len(cfg.kv_group_configs) != 1
            or cfg.num_hash_lookahead_tokens
        ):
            return
        group = cfg.kv_group_configs[0]
        stride = group.hashes_per_chunk
        if (
            group.requires_cow_source
            or group.sliding_window_size_in_chunks is not None
            or group.tokens_per_chunk != group.tokens_per_block
            or stride <= 0
            or stride * cfg.tokens_per_hash != group.tokens_per_chunk
        ):
            return
        limit = req.num_prompt_tokens
        if status.max_load_tokens is not None:
            limit = min(limit, status.max_load_tokens)
        pages = min(limit // group.tokens_per_chunk, len(req.block_hashes) // stride)
        if not self._arrival_min_blocks <= pages <= self._max_keys:
            return

        # Match RequestOffloadState.update_offload_keys without mutating it.
        # Only the continuous prefix already published by the TP quorum
        # qualifies. A touch never claims a read hit or reserves capacity.
        prefix = []
        for index in range(stride - 1, pages * stride, stride):
            key = make_offload_key(req.block_hashes[index], group.group_idx)
            if key not in self._local_ready:
                break
            prefix.append(key)
        if len(prefix) >= self._arrival_min_blocks:
            self.touch(prefix, req_context)

    def prepare_load(self, keys, req_context):
        state = self._state(req_context)
        self._ensure_hint(state, req_context)
        keys = tuple(keys)
        if state.load_failed:
            raise ValueError("cannot load a quarantined request")
        local = []
        if state.hint_scope is not None:
            for index, key in enumerate(keys):
                pair = state.statuses.get(key)
                if pair == _LOCAL_HIT:
                    local.append(index)
                elif pair != ("FETCHABLE", "REMOTE_G2") or not state.hint_scope.allows(
                    key
                ):
                    raise ValueError("load key lacks confirmed remote or local READY")
        # The ordered metadata channel installed the hint before query. Sending
        # it again on each load can replay MOVE/INVALIDATE and erase a miss.
        return DirectSpec(
            keys, state.hint_id or req_context.req_id, local_only=tuple(local)
        )

    def get_hint_scope_attestation(self, request_id):
        state = self._requests.get(request_id)
        if state is None or state.hint_scope is None or state.hint_scope.proof is None:
            return None
        return dict(state.hint_scope.proof)

    def prepare_store(self, keys, req_context, *, trigger):
        # No CPU chunk allocation, no framework eviction, no staging-batch flag.
        keys = list(keys)
        offered = len(keys)
        unsettled = False
        if self._skip_ready:
            # Existing publication and completion barriers remain in force.
            # Only a fresh local service below the per-owner capacity bound
            # can omit already-published keys while other stores are pending.
            self._drain()
            if self._store_candidates is not None:
                self._charge_stores(keys, req_context, trigger)
            unsettled = bool(
                self._active_stores
                or self._post_store_poll
                or self._store_poll_id is not None
            )
            state = self._requests.get(req_context.req_id)
            if (
                (not unsettled or self._store_candidates is not None)
                and state is not None
                and not state.load_failed
                and state.hint is None
            ):
                # A SET of fully published TP keys, never per-request HITs,
                # speculative reservations or acknowledgements. RankQuorum
                # withdraws a key on the first shard removal. Keep GPU source
                # order so vLLM can select and fence the exact remaining rows.
                keys = [
                    key
                    for key in keys
                    if key not in self._local_ready
                    or key in state.misses
                    or key in state.inflight
                    or key in state.queued
                    or (unsettled and key in state.deferred_requery)
                    or state.statuses.get(key, _LOCAL_HIT) != _LOCAL_HIT
                ]
                if unsettled and len(keys) < offered:
                    self._unsettled_saves += offered - len(keys)
                    self._unsettled_calls += 1
                    if self._unsettled_calls == 1 or self._unsettled_calls % 128 == 0:
                        self._store_report("sample")
            if keys:
                self._active_stores += 1
        if self._telemetry:
            self._stats.increase_counter(STORE_OFFERED, offered)
            self._stats.increase_counter(STORE_SKIPPED, offered - len(keys))
            if unsettled:
                self._stats.increase_counter(STORE_UNSETTLED, offered)
        # Empty output consumes the range without creating a transfer job.
        return PrepareStoreOutput(keys, DirectSpec(tuple(keys), req_context.req_id), [])

    def all_local_ready(self, keys):
        """Inventory gate only. Guard still validates residency when claiming."""
        return self._local_ready.issuperset(keys)

    def complete_store(self, keys, req_context, *, trigger, success=True):
        if self._skip_ready and keys:
            if self._active_stores <= 0:
                raise RuntimeError("Unpaired direct store completion")
            self._active_stores -= 1
            if not success:
                self._store_report("store-failed", disable=True)
            # A failed store can also have evicted keys. The same barrier
            # applies even if its original request is already gone.
            if not self._active_stores:
                self._post_store_poll = True
            return
        # In 0.35 a final vLLM job acknowledgement can arrive after the last
        # on_schedule_end(). Keep the scheduler stepping until a post-store
        # inventory poll has reached every rank. Only Guard publishes READY.
        if self._inventory_gate and success and not self.all_local_ready(keys):
            self._post_store_poll = True

    def touch(self, keys, req_context):
        state = self._state(req_context)
        keys = tuple(keys)
        new_keys = set(keys).difference(state.known)
        if len(state.known) + len(new_keys) > self._max_keys:
            raise BufferError("direct metadata key bound exceeded")
        state.known.update(new_keys)
        state.touched.update(dict.fromkeys(keys))

    def _completed_prefix(self, req_context, state) -> tuple[bytes, ...]:
        """Refresh GPU hits too, without retaining the completed request."""
        if not self._refresh_on_finish or state is None or state.load_failed:
            return ()
        positions = req_context._offload_key_positions
        if not positions or len(positions) > self._max_keys:
            return ()
        # vLLM freezes these counts at logical completion. Follow its tiered
        # KVCR boundary, excluding in-flight work and the last sampled token.
        counts = (
            req_context.num_computed_tokens,
            req_context.num_in_flight_tokens,
            req_context.num_prompt_tokens,
            req_context.num_tokens,
        )
        if any(type(n) is not int or n < 0 for n in counts):
            return ()
        computed, in_flight, prompt, total = counts
        limit = min(computed - in_flight, max(prompt, total - 1))
        keys = [key for key, end in positions.items() if 0 < end <= limit]
        keys.sort(key=positions.__getitem__)
        return tuple(keys)

    def on_request_finished(self, req_context):
        # Native job/hint ownership persists in the worker until its jobs drain.
        if len(self._finishes) >= self._max_requests:
            raise BufferError("direct finish queue bound exceeded")
        state = self._requests.pop(req_context.req_id, None)
        # vLLM can finish a cancelled or wholly local request before the first
        # schedule boundary. Its independent actions still need delivery.
        pending = state.hint if state is not None and state.hint_pending else None
        native_id = state.hint_id if state is not None else None
        prefix = self._completed_prefix(req_context, state)
        self._finishes.append((native_id or req_context.req_id, pending, prefix))

    def _accept_query(self, query, response):
        """Validate the full reply but only cache live, authorized observations."""
        request_id, state, keys, epoch, expires_at = query
        state.inflight.difference_update(keys)
        live = self._requests.get(request_id) is state and not state.load_failed
        current = live and epoch == self._epoch
        try:
            if response.error is not None:
                return  # _drain still processes withdrawals before raising.
            if len(response.statuses) != len(keys):
                raise ValueError("query status count does not match requested keys")
            observations = response.observations
            if observations and len(observations) != len(keys):
                raise ValueError(
                    "query observation count does not match requested keys"
                )
            for i, pair in enumerate(response.statuses):
                if len(pair) != 2 or pair[0] not in _QUERY_STATUSES:
                    raise ValueError("invalid query status")
                status, tier = pair
                if tier not in _QUERY_TIERS:
                    raise ValueError("invalid query tier")
                key = keys[i]
                if (
                    not current
                    or key in state.deferred_requery
                    or self._clock() >= expires_at
                ):
                    continue
                if tier == "LOCAL_G2" and not state.read_local:
                    status, tier = "MISS", None
                valid_until = expires_at
                proof = observations[i] if observations else None
                if (tier == "REMOTE_G2" and status in ("HIT", "FETCHABLE")) or (
                    status == "MISS" and proof is not None
                ):
                    valid_until = self._remote_observation_deadline(
                        state, proof, status, expires_at, keys, key
                    )
                    if valid_until is None:
                        continue
                if tier == "REMOTE_G2" and state.excluded_by_hint(key):
                    status, tier = "MISS", None
                if status == "MISS":
                    state.misses.add(key)
                else:
                    if state.statuses:
                        valid_until = min(state.observations_expire_at, valid_until)
                    state.observations_expire_at = valid_until
                    state.statuses[key] = (status, tier)
                state.known.add(key)
        finally:
            if state.deferred_requery:
                for key in keys:
                    if key in state.deferred_requery:
                        state.deferred_requery.remove(key)
                        if live:
                            state.queued[key] = None
            state.forget_unused(keys)

    def _inventory_event(self, event):
        tier = event["tier"]
        if tier not in ("LOCAL_G2", "G3"):
            raise ValueError(f"unsupported inventory tier: {tier}")
        keys = event["keys"]
        if type(event["removed"]) is not bool or not all(
            isinstance(k, bytes) for k in keys
        ):
            raise ValueError("invalid inventory event")
        if event["removed"]:
            self._store_report("withdrawal", disable=True)
            if self._inventory_gate and tier == "LOCAL_G2":
                self._local_ready.difference_update(keys)
            self._epoch += 1
            for state in self._requests.values():
                for key in keys:
                    state.statuses.pop(key, None)
                state.forget_unused(keys)
        elif self._inventory_gate and tier == "LOCAL_G2":
            candidates = self._store_candidates
            if candidates is not None and any(
                k not in candidates[owner(k, len(candidates))] for k in keys
            ):
                self._store_report("unknown-publication", disable=True)
            self._local_ready.update(keys)
        if self.config.enable_kv_cache_events and not event.get("recovered"):
            self._events.append(
                OffloadingEvent(
                    keys=list(keys),
                    medium=Medium.CPU if tier == "LOCAL_G2" else Medium.STORAGE,
                    removed=event["removed"],
                    ownership="kvcr",
                    removal_expected=True,
                )
            )

    def _drain(self):
        for response in self._client.drain():
            self._controls.discard(response.id)
            if response.id == self._poll_id:
                self._poll_id = None
            if response.id == self._store_poll_id:
                self._store_poll_id = None
            query = self._queries.pop(response.id, None)
            if query is not None:
                self._accept_query(query, response)
            for event in response.events:
                self._inventory_event(event)
            if self._telemetry:
                add_rows(self._stats, response.stats)
            if response.error is not None:
                raise RuntimeError(f"direct worker metadata error: {response.error}")
            self._initial_inventory = False

    def _submit_request(self, request_id, state):
        native_id = state.hint_id or request_id
        if state.hint_scope is not None and not state.load_failed:
            hint, changed, rendered, attest = state.hint_scope.flush()
            # A canonical group already has all of its hashes.
            # Re-observing positions must not repeat MOVE/INVALIDATE.
            if rendered and hint != state.hint:
                state.hint_pending = True
                state.hint = hint
            state.invalidate_remote(changed)
            if attest:
                logger.info(
                    "KVCR_HINT_SCOPE %s",
                    msgspec.json.encode(state.hint_scope.proof).decode(),
                )
        if state.hint_pending:
            self._controls.add(self._client.request("hint", native_id, hint=state.hint))
            state.hint_pending = False
        if state.queued:
            keys = tuple(islice(state.queued, self._query_batch_keys))
            expires_at = self._clock() + self._status_ttl
            # The filter restricts reads only. Send independent actions
            # and retention advice as usual, but never authorize a peer
            # probe when only local reads are permitted.
            query_id = native_id if state.read_remote else request_id
            rid = self._client.request("query", query_id, keys)
            self._queries[rid] = (request_id, state, keys, self._epoch, expires_at)
            state.inflight.update(keys)
            for key in keys:
                del state.queued[key]
            if self._telemetry:
                self._stats.increase_counter(METADATA_QUERIES)
                self._stats.increase_counter(METADATA_KEYS, len(keys))
        if state.touched:
            keys = tuple(state.touched)
            self._controls.add(self._client.request("touch", request_id, keys))
            state.touched.clear()
            state.forget_unused(keys)

    def on_schedule_end(self, context):
        if self._closed:
            return
        if self._early_drain:
            if not self._drain_before_lookup and (
                self._lookup_passes == 1 or self._lookup_passes % 256 == 0
            ):
                self._log_lookup_drain("sample")
            self._drain_before_lookup = True
        for state in self._requests.values():
            self._expire_observations(state)
        self._drain()
        try:
            # Finish old generations before issuing metadata for a reused ID.
            while self._finishes:
                request_id, pending, prefix = self._finishes[0]
                if pending is not None:
                    self._controls.add(
                        self._client.request("hint", request_id, hint=pending)
                    )
                    self._finishes[0] = (request_id, None, prefix)
                # Piggyback one ordered batch on the existing finish barrier.
                self._controls.add(self._client.request("finish", request_id, prefix))
                self._finishes.popleft()
            for request_id, state in self._requests.items():
                self._submit_request(request_id, state)
            if self._poll_id is None:
                self._poll_id = self._client.request("poll")
                if self._initial_inventory:
                    self._controls.add(self._poll_id)
                if self._post_store_poll:
                    self._controls.add(self._poll_id)
                    if self._skip_ready:
                        self._store_poll_id = self._poll_id
                    self._post_store_poll = False
        except BufferError:
            # Keep unsent work in the manager and retry after replies drain.
            pass
        self._client.flush()
        self._drain()

    def take_events(self):
        events, self._events = self._events, []
        return events

    def get_stats(self):
        if not self._telemetry:
            return None
        stats, self._stats = self._stats, OffloadingConnectorStats()
        return None if stats.is_empty() else stats

    def has_pending_work(self):
        return bool(
            not self._closed
            and (
                self._finishes
                or self._post_store_poll
                or self._queries
                or self._controls
                or any(
                    s.queued or s.touched or s.hint_pending
                    for s in self._requests.values()
                )
            )
        )

    def shutdown(self):
        if not self._closed:
            self._closed = True
            self._store_report("stop")
            if self._early_drain:
                self._log_lookup_drain("stop")
            self._client.close()
            self._requests.clear()
            self._queries.clear()
            self._controls.clear()
            self._finishes.clear()
            self._events.clear()
