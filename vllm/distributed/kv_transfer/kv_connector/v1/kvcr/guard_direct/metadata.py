# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local scheduler-to-worker metadata exchange and rank quorum."""

import hashlib
import os
from collections import deque
from pathlib import Path
from typing import Any, Literal

import msgspec
import zmq

from .placement import owner, size


class MessageID(msgspec.Struct):
    id: int


class Request(MessageID):
    kind: Literal["query", "hint", "finish", "touch", "poll"]
    request_id: str = ""
    keys: list[bytes] = msgspec.field(default_factory=list)
    hint: Any = None


class Response(msgspec.Struct):
    id: int
    statuses: list[list[str | None]] = msgspec.field(default_factory=list)
    events: list[dict[str, Any]] = msgspec.field(default_factory=list)
    stats: list[list[Any]] = msgspec.field(default_factory=list)
    error: str | None = None
    observations: list[dict[str, Any] | None] = msgspec.field(default_factory=list)


def metadata_endpoint(config, rank) -> str:
    directory = os.environ.get("KVCR_DIRECT_META_DIR")
    if not directory or not Path(directory).is_absolute():
        raise ValueError(
            "KVCR_DIRECT_META_DIR must be an explicit absolute IPC directory"
        )
    identity = msgspec.msgpack.encode(
        [config.engine_id, config.parallel.data_parallel_index, rank]
    )
    digest = hashlib.sha256(identity).hexdigest()[:24]
    path = str(Path(directory) / f"kvcr-direct-{digest}.sock")
    if len(os.fsencode(path)) > 100:
        raise ValueError("KVCR_DIRECT_META_DIR produces an overlong IPC socket path")
    return f"ipc://{path}"


class MetadataClient:
    """Scheduler-owned DEALER. All sends/receives are nonblocking and bounded.

    The worker ROUTER receives exactly [identity, msgpack(Request)] and replies
    [identity, msgpack(Response)]. It must acknowledge every request, including
    hint/finish/touch/poll. Context ownership remains with the caller/ZMQ singleton.
    """

    def __init__(self, config, *, rank, context=None, max_pending: int = 1024):
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self._max_pending = max_pending
        self._next_id = 0
        self._pending: set[int] = set()
        self._outbox: deque[tuple[int, bytes]] = deque()
        self._closed = False
        endpoint = metadata_endpoint(config, rank)
        self.socket = (context or zmq.Context.instance()).socket(zmq.DEALER)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDHWM, max_pending)
        self.socket.setsockopt(zmq.RCVHWM, max_pending)
        self.socket.connect(endpoint)

    def request(self, kind, request_id="", keys=(), hint=None) -> int:
        if self._closed:
            raise RuntimeError("metadata client is closed")
        if len(self._pending) >= self._max_pending:
            raise BufferError("metadata request window is full")
        request_id_number = self._next_id
        request = Request(request_id_number, kind, request_id, list(keys), hint)
        payload = msgspec.msgpack.encode(request)
        self._next_id += 1
        self._pending.add(request_id_number)
        self._outbox.append((request_id_number, payload))
        return request_id_number

    def flush(self) -> None:
        while self._outbox:
            try:
                self.socket.send(self._outbox[0][1], zmq.NOBLOCK)
            except zmq.Again:
                break
            self._outbox.popleft()

    def drain(self) -> list[Response]:
        responses = []
        for _ in range(self._max_pending):
            try:
                payload = self.socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            response = msgspec.msgpack.decode(payload, type=Response)
            if response.id not in self._pending:
                raise ValueError(
                    f"unknown or duplicate metadata response {response.id}"
                )
            self._pending.remove(response.id)
            responses.append(response)
        return responses

    def has_pending_work(self) -> bool:
        return bool(self._pending)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.socket.close(0)
            self._outbox.clear()
            self._pending.clear()


_LOCAL_STATUSES = (["HIT", "LOCAL_G2"], ["FETCHING", "LOCAL_G2"], ["MISS", None])
_HINTED_STATUSES = _LOCAL_STATUSES + (
    ["FETCHING", "REMOTE_G2"],
    ["FETCHABLE", "REMOTE_G2"],
)


class RankQuorum:
    single = False
    rank_local = False

    def __init__(self, config, *, max_pending):
        extra = config.extra_config
        self.single = extra.get("direct_mla_single", False)
        self.rank_local = extra.get("direct_rank_local", False)
        if self.rank_local and (self.single or "direct_private_base" not in extra):
            raise ValueError("Sharded KV requires a rank-local Guard endpoint")
        self._remote = (
            self.single or self.rank_local
        ) and "direct_private_base" in extra
        self._hinted = set()
        if self.single or self.rank_local:
            size(config.parallel.world_size)
            self._groups = {g.group_id.to_bytes(4, "big") for g in config.groups}
        self.max_pending = max_pending
        self.clients = [
            MetadataClient(config, max_pending=max_pending, rank=rank)
            for rank in range(config.parallel.world_size)
        ]
        self.pending = {}
        self.owners = {}
        self.full_mask = (1 << len(self.clients)) - 1

    def request(self, kind, request_id="", keys=(), hint=None):
        if kind == "hint":
            if not self._remote:
                raise ValueError("Remote hints require a single Guard endpoint")
            if not request_id or hint is None or keys:
                raise ValueError("Expected a request-scoped Guard hint")
        elif hint is not None:
            raise ValueError("Unexpected hint on Guard metadata request")
        if len(self.pending) >= self.max_pending:
            raise BufferError("TP metadata window is full")
        order = b""
        if kind == "hint":
            from kvcr.hints.partition import request_hints

            # Every rank needs the same fetch generation. Only replicated KV
            # can partition independent actions by the hash of the full block.
            hints = request_hints(hint, len(self.clients), rank_local=self.rank_local)
            ids = [
                client.request("hint", request_id, hint=part)
                for client, part in zip(self.clients, hints, strict=True)
            ]
        elif self.single and (
            kind in ("query", "touch") or (kind == "finish" and keys)
        ):
            # Keep each IPC channel in sequence so the post-store poll remains
            # a barrier even for a rank with no keys in this batch.
            parts = [[] for _ in self.clients]
            if kind == "query":
                # One byte per requested key until the last rank replies.
                order = bytearray()
            for key in keys:
                rank = owner(key, len(self.clients))
                if key[-4:] not in self._groups:
                    raise ValueError("Unexpected Guard metadata group")
                parts[rank].append(key)
                if kind == "query":
                    order.append(rank)
            ids = [
                client.request(kind, request_id, part)
                # Even an empty owner must retire the native request.
                if part or kind == "finish"
                else client.request("poll")
                for client, part in zip(self.clients, parts, strict=True)
            ]
        else:
            if self.rank_local and any(not self._valid_key(k) for k in keys):
                raise ValueError("Unexpected sharded Guard key")
            ids = [client.request(kind, request_id, keys) for client in self.clients]
        if len(set(ids)) != 1:
            raise RuntimeError("Direct metadata rank sequence diverged")
        if kind == "hint":
            self._hinted.add(request_id)
        elif kind == "finish":
            self._hinted.discard(request_id)
        # A finish or ID reuse can arrive before the preceding replies drain.
        hinted = kind == "query" and request_id in self._hinted
        count = len(keys) if kind == "query" else 0
        self.pending[ids[0]] = {}, order, hinted, count
        return ids[0]

    def flush(self):
        for client in self.clients:
            client.flush()

    def _valid_key(self, key):
        return isinstance(key, bytes) and len(key) > 4 and key[-4:] in self._groups

    def _events(self, replies):
        # Only publish a logical key once every TP shard has finished. An
        # eviction by any rank withdraws it from the shared READY inventory.
        events = []
        for rank, reply in enumerate(replies):
            bit = 1 << rank
            for event in reply.events:
                if (
                    event.get("tier") != "LOCAL_G2"
                    or type(event.get("removed")) is not bool
                    or not isinstance(event.get("keys"), list)
                    or (
                        self.rank_local and not all(map(self._valid_key, event["keys"]))
                    )
                ):
                    raise ValueError("Expected local Guard inventory")
                changes = []
                for key in event["keys"]:
                    old = self.owners.get(key, 0)
                    new = old & ~bit if event["removed"] else old | bit
                    if new:
                        self.owners[key] = new
                    else:
                        self.owners.pop(key, None)
                    if (old == self.full_mask) != (new == self.full_mask):
                        changes.append(key)
                if changes:
                    events.append({**event, "keys": changes})
        return events

    @staticmethod
    def _validate_reply(reply, count, hinted):
        allowed = _HINTED_STATUSES if hinted else _LOCAL_STATUSES
        if len(reply.statuses) != count:
            raise ValueError("Guard owner status count mismatch")
        if reply.observations and (
            len(reply.observations) != count
            or (not hinted and any(item is not None for item in reply.observations))
        ):
            raise ValueError("Unexpected remote Guard observations")
        if any(pair not in allowed for pair in reply.statuses):
            raise ValueError("Invalid Guard owner status")

    @staticmethod
    def _rank_proofs(replies, index, status):
        proofs = []
        for reply in replies:
            obs = reply.observations[index] if reply.observations else None
            if (
                reply.statuses[index][0] != status
                or not obs
                or obs.get("status") != status
            ):
                obs = None
            proofs.append(obs)
        return proofs

    def _merge_single(self, merged, replies, order, hinted):
        for rank, reply in enumerate(replies):
            self._validate_reply(reply, order.count(rank), hinted)
            for event in reply.events:
                if (
                    event.get("tier") != "LOCAL_G2"
                    or type(event.get("removed")) is not bool
                    or not isinstance(event.get("keys"), list)
                    or not event["keys"]
                    or any(
                        owner(k, len(replies)) != rank or not self._valid_key(k)
                        for k in event["keys"]
                    )
                ):
                    raise ValueError("Invalid inventory event from Guard owner")
                # Only the owner publishes and withdraws this key. The manager
                # already maintains a set of the published local inventory.
                merged.events.append(event)
        if order:
            rows = [iter(reply.statuses) for reply in replies]
            merged.statuses = [next(rows[rank]) for rank in order]
            if hinted:
                proofs = [iter(reply.observations) for reply in replies]
                for i, rank in enumerate(order):
                    status = merged.statuses[i][0]
                    proof = next(proofs[rank], None)
                    # READY and its observation are read under separate locks.
                    # Never promote a pending probe or attach remote provenance
                    # to a local hit. The manager checks expiry and incarnation.
                    if status not in ("FETCHABLE", "MISS"):
                        proof = None
                    elif proof is None or proof.get("status") != status:
                        if status == "FETCHABLE":
                            merged.statuses[i] = ["FETCHING", "REMOTE_G2"]
                        proof = None
                    merged.observations.append(proof)
        return merged

    def _merge(self, replies, order=b"", *, hinted=False, count=0):
        if len(replies) != self.full_mask.bit_length():
            raise ValueError("Expected one Guard reply per rank")
        merged = Response(id=replies[0].id)
        for reply in replies:
            if reply.error:
                merged.error = reply.error
                return merged
            merged.stats.extend(reply.stats)
        if self.single:
            return self._merge_single(merged, replies, order, hinted)
        if hinted and not self.rank_local:
            raise ValueError("Remote query requires rank-local Guard")
        for reply in replies:
            self._validate_reply(reply, count, hinted)
        merged.events = self._events(replies)
        rows = zip(*(reply.statuses for reply in replies), strict=True)
        for i, statuses in enumerate(rows):
            proof = None
            if all(pair == ["HIT", "LOCAL_G2"] for pair in statuses):
                result = ["HIT", "LOCAL_G2"]
            elif any(pair[0] == "MISS" for pair in statuses):
                result = ["MISS", None]
                if hinted:
                    negatives = self._rank_proofs(replies, i, "MISS")
                    if any(negatives):
                        proof = {"ranks": negatives}
            elif all(pair[1] == "LOCAL_G2" for pair in statuses):
                result = ["FETCHING", "LOCAL_G2"]
            elif any(pair[0] == "FETCHING" for pair in statuses):
                result = ["FETCHING", "REMOTE_G2"]
            elif all(pair[0] == "FETCHABLE" for pair in statuses):
                # A probe can expire between query_ready and reading its
                # evidence. A single missing proof prevents a remote hit.
                parts = self._rank_proofs(replies, i, "FETCHABLE")
                if all(parts):
                    result = ["FETCHABLE", "REMOTE_G2"]
                    proof = {"ranks": parts}
                else:
                    result = ["FETCHING", "REMOTE_G2"]
            else:
                # Each load must have one complete provider. The native
                # local-only fence applies to the whole key on every rank.
                result = ["MISS", None]
            merged.statuses.append(result)
            if hinted:
                merged.observations.append(proof)
        return merged

    def drain(self):
        for rank, client in enumerate(self.clients):
            for response in client.drain():
                received = self.pending[response.id][0]
                if rank in received:
                    raise ValueError("Duplicate metadata response from one TP worker")
                received[rank] = response
        ready = []
        while self.pending:
            number = next(iter(self.pending))
            replies, order, hinted, count = self.pending[number]
            if len(replies) < len(self.clients):
                break
            ready.append(
                self._merge(
                    [replies[i] for i in range(len(self.clients))],
                    order,
                    hinted=hinted,
                    count=count,
                )
            )
            del self.pending[number]
        return ready

    def close(self):
        for client in self.clients:
            client.close()
        self.pending.clear()
        self._hinted.clear()
        self.owners.clear()
