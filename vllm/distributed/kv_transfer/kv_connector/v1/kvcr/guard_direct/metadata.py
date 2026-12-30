# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded, nonblocking scheduler IPC. Retire requests in order across all ranks."""

import hashlib
import os
from collections import deque
from typing import Any, Literal

import msgspec
import zmq

from .placement import owner, rank_ports, size


class MessageID(msgspec.Struct):
    id: int


class Request(MessageID, omit_defaults=True):
    kind: Literal["query", "hint", "finish", "touch", "poll"]
    request_id: str = ""
    keys: list[bytes] = []
    hint: Any = None
    peer: Literal["allow", "only"] | None = None


class Response(MessageID, omit_defaults=True):
    statuses: list[int] = []
    events: list[dict[str, Any]] = []
    error: str | None = None
    peer_expiry: float | None = None


def metadata_endpoint(config, rank) -> str:
    directory = os.getenv("KVCR_DIRECT_META_DIR", "")
    identity = [config.engine_id, config.parallel.data_parallel_index, rank]
    digest = hashlib.sha256(msgspec.msgpack.encode(identity)).hexdigest()[:24]
    path = os.path.join(directory, f"kvcr-direct-{digest}.sock")
    if not os.path.isabs(directory) or len(os.fsencode(path)) > 100:
        raise ValueError("KVCR_DIRECT_META_DIR requires a short absolute socket path")
    return f"ipc://{path}"


class MetadataClient:
    """One DEALER per rank. Every message, even a poll, needs an acknowledgement."""

    def __init__(self, config, *, rank, context=None, max_pending=1024):
        if max_pending <= 0:
            raise ValueError("max_pending must be positive")
        self.limit = max_pending
        self.outbox = deque()
        endpoint = metadata_endpoint(config, rank)
        self.socket = (context or zmq.Context.instance()).socket(zmq.DEALER)
        self.socket.linger = 0
        self.socket.set_hwm(max_pending)
        self.socket.connect(endpoint)

    def flush(self):
        while self.outbox:
            try:
                self.socket.send(self.outbox[0], zmq.NOBLOCK)
            except zmq.Again:
                break
            self.outbox.popleft()

    def drain(self):
        for _ in range(self.limit):
            try:
                data = self.socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            yield msgspec.msgpack.decode(data, type=Response)

    def close(self):
        self.socket.close(0)
        self.outbox.clear()


# A missing or pending slice blocks a hit. A single peer slice makes it P2P.
MISS, PENDING, REMOTE, LOCAL = range(4)
_ALLOWED = frozenset((MISS, PENDING, REMOTE, LOCAL))


def query_rows(reply, count):
    rows = reply.statuses
    if len(rows) != count or (
        rows.count(LOCAL) != count and not _ALLOWED.issuperset(rows)
    ):
        raise ValueError("Invalid Guard status or count")
    return rows


def merge_local(streams):
    # A fully ready rank places no constraints on the other ranks.
    partial = [rows for rows in streams if rows.count(LOCAL) != len(rows)]
    if not partial:
        return streams[0]
    if all(rows == partial[0] for rows in partial[1:]):
        return partial[0]
    return [min(row) for row in zip(*partial, strict=True)]


class RankQuorum:
    def __init__(self, config, *, max_pending):
        extra = config.extra_config
        self.single = extra.get("direct_mla_single", False)
        self.rank_local = extra.get("direct_rank_local", False)
        self.remote = rank_ports(extra) and (self.single or self.rank_local)
        if self.rank_local and (self.single or not self.remote):
            raise ValueError("Sharded KV requires a rank-local Guard endpoint")
        width = size(config.parallel.world_size)
        self.groups = {g.group_id.to_bytes(4, "big") for g in config.groups}
        self.max_pending = max_pending
        self.clients = [
            MetadataClient(config, max_pending=max_pending, rank=i)
            for i in range(width)
        ]
        self.pending = {}
        self.sequence = 0
        self.owners = {}
        self.full_mask = (1 << width) - 1
        self.inventory_complete = True
        self.peer_requests = set()

    def _valid_key(self, key):
        return isinstance(key, bytes) and len(key) > 4 and key[-4:] in self.groups

    def request(self, kind, request_id="", keys=(), hint=None, *, peer=None):
        if not self.clients:
            raise RuntimeError("metadata client is closed")
        if len(self.pending) >= self.max_pending:
            raise BufferError("TP metadata window is full")
        if (kind == "hint") != (hint is not None):
            raise ValueError("Expected a hint only on a Guard hint request")
        if peer and (not self.remote or kind != "query" or not request_id):
            raise ValueError("Peer lookup requires a routed request")
        seq = self.sequence
        order = bytearray()
        clients = self.clients
        if not all(map(self._valid_key, keys)):
            raise ValueError("Unexpected Guard metadata key")
        if kind == "hint":
            from kvcr.hints.dispatcher import filter_hint_actions

            if not self.remote or not request_id or keys:
                raise ValueError("Expected a request-scoped Guard hint")
            # Only rank zero reports rejected actions. Encode valid advice once.
            valid = filter_hint_actions(hint)
            first = msgspec.msgpack.encode(Request(seq, kind, request_id, hint=hint))
            frames = [first] * len(clients)
            if valid is not hint:
                rest = msgspec.msgpack.encode(
                    Request(seq, kind, request_id, hint=valid)
                )
                frames[1:] = [rest] * (len(clients) - 1)
        elif self.single and (keys or kind in ("query", "touch")):
            # Send one message per rank to preserve ordering, including empty owners.
            shards = [[] for _ in clients]
            for key in keys:
                rank = owner(key, len(clients))
                shards[rank].append(key)
                if kind == "query":
                    order.append(rank)
            frames = [
                msgspec.msgpack.encode(
                    Request(seq, kind, request_id, part, peer=peer)
                    if part or kind == "finish"
                    else Request(seq, "poll")
                )
                for part in shards
            ]
        else:
            # Shared rank-local keys need one encoding, even at TP > 1.
            frame = msgspec.msgpack.encode(
                Request(seq, kind, request_id, list(keys), peer=peer)
            )
            frames = [frame] * len(clients)
        for client, frame in zip(clients, frames, strict=True):
            client.outbox.append(frame)
        if peer:
            self.peer_requests.add(request_id)
        elif kind == "finish":
            self.peer_requests.discard(request_id)
        self.sequence += 1
        count = len(keys) if kind == "query" else 0
        self.pending[seq] = [None] * len(clients), order, count
        return seq

    def _events(self, rank, events):
        bit = 1 << rank
        for event in events:
            keys, removed = event.get("keys"), event.get("removed")
            if (
                event.get("tier") != "LOCAL_G2"
                or type(removed) is not bool
                or not isinstance(keys, list)
            ):
                raise ValueError("Expected local Guard inventory")
            if not all(map(self._valid_key, keys)):
                raise ValueError("Unexpected Guard inventory key")
            if self.single:
                if not keys or any(owner(k, len(self.clients)) != rank for k in keys):
                    raise ValueError("Invalid inventory event from Guard owner")
                yield event
                continue
            # Publish on the last arrival and withdraw on the first eviction.
            changes = []
            for key in keys:
                old = self.owners.get(key, 0)
                new = old & ~bit if removed else old | bit
                if new:
                    self.owners[key] = new
                else:
                    self.owners.pop(key, None)
                # A hit confirmed by query can lack a bit after failed recovery.
                if (removed and not self.inventory_complete) or (
                    (old == self.full_mask) != (new == self.full_mask)
                ):
                    changes.append(key)
            # A mixed hit can depend on just one local slice. Invalidate
            # request observations without publishing a partial block.
            if self.peer_requests and len(changes) != len(keys):
                yield {**event, "partial": True}
            if changes:
                yield {**event, "keys": changes}

    def _merge(self, replies, order=b"", *, count=0):
        if len(replies) != len(self.clients):
            raise ValueError("Expected one Guard reply per rank")
        for reply in replies:
            if reply.error is not None:
                return Response(replies[0].id, error=reply.error)
        streams = [
            query_rows(r, order.count(rank) if self.single else count)
            for rank, r in enumerate(replies)
        ]
        result = Response(replies[0].id)
        if result.id == 0:
            # Build the full pre-restart picture before a live store or
            # eviction on an earlier rank can change a block's quorum.
            for rank, r in enumerate(replies):
                if r.events and r.events[0].get("recovered"):
                    snapshot = r.events.pop(0)
                    if snapshot["keys"] is None:
                        self.inventory_complete = False
                    else:
                        result.events.extend(self._events(rank, [snapshot]))
        for rank, r in enumerate(replies):
            if r.peer_expiry is not None:
                result.peer_expiry = min(
                    result.peer_expiry or r.peer_expiry, r.peer_expiry
                )
            result.events.extend(self._events(rank, r.events))
        if self.single:
            streams = [iter(rows) for rows in streams]
            result.statuses = [next(streams[i]) for i in order]
        else:
            result.statuses = merge_local(streams)
        return result

    def flush(self):
        for client in self.clients:
            client.flush()

    def drain(self):
        for rank, client in enumerate(self.clients):
            for response in client.drain():
                if response.id not in self.pending:
                    raise ValueError(f"Unknown metadata response {response.id}")
                received = self.pending[response.id][0]
                if received[rank] is not None:
                    raise ValueError("Duplicate metadata response from one TP worker")
                received[rank] = response
        ready = []
        while self.pending:
            number = next(iter(self.pending))
            replies, order, count = self.pending[number]
            if not all(replies):
                break
            ready.append(self._merge(replies, order, count=count))
            del self.pending[number]
        return ready

    def close(self):
        for client in self.clients:
            client.close()
        self.clients.clear()
        self.pending.clear()
        self.owners.clear()
