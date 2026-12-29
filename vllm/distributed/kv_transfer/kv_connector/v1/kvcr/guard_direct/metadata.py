# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded, nonblocking scheduler IPC. Retire requests in order across all ranks."""

import hashlib
import os
from collections import deque
from itertools import repeat
from typing import Any, Literal

import msgspec
import zmq

from .placement import owner, size


class MessageID(msgspec.Struct):
    id: int


class Request(MessageID):
    kind: Literal["query", "hint", "finish", "touch", "poll"]
    request_id: str = ""
    keys: list[bytes] = []
    hint: Any = None


class Response(MessageID):
    statuses: list[list[str | None]] = []
    events: list[dict[str, Any]] = []
    error: str | None = None
    observations: list[dict[str, Any] | None] = []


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
        self.sequence = 0
        self.pending = set()
        self.outbox = deque()
        endpoint = metadata_endpoint(config, rank)
        self.socket = (context or zmq.Context.instance()).socket(zmq.DEALER)
        self.socket.linger = 0
        self.socket.set_hwm(max_pending)
        self.socket.connect(endpoint)

    def request(self, kind, request_id="", keys=(), hint=None):
        if self.socket.closed:
            raise RuntimeError("metadata client is closed")
        if len(self.pending) >= self.limit:
            raise BufferError("metadata request window is full")
        req = Request(self.sequence, kind, request_id, list(keys), hint)
        self.outbox.append(msgspec.msgpack.encode(req))
        self.pending.add(req.id)
        self.sequence += 1
        return req.id

    def flush(self):
        while self.outbox:
            try:
                self.socket.send(self.outbox[0], zmq.NOBLOCK)
            except zmq.Again:
                break
            self.outbox.popleft()

    def drain(self):
        replies = []
        for _ in range(self.limit):
            try:
                data = self.socket.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            reply = msgspec.msgpack.decode(data, type=Response)
            if reply.id not in self.pending:
                raise ValueError(f"unknown or duplicate metadata response {reply.id}")
            self.pending.remove(reply.id)
            replies.append(reply)
        return replies

    def has_pending_work(self):
        return bool(self.pending)

    def close(self):
        self.socket.close(0)
        self.outbox.clear()
        self.pending.clear()


_MISS = ["MISS", None]
_LOCAL_WAIT = ["FETCHING", "LOCAL_G2"]
_REMOTE_WAIT = ["FETCHING", "REMOTE_G2"]
_LOCAL = (["HIT", "LOCAL_G2"], _LOCAL_WAIT, _MISS)
_HINTED = (*_LOCAL, _REMOTE_WAIT, ["FETCHABLE", "REMOTE_G2"])


def query_rows(reply, count, hinted):
    allowed = _HINTED if hinted else _LOCAL
    if len(reply.statuses) != count or any(s not in allowed for s in reply.statuses):
        raise ValueError("Invalid Guard status or count")
    proofs = reply.observations
    if proofs and (
        len(proofs) != count or (not hinted and any(p is not None for p in proofs))
    ):
        raise ValueError("Unexpected remote Guard observations")
    return zip(reply.statuses, proofs or repeat(None))


def _merge_shards(row, hinted):
    """One provider per block. Partial remote proofs cannot authorize a load."""
    statuses, _ = zip(*row)
    if statuses.count(statuses[0]) == len(row):
        status = statuses[0]
    elif _MISS in statuses:
        status = _MISS
    elif all(s[1] == "LOCAL_G2" for s in statuses):
        return _LOCAL_WAIT, None
    elif _REMOTE_WAIT in statuses or _LOCAL_WAIT in statuses:
        return _REMOTE_WAIT, None
    else:
        return _MISS, None
    if hinted and status[0] in ("MISS", "FETCHABLE"):
        parts = [p if s == status else None for s, p in row]
        return status, parts if any(p is not None for p in parts) else None
    return status, None


class RankQuorum:
    def __init__(self, config, *, max_pending):
        extra = config.extra_config
        self.single = extra.get("direct_mla_single", False)
        self.rank_local = extra.get("direct_rank_local", False)
        self.remote = "direct_private_base" in extra and (
            self.single or self.rank_local
        )
        if self.rank_local and (self.single or not self.remote):
            raise ValueError("Sharded KV requires a rank-local Guard endpoint")
        width = size(config.parallel.world_size)
        if self.single or self.rank_local:
            self.groups = {g.group_id.to_bytes(4, "big") for g in config.groups}
        self.max_pending = max_pending
        self.clients = [
            MetadataClient(config, max_pending=max_pending, rank=i)
            for i in range(width)
        ]
        self.pending = {}
        self.hinted = set()
        self.owners = {}
        self.full_mask = (1 << width) - 1

    def _valid_key(self, key):
        return isinstance(key, bytes) and len(key) > 4 and key[-4:] in self.groups

    def request(self, kind, request_id="", keys=(), hint=None):
        if len(self.pending) >= self.max_pending:
            raise BufferError("TP metadata window is full")
        if (kind == "hint") != (hint is not None):
            raise ValueError("Expected a hint only on a Guard hint request")
        order = bytearray()
        clients = self.clients
        if (self.single or self.rank_local) and not all(map(self._valid_key, keys)):
            raise ValueError("Unexpected Guard metadata key")
        if kind == "hint":
            from kvcr.hints.partition import request_hints

            if not self.remote or not request_id or keys:
                raise ValueError("Expected a request-scoped Guard hint")
            parts = request_hints(hint, len(clients), rank_local=self.rank_local)
            ids = [
                c.request(kind, request_id, hint=h)
                for c, h in zip(clients, parts, strict=True)
            ]
        elif self.single and (keys or kind in ("query", "touch")):
            # Send one message per rank to preserve ordering, including empty owners.
            shards = [[] for _ in clients]
            for key in keys:
                rank = owner(key, len(clients))
                shards[rank].append(key)
                if kind == "query":
                    order.append(rank)
            ids = [
                c.request(kind, request_id, part)
                if part or kind == "finish"
                else c.request("poll")
                for c, part in zip(clients, shards, strict=True)
            ]
        else:
            ids = [c.request(kind, request_id, keys) for c in clients]
        if ids.count(ids[0]) != len(ids):
            raise RuntimeError("Direct metadata rank sequence diverged")
        if kind == "hint":
            self.hinted.add(request_id)
        elif kind == "finish":
            self.hinted.discard(request_id)
        # Finish and ID reuse may arrive before preceding replies drain.
        hinted = kind == "query" and request_id in self.hinted
        count = len(keys) if kind == "query" else 0
        self.pending[ids[0]] = [None] * len(clients), order, hinted, count
        return ids[0]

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
            if (self.single or self.rank_local) and not all(map(self._valid_key, keys)):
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
                if (old == self.full_mask) != (new == self.full_mask):
                    changes.append(key)
            if changes:
                yield {**event, "keys": changes}

    def _merge(self, replies, order=b"", *, hinted=False, count=0):
        if len(replies) != len(self.clients):
            raise ValueError("Expected one Guard reply per rank")
        if hinted and not (self.single or self.rank_local):
            raise ValueError("Remote query requires rank-local Guard")
        for reply in replies:
            if reply.error is not None:
                return Response(replies[0].id, error=reply.error)
        streams = [
            query_rows(r, order.count(rank) if self.single else count, hinted)
            for rank, r in enumerate(replies)
        ]
        result = Response(replies[0].id)
        for rank, r in enumerate(replies):
            result.events.extend(self._events(rank, r.events))
        if self.single:
            if not hinted:
                result.statuses = [next(streams[i])[0] for i in order]
                return result
            rows = (next(streams[i]) for i in order)
        else:
            rows = (_merge_shards(row, hinted) for row in zip(*streams, strict=True))

        for status, proof in rows:
            if hinted:
                if proof is not None:
                    from kvcr.hints.readiness import merge_evidence

                    parts = [proof] if self.single else proof
                    proof = merge_evidence(status[0], parts, sharded=not self.single)
                if status[0] == "FETCHABLE" and proof is None:
                    status = _REMOTE_WAIT
                result.observations.append(proof)
            result.statuses.append(status)
        return result

    def flush(self):
        for client in self.clients:
            client.flush()

    def drain(self):
        for rank, client in enumerate(self.clients):
            for response in client.drain():
                received = self.pending[response.id][0]
                if received[rank] is not None:
                    raise ValueError("Duplicate metadata response from one TP worker")
                received[rank] = response
        ready = []
        while self.pending:
            number = next(iter(self.pending))
            replies, order, hinted, count = self.pending[number]
            if not all(replies):
                break
            ready.append(self._merge(replies, order, hinted=hinted, count=count))
            del self.pending[number]
        return ready

    def close(self):
        for client in self.clients:
            client.close()
        self.pending.clear()
        self.hinted.clear()
        self.owners.clear()
