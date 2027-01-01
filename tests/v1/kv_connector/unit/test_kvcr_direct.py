# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the direct KVCR adapter and its sharded Guard endpoint."""

import importlib.util
from contextlib import closing
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
import zmq

from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct import (
    jobs,
    layout,
    metadata,
    placement,
    worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.metadata import (
    LOCAL,
    MISS,
    PENDING,
    REMOTE,
    RankQuorum,
    Response,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
    CopyRun,
    GPULoadStoreSpec,
    make_offload_key,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("kvcr") is None, reason="KVCR is not installed"
)


@pytest.fixture
def actor():
    actor = worker.DirectIOActor(_config(), SimpleNamespace(labels=("p0",)))
    actor.client = Mock()
    actor.client.poll_completed.return_value = []
    return actor


def _worker_query(actor, keys):
    request = metadata.Request(id=1, kind="query", keys=keys, request_id="req")
    reply = Response(1)
    actor._dispatch(request, reply)
    return reply


@pytest.mark.parametrize("width", [1, 2, 3, 4, 8, 255, 256])
def test_owner_uses_hash_without_group_id(monkeypatch, width):
    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    for raw in [b"\xff", bytes(range(8)), bytes(range(32)), b"\xff" * 32]:
        expected = int.from_bytes(raw[-8:], "big") % width
        for group in (0, 1, 513):
            assert placement.owner(make_offload_key(raw, group), width) == expected


def _config(*, single=True, sizes=(128,), rank_local=False, block=64, width=4):
    return OffloadingConfig(
        groups=(OffloadingGroupConfig(block, tuple(map(str, range(len(sizes)))), 0),),
        worker_kv_bytes_per_block=sum(sizes),
        enable_kv_cache_events=False,
        extra_config={
            "direct_mla_single": single,
            "direct_rank_local": rank_local,
            "router_hint_block_size": block,
            **({"direct_rank_ports": True} if single or rank_local else {}),
        },
        engine_id="test",
        model=OffloadingModelConfig("test", "fp8_ds_mla" if single else "float16"),
        cache=OffloadingCacheConfig(block, 1, "sha256"),
        parallel=OffloadingParallelConfig(
            0, width, width, width, 1, 1, 1, 0, 1, None, False
        ),
        replicated_layout=single and width > 1,
    )


@pytest.fixture
def clients(monkeypatch, request):
    # Only the IPC boundary is simulated. Use the real quorum and wire replies.
    width = getattr(request, "param", 4)
    clients = [Mock(spec=metadata.MetadataClient) for _ in range(width)]
    for client in clients:
        client.outbox = []
        client.drain.return_value = []
    monkeypatch.setattr(metadata, "MetadataClient", Mock(side_effect=clients))
    return clients


def _sent(client):
    return [
        msgspec.msgpack.decode(frame, type=metadata.Request) for frame in client.outbox
    ]


@pytest.fixture
def sharded_quorum(clients):
    with closing(RankQuorum(_config(single=False), max_pending=8)) as quorum:
        yield quorum


@pytest.fixture
def quorum(monkeypatch, clients):
    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    with closing(RankQuorum(_config(), max_pending=8)) as quorum:
        yield quorum


def _event(keys, removed=False, **options):
    return dict(tier="LOCAL_G2", keys=keys, removed=removed, **options)


HASHES = (2, 0, 6, 3)
KEYS = tuple(make_offload_key(n.to_bytes(8, "big"), 0) for n in HASHES)


@pytest.fixture
def hint():
    payload = dict(source_control_endpoint="tcp://source:1", block_hashes=list(HASHES))
    action = dict(
        action_id="a", action_type="kv.fetch", action_version="1.0", payload=payload
    )
    return dict(protocol_version="0.1", message_id="m", actions=[action])


def test_hint_requires_scoped_control_message(quorum, clients, hint):
    with pytest.raises(ValueError):
        quorum.request("hint", hint=hint)
    with pytest.raises(ValueError):
        quorum.request("query", "r", KEYS, hint=hint)
    with pytest.raises(ValueError):
        quorum.request("hint", "r")
    for client in clients:
        assert not client.outbox
    mixed = dict(hint, actions=[None, *hint["actions"]])
    quorum.request("hint", "r", hint=mixed)
    assert _sent(clients[0])[0].hint == mixed
    assert all(_sent(c)[0].hint == hint for c in clients[1:])


def test_finish_retires_hint_even_when_refresh_fails(actor):
    actor.client.align_sequence.side_effect = RuntimeError("unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        actor._dispatch(metadata.Request(1, "finish", "busy", list(KEYS)), Response(1))
    actor._poll()
    actor.client.discard_hint.assert_called_once_with("busy")


def test_replica_quorum_and_withdrawal(sharded_quorum, clients):
    # Three reporters are insufficient. The last rank publishes the key,
    # then withdraws it on eviction, even though all other ranks still hit.
    for changed, removed, published in [
        ({0, 1, 2}, False, False),
        ({3}, False, True),
        ({3}, True, True),
    ]:
        query = sharded_quorum.request("query", "r", KEYS[:1])
        event = _event(list(KEYS[:1]), removed=removed)
        complete = published and not removed
        for rank, client in enumerate(clients):
            hit = rank < 3 or complete
            status = LOCAL if hit else MISS
            client.drain.return_value = [
                Response(
                    query,
                    statuses=[status],
                    events=[event] if rank in changed else [],
                )
            ]
        [merged] = sharded_quorum.drain()
        expected = LOCAL if complete else MISS
        assert merged.statuses == [expected]
        assert merged.events == ([event] if published else [])


def test_layout_rejects_wrong_address(monkeypatch):
    monkeypatch.setenv("DIRECT_TP_SIZE", "4")
    sizes = (41984, 8448)
    tensors, refs = [], []
    for i, size in enumerate(sizes):
        # Resolve padded page addresses on CPU without allocating GPU memory.
        tensor = Mock(shape=(64, size))
        tensor.device.type = "cuda"
        tensor.device.index = 2
        tensor.data_ptr.return_value = 2**40 + i * 2**28
        tensor.element_size.return_value = 1
        tensor.stride.side_effect = (size + 32, 1).__getitem__
        tensors.append(CanonicalKVCacheTensor(tensor, size + 32))
        runs = (CopyRun(0, 0, size, 1, size, size),)
        mapping = CanonicalPageMapping(size, size, runs, 1, 0, True)
        refs.append(CanonicalKVCacheRef(i, size, mapping))
    caches = CanonicalKVCaches(tensors, [refs])
    packed = layout.PackedLayout(_config(single=False, sizes=sizes), caches)
    ids = [1, 3, 17]
    pointers = resolve_device_pointers(GPULoadStoreSpec(ids, [len(ids)], [0]), caches)
    keys = KEYS[: len(ids)]
    assert list(packed.map_indices(keys, pointers).values()) == ids
    pointers.ptrs[-1] += 1
    with pytest.raises(ValueError, match="span different blocks"):
        packed.map_indices(keys, pointers)


@pytest.fixture
def client():
    transport = Mock()
    transport.request.side_effect = iter(range(12))
    transport.drain.return_value = []
    return transport


def test_gpu_job_releases_after_completion_and_quiescence():
    from kvcr.types import MemoryRef, TransferError

    hazards = jobs.GPUHazards("gpu", ["k", "v"])
    visibility = Mock()
    job = jobs.IOJob(4, "load", "r", {KEYS[0]: 7}, None, 128)
    assert job.try_result(hazards, visibility) is None
    job.pending_keys.clear()
    ref = MemoryRef(end_point_name="gpu", label="v", element_index=7)
    transfer = partial(
        TransferError, destination_owner="framework", destination_regions=[ref]
    )
    for handle in (9, 10):
        hazards.observe(transfer("timeout", handle))
    hazards.observe(transfer("done", 9, state="quiesced"))
    assert job.try_result(hazards, visibility) is None
    visibility.complete_reads.assert_not_called()
    hazards.observe(transfer("done", 10, state="quiesced"))
    result = job.try_result(hazards, visibility)
    assert result.job_id == 4 and result.success
    visibility.complete_reads.assert_called_once_with()


@pytest.mark.parametrize("bad", [[], [255], [-1]])
def test_quorum_checks_every_rank_even_when_others_hit(sharded_quorum, clients, bad):
    qid = sharded_quorum.request("query", "r", KEYS[:1])
    for i, client in enumerate(clients):
        rows = bad if i == 3 else [LOCAL]
        client.drain.return_value = [Response(qid, statuses=rows)]
    with pytest.raises(ValueError, match="status"):
        sharded_quorum.drain()


def test_hint_is_forwarded_and_retired_after_the_transfer(actor, hint):
    actor._dispatch(metadata.Request(0, "hint", "req", hint=hint), Response(0))
    args = actor.client.submit_hint.call_args.args
    assert args[1] == "req" and args[0].message_id == "m"
    actor.jobs[3] = Mock(request_id="req")
    actor._dispatch(metadata.Request(1, "finish", "req"), Response(1))
    actor.client.discard_hint.assert_not_called()
    actor.jobs.clear()
    actor._poll()
    actor.client.discard_hint.assert_called_once_with("req")


def test_fetch_only_delivers_confirmed_peer_rows(actor, monkeypatch):
    from kvcr.types import CacheTier, QueryStatus

    clock = Mock(return_value=0)
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=clock))
    peer = QueryStatus.FETCHABLE, CacheTier.REMOTE_G2
    local = QueryStatus.HIT, CacheTier.LOCAL_G2
    actor.client.query.return_value = [peer, local] * 2
    actor.client.probe.return_value = 7
    reply = Response(1)
    for _ in range(2):
        actor._query("r", KEYS, reply, "allow")
        assert reply.statuses == [PENDING, LOCAL] * 2
    actor.client.query.assert_called_with(KEYS, "r")
    actor.client.probe.assert_called_once_with(
        list(KEYS[::2]), "r", expected_layout=["p0"]
    )
    actor.client.poll_completed.return_value = [
        (7, {k: SimpleNamespace(success=True) for k in KEYS[::2]})
    ]
    actor._poll()
    actor._query("r", KEYS, reply, "allow")
    assert reply.statuses == [REMOTE, LOCAL] * 2
    actor.client.query.return_value = [peer, peer]
    actor.client.deliver.side_effect = [8, 9]
    assert reply.peer_expiry == actor.peer_ttl
    actor.incoming.put(jobs.IOJob(0, "load", "r", dict(zip(KEYS, range(4))), None, 128))
    actor._ingest()
    job = actor.jobs[0]
    actor._launch()
    actor._launch()
    remote, local = actor.client.deliver.call_args_list
    assert remote.kwargs["request_id"] == "r"
    assert remote.args[0].element_indices == [0, 2]
    assert local.kwargs["request_id"] is None
    assert local.args[0].element_indices == [1, 3]
    clock.return_value = actor.peer_ttl
    stale = actor.jobs[1] = jobs.IOJob(1, "load", "r", {KEYS[0]: 4}, None, 128)
    actor._launch()
    assert stale.failed and not stale.pending_keys and job.pending_keys == set(KEYS)
    assert actor.client.deliver.call_count == 2


def test_fetch_groups_sources_before_chunking(actor):
    from kvcr.types import CacheTier, QueryStatus

    actor.chunk_limit = 2
    actor.peer_reads["r"] = dict.fromkeys(KEYS[1:], (REMOTE, float("inf")))
    actor.client.query.side_effect = lambda keys, rid: (
        [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)] * len(keys)
    )
    actor.client.deliver.side_effect = [1, 2, 3]
    actor.incoming.put(jobs.IOJob(0, "load", "r", dict(zip(KEYS, range(4))), None, 128))
    actor._ingest()
    for _ in range(3):
        actor._launch()
    assert [c.args[0].element_indices for c in actor.client.deliver.call_args_list] == [
        [1, 2],
        [3],
        [0],
    ]


def test_mixed_rank_replies_preserve_misses_and_pending_writes(sharded_quorum, clients):
    hit, miss, wait = LOCAL, MISS, PENDING
    for responding in (1, 2):
        qid = sharded_quorum.request("query", "r", KEYS)
        for rank, client in enumerate(clients):
            rows = [hit] * 4
            if rank < responding:
                rows = [hit, wait, miss, wait] if rank == 0 else [hit, hit, wait, miss]
            client.drain.return_value = [Response(qid, statuses=rows)]
        [reply] = sharded_quorum.drain()
        assert reply.statuses == [hit, wait, miss, wait if responding == 1 else miss]


def test_reply_retries_until_sent_or_scheduler_disconnects(actor):
    socket = Mock()
    poll = msgspec.msgpack.encode(metadata.Request(1, "poll"))
    socket.recv_multipart.side_effect = [[b"id", poll], zmq.Again()]
    socket.send_multipart.side_effect = [zmq.Again(), zmq.ZMQError(zmq.EHOSTUNREACH)]
    actor._dispatch = Mock()
    actor._metadata(socket)
    actor._metadata(socket)
    actor._dispatch.assert_called_once()
    first, retry = socket.send_multipart.call_args_list
    assert first == retry
    assert actor._reply is None


def test_local_query_preserves_order(actor):
    from kvcr.types import CacheTier, QueryStatus

    hit = QueryStatus.HIT, CacheTier.LOCAL_G2
    miss = QueryStatus.MISS, None
    actor.client.query.return_value = [hit, miss, hit, hit]
    assert _worker_query(actor, KEYS).statuses == [LOCAL, MISS, LOCAL, LOCAL]
    actor.client.query.assert_called_once_with(KEYS, None)


@pytest.mark.parametrize("kind", ["load", "store"])
def test_transfer_batch_keeps_all_pieces_on_the_same_gpu_row(kind):

    actor = worker.DirectIOActor(_config(), SimpleNamespace(labels=("k", "v")))
    actor.client = Mock()
    rows = [8, 2, 11, 4]
    actor.jobs[0] = jobs.IOJob(0, kind, "r", dict(zip(KEYS, rows)), None, 128)
    actor._launch()
    submit = actor.client.deposit if kind == "store" else actor.client.deliver
    batch = submit.call_args.args[0]
    if kind == "store":
        submit.assert_called_once_with(batch, expected_layout=["k", "v"])
    assert tuple(batch.keys) == KEYS and tuple(batch.labels) == ("k", "v")
    assert batch.end_point_name == actor.agent and batch.element_indices == rows


def test_replicated_lookup_returns_original_order_with_empty_owner(quorum, clients):
    qid = quorum.request("query", "r", KEYS)
    hit, miss, wait = LOCAL, MISS, PENDING
    for client, rows in zip(clients, ([hit], [], [wait, miss], [hit]), strict=True):
        client.drain.return_value = [Response(qid, statuses=rows)]
    assert _sent(clients[1]) == [metadata.Request(qid, "poll")]
    assert _sent(clients[2]) == [
        metadata.Request(qid, "query", "r", [KEYS[0], KEYS[2]])
    ]
    [merged] = quorum.drain()
    assert merged.statuses == [wait, hit, miss, hit]


def test_invalid_native_hit_tier_is_rejected(actor):
    from kvcr.types import CacheTier, QueryStatus

    actor.client.query.return_value = [(QueryStatus.HIT, CacheTier.REMOTE_G2)]
    with pytest.raises(ValueError, match="status"):
        _worker_query(actor, KEYS[:1])


def test_duplicate_rank_reply_cannot_complete_a_quorum(quorum, clients):
    seq = quorum.request("poll")
    clients[0].drain.return_value = [Response(seq), Response(seq)]
    with pytest.raises(ValueError, match="Duplicate"):
        quorum.drain()
