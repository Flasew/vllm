# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the direct KVCR adapter and its sharded Guard endpoint."""

import importlib.util
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
import zmq

from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct import (
    metadata,
    placement,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.layout import (
    PackedLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.metadata import (
    LOCAL,
    MISS,
    PENDING,
    RankQuorum,
    Response,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.worker import (
    DirectIOActor,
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
    actor = DirectIOActor(_config(), SimpleNamespace(labels=("p0",)))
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
        cache=OffloadingCacheConfig(block, 1),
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
def quorum(monkeypatch, clients):
    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    with closing(RankQuorum(_config(), max_pending=8)) as quorum:
        yield quorum


HASHES = (2, 0, 6, 3)
KEYS = tuple(make_offload_key(n.to_bytes(8, "big"), 0) for n in HASHES)


@pytest.fixture
def hint():
    return {
        "protocol_version": "0.1",
        "message_id": "m",
        "actions": [
            dict(
                action_id="a",
                action_type="kv.fetch",
                action_version="1.0",
                payload=dict(
                    source_control_endpoint="tcp://source:1",
                    block_hashes=list(HASHES),
                ),
            )
        ],
    }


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


def test_replica_quorum_and_withdrawal(clients):
    with closing(RankQuorum(_config(single=False), max_pending=8)) as quorum:
        # Three reporters are insufficient. The last rank publishes the key,
        # then withdraws it on eviction, even though all other ranks still hit.
        for changed, removed, published in [
            ({0, 1, 2}, False, False),
            ({3}, False, True),
            ({3}, True, True),
        ]:
            query = quorum.request("query", "r", KEYS[:1])
            event = dict(removed=removed, tier="LOCAL_G2", keys=list(KEYS[:1]))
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
            [merged] = quorum.drain()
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
    layout = PackedLayout(_config(single=False, sizes=sizes), caches)
    ids = [1, 3, 17]
    pointers = resolve_device_pointers(GPULoadStoreSpec(ids, [len(ids)], [0]), caches)
    keys = KEYS[: len(ids)]
    assert list(layout.map_indices(keys, pointers).values()) == ids
    pointers.ptrs[-1] += 1
    with pytest.raises(ValueError, match="span different blocks"):
        layout.map_indices(keys, pointers)


def test_gpu_job_releases_after_completion_and_quiescence():
    from kvcr.types import MemoryRef, TransferError

    from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.jobs import (
        GPUHazards,
        IOJob,
    )

    hazards = GPUHazards("gpu", ["k", "v"])
    visibility = Mock()
    job = IOJob(4, "load", "r", {KEYS[0]: 7}, None, 128)
    assert job.try_result(hazards, visibility) is None
    job.pending_keys.clear()
    ref = MemoryRef(end_point_name="gpu", label="v", element_index=7)
    for handle in (9, 10):
        hazards.observe(
            TransferError(
                "timeout",
                handle,
                destination_owner="framework",
                destination_regions=[ref],
            )
        )
    hazards.observe(
        TransferError(
            "done",
            9,
            state="quiesced",
            destination_owner="framework",
            destination_regions=[ref],
        )
    )
    assert job.try_result(hazards, visibility) is None
    visibility.complete_reads.assert_not_called()
    hazards.observe(
        TransferError(
            "done",
            10,
            state="quiesced",
            destination_owner="framework",
            destination_regions=[ref],
        )
    )
    result = job.try_result(hazards, visibility)
    assert result.job_id == 4 and result.success
    visibility.complete_reads.assert_called_once_with()


@pytest.mark.parametrize("bad", [[], [255], [-1]])
def test_quorum_checks_every_rank_even_when_others_hit(clients, bad):
    with closing(RankQuorum(_config(single=False), max_pending=8)) as quorum:
        qid = quorum.request("query", "r", KEYS[:1])
        for i, client in enumerate(clients):
            rows = bad if i == 3 else [LOCAL]
            client.drain.return_value = [Response(qid, statuses=rows)]
        with pytest.raises(ValueError, match="status"):
            quorum.drain()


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
    assert _worker_query(actor, KEYS).statuses == [
        LOCAL,
        MISS,
        LOCAL,
        LOCAL,
    ]
    actor.client.query.assert_called_once_with(KEYS, None)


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
