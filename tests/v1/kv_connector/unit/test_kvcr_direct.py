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
    connector,
    metadata,
    placement,
    spec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.layout import (
    PackedLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.manager import (
    DirectGuardManager,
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
from vllm.v1.kv_hints import KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
    CopyRun,
    GPULoadStoreSpec,
    LookupResult,
    ReqContext,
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
def test_owner_matches_native_sharding(monkeypatch, width):
    from kvcr.hints.partition import shard_for_hash

    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    for raw in [b"\xff", bytes(range(8)), bytes(range(32)), b"\xff" * 32]:
        expected = shard_for_hash(int.from_bytes(raw[-8:], "big"), width)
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
            **({"direct_private_base": 5000} if single or rank_local else {}),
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


@pytest.mark.parametrize("replicated", [True, False])
def test_placement_uses_transfer_config(monkeypatch, replicated):
    from vllm.config.kv_transfer import KVCacheAccess

    # A stale process environment must not determine the new instance's layout.
    monkeypatch.setenv("DIRECT_MLA_FANOUT", "" if replicated else "nixl")
    cfg = SimpleNamespace(kv_connector_extra_config={"direct_mla_single": replicated})
    access = connector.KVCRDirectGuardConnector.kv_cache_access(cfg)
    assert access & KVCacheAccess.REGISTERS
    assert bool(access & KVCacheAccess.EXPORTS_FABRIC) == replicated


@pytest.fixture
def client():
    transport = Mock()
    transport.request.side_effect = iter(range(12))
    transport.drain.return_value = []
    return transport


@pytest.mark.parametrize("after_idle", [False, True])
def test_lookup_processes_replies_at_schedule_end(client, after_idle):
    config = _config()
    config.extra_config.update(
        metadata_inventory_gate=True, metadata_max_keys_per_request=1
    )
    manager = DirectGuardManager(config, client=client)
    context = ReqContext("waiting")
    key = KEYS[0]
    try:
        if after_idle:
            manager.on_schedule_end(None)
            assert not manager.has_pending_work()
            # A standalone prefetch finished after the last poll.
            events = [dict(tier="LOCAL_G2", keys=[key], removed=False)]
        else:
            manager._local_ready.add(key)
            events = []
        assert manager.lookup(key, context) == LookupResult.RETRY
        assert manager.lookup(KEYS[1], context) == LookupResult.MISS
        manager.on_schedule_end(None)
        [rid] = manager._queries
        client.drain.reset_mock()
        client.drain.side_effect = [
            [Response(rid, statuses=[LOCAL], events=events)],
            [],
        ]
        assert manager.lookup(key, context) == LookupResult.RETRY
        client.drain.assert_not_called()
        manager.on_schedule_end(None)
        assert manager.lookup(key, context) == LookupResult.HIT
        assert manager.lookup(KEYS[1], ReqContext("next")) == LookupResult.MISS
    finally:
        manager.shutdown()


def test_repeated_stores_keep_source_order_and_post_failure_barrier(client):
    from vllm.v1.kv_offload.base import StoreTrigger

    config = _config()
    config.extra_config.update(metadata_inventory_gate=True, enable_telemetry=True)
    manager = DirectGuardManager(config, client=client)
    context = ReqContext("repeated")
    trigger = StoreTrigger.ON_COMPUTE
    try:
        manager.on_new_request(context)
        manager._local_ready.update(KEYS[::2])
        output = manager.prepare_store(KEYS, context, trigger=trigger)
        assert output.keys_to_store == list(KEYS)
        assert output.store_spec.keys == KEYS
        other = ReqContext("overlapping")
        manager.on_new_request(other)
        second = manager.prepare_store(KEYS, other, trigger=trigger)
        assert second.keys_to_store == list(KEYS)
        assert second.store_spec.request_id == other.req_id
        manager.complete_store(KEYS, other, trigger=trigger)
        assert not manager._post_store_poll
        manager.on_schedule_end(None)
        old_poll = manager._poll_id
        manager.complete_store(KEYS, context, trigger=trigger, success=False)
        assert manager.has_pending_work()
        client.drain.side_effect = [[Response(id=old_poll)], []]
        manager.on_schedule_end(None)
        assert manager.has_pending_work()
        poll = manager._poll_id
        assert poll is not None and poll != old_poll
        removal = {"tier": "LOCAL_G2", "keys": [KEYS[0]], "removed": True}
        client.drain.side_effect = [[Response(id=poll, events=[removal])], []]
        manager.on_schedule_end(None)
        assert not manager.has_pending_work()
        assert KEYS[0] not in manager._local_ready
        assert manager.lookup(KEYS[0], context) == LookupResult.MISS
    finally:
        manager.shutdown()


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


def test_mixed_rank_replies_preserve_misses_and_pending_writes(clients):
    hit, miss, wait = LOCAL, MISS, PENDING
    with closing(RankQuorum(_config(single=False), max_pending=8)) as quorum:
        for partial in (1, 2):
            qid = quorum.request("query", "r", KEYS)
            for rank, client in enumerate(clients):
                rows = [hit] * 4
                if rank < partial:
                    rows = (
                        [hit, wait, miss, wait] if rank == 0 else [hit, hit, wait, miss]
                    )
                client.drain.return_value = [Response(qid, statuses=rows)]
            [reply] = quorum.drain()
            assert reply.statuses == [hit, wait, miss, wait if partial == 1 else miss]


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


@pytest.mark.parametrize("kind", ["load", "store"])
def test_transfer_batch_keeps_all_pieces_on_the_same_gpu_row(kind):
    from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.jobs import (
        IOJob,
    )

    actor = DirectIOActor(_config(), SimpleNamespace(labels=("k", "v")))
    actor.client = Mock()
    rows = [8, 2, 11, 4]
    actor.jobs[0] = IOJob(0, kind, "r", dict(zip(KEYS, rows)), None, 128)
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


@pytest.mark.parametrize("expedited", [False, True])
def test_load_failure_before_forward(monkeypatch, expedited, actor):

    import torch

    from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct import worker
    from vllm.v1.kv_offload.base import TransferResult

    # Replace the GPU and I/O boundary, exercise real submission and completion.
    layout = Mock(page_bytes=4096, device_index=0)
    io = Mock(
        single=False, error=None, incoming=actor.incoming, completed=actor.completed
    )
    monkeypatch.setattr(worker, "PackedLayout", lambda *_: layout)
    monkeypatch.setattr(worker, "DirectIOActor", lambda *_: io)
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: None)
    client = worker.DirectGuardWorker(_config(single=False), None)
    if expedited:
        for job in range(actor.MAX_OPERATIONS):
            layout.map_indices.return_value = {KEYS[1]: 10 + job}
            client.submit_load(10 + job, spec.DirectSpec(KEYS[1:2], "s"), None)
    layout.map_indices.return_value = {KEYS[0]: 1}
    client.submit_load(5, spec.DirectSpec(KEYS[:1], "r"), None, expedited=expedited)
    if expedited:
        layout.map_indices.return_value = {KEYS[2]: 3}
        client.submit_load(6, spec.DirectSpec(KEYS[2:3], "t"), None, expedited=True)
    actor.client.deliver.side_effect = range(actor.MAX_OPERATIONS)
    actor._ingest()
    actor._launch()
    assert actor.client.deliver.call_args_list[0].args[0].keys == [KEYS[0]]
    io.completed.put(TransferResult(5, False))
    if expedited:
        with pytest.raises(RuntimeError, match="synchronous load"):
            client.wait({5})
    else:
        client.wait({5})
        assert client.get_finished() == [TransferResult(5, False)]


def test_live_gpu_registrations_reject_cache_release():
    cls = connector.KVCRDirectGuardConnector
    adapter = cls.__new__(cls)
    assert adapter.reset_cache() is False
    assert not cls.supports_sleep_mode(None)
    with pytest.raises(RuntimeError, match="registered"):
        adapter.unregister_kv_caches()


def test_isolated_lookups_ignore_router_hints(clients):
    cfg = _config()
    del cfg.extra_config["direct_private_base"]
    manager = DirectGuardManager(cfg)
    ctx = ReqContext("r", kv_hints=KvHintsEnvelope("0.1", "m", []))
    manager.on_new_request(ctx)
    assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY
    manager.on_schedule_end(None)
    requests = [msg for client in clients for msg in _sent(client)]
    assert [msg.kind for msg in requests if msg.kind != "poll"] == ["query"]


@pytest.mark.parametrize("late_reply", [True, False])
def test_stale_queries_eventually_allow_recomputation(client, late_reply):
    cfg = _config(single=False)
    cfg.extra_config["metadata_status_ttl_ms"] = 1
    now = 0.0
    manager = DirectGuardManager(cfg, client=client, clock=lambda: now)
    ctx = ReqContext("r")
    for _ in range(2):
        assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY
        client.drain.side_effect = None
        manager.on_schedule_end(None)
        [query] = manager._queries
        if late_reply:
            now += 0.005
        client.drain.side_effect = [[Response(query, statuses=[LOCAL])], []]
        manager.on_schedule_end(None)
        now += 0.005
    assert manager.lookup(KEYS[0], ctx) == LookupResult.MISS


def test_eviction_only_invalidates_overlapping_requests(client):
    manager = DirectGuardManager(_config(single=False), client=client)
    a, b = ReqContext("a"), ReqContext("b")
    manager.on_schedule_end(None)
    assert manager.lookup(KEYS[0], a) == LookupResult.RETRY
    assert manager.lookup(KEYS[1], b) == LookupResult.RETRY
    manager.on_schedule_end(None)
    event = dict(keys=[KEYS[0]], tier="LOCAL_G2", removed=True)
    client.drain.side_effect = [
        [
            Response(0, events=[event]),
            Response(1, statuses=[LOCAL]),
            Response(2, statuses=[LOCAL]),
        ],
        [],
    ]
    manager.on_schedule_end(None)
    assert manager.lookup(KEYS[0], a) == LookupResult.RETRY
    assert manager.lookup(KEYS[1], b) == LookupResult.HIT


def test_completed_prefetch_reopens_a_cached_miss(client):
    manager = DirectGuardManager(_config(single=False), client=client)
    ctx = ReqContext("pending")
    assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY
    manager.on_schedule_end(None)
    client.drain.side_effect = [[Response(0, statuses=[MISS])], []]
    manager.on_schedule_end(None)
    assert manager.lookup(KEYS[0], ctx) == LookupResult.MISS
    event = dict(keys=[KEYS[0]], tier="LOCAL_G2", removed=False)
    client.drain.side_effect = [[Response(1, events=[event])], []]
    manager.on_schedule_end(None)
    # A publication authorizes another exact query, never a hit on its own.
    assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY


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
