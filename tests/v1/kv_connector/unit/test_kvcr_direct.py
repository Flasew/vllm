# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the direct KVCR adapter and its sharded Guard endpoint."""

import importlib.util
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, call

import pytest
from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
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
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct import (
    connector,
    metadata,
    placement,
    spec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.hint_scope import (
    HintScope,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.layout import (
    PackedLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.metadata import (
    RankQuorum,
    Response,
)

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("kvcr") is None, reason="KVCR is not installed"
)


@pytest.fixture(scope="module")
def launcher():
    path = (
        Path(__file__).resolve().parents[4]
        / "examples/features/kv_connector/guard_direct/run.py"
    )
    module = importlib.util.spec_from_file_location("kvcr_guard_direct_launcher", path)
    assert module and module.loader
    run = importlib.util.module_from_spec(module)
    module.loader.exec_module(run)
    return run


@pytest.mark.parametrize("width", [1, 2, 3, 4, 8, 255, 256])
def test_owner_matches_native_sharding(monkeypatch, width):
    from kvcr import shard_for_hash

    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    for raw in [b"\xff", bytes(range(8)), bytes(range(32)), b"\xff" * 32]:
        expected = shard_for_hash(int.from_bytes(raw[-8:], "big"), width)
        for group in (0, 1, 513):
            assert placement.owner(make_offload_key(raw, group), width) == expected


def test_launcher_uses_one_host_budget_and_one_public_port(monkeypatch, launcher):
    monkeypatch.setenv("DIRECT_INSTANCE_HOST", "127.0.0.1")
    monkeypatch.setenv("DIRECT_INSTANCE_PORT", "17771")
    monkeypatch.setenv("DIRECT_PRIVATE_BASE", "27771")
    monkeypatch.setenv("DIRECT_MLA_SINGLE", "1")
    monkeypatch.setenv("DIRECT_TP_SIZE", "3")
    monkeypatch.setenv("DIRECT_POOL_GIB", "240")
    monkeypatch.delenv("DIRECT_POOL_GIB_PER_RANK", raising=False)
    budget = launcher.pool_budget()
    assert budget == 80 * placement.GIB
    config = KVTransferConfig(**launcher.config_for("guard.sock", "digest", budget))
    extra = config.kv_connector_extra_config
    assert (
        KVConnectorFactory.get_connector_class(config)
        is connector.KVCRDirectGuardConnector
    )
    assert OffloadingSpecFactory.get_spec_cls(extra) is spec.KVCRDirectGuardSpec
    assert extra["control_ports"] == [17771]
    assert extra["guard_pool_bytes"] == budget
    assert extra["cpu_bytes_to_use"] == 0
    monkeypatch.setenv("DIRECT_INSTANCE_PORT", "27773")
    with pytest.raises(ValueError, match="overlapping"):
        launcher.endpoint()


def test_guard_pool_allocation(launcher):
    from kvcr.service.server import _parse_pool_sizes_gb

    for budget in [placement.GIB, 100 * placement.GIB]:
        for sizes in [
            [41984] * 78 + [8448] * 21,
            [3503040],
            [41984] * 79 + [8448] * 22,
        ]:
            shares = _parse_pool_sizes_gb(launcher.pool_sizes(sizes, budget))
            assert sum(shares) == budget
            assert (
                min(n // size for n, size in zip(shares, sizes))
                >= budget // sum(sizes) - 1
            )


def _config(*, single=True, sizes=(128,)):
    return OffloadingConfig(
        groups=(OffloadingGroupConfig(64, tuple(map(str, range(len(sizes)))), 0),),
        worker_kv_bytes_per_block=sum(sizes),
        enable_kv_cache_events=False,
        extra_config={
            "direct_mla_single": single,
            "router_hint_block_size": 64,
            **({"direct_private_base": 5000} if single else {}),
        },
        engine_id="test",
        model=OffloadingModelConfig("test", "fp8_ds_mla"),
        cache=OffloadingCacheConfig(64, 1),
        parallel=OffloadingParallelConfig(0, 4, 4, 4, 1, 1, 1, 0, 1, None, False),
        replicated_layout=single,
    )


@pytest.fixture
def clients(monkeypatch):
    # Only the IPC boundary is simulated. Use the real quorum and wire replies.
    clients = [Mock(spec=metadata.MetadataClient) for _ in range(4)]
    for client in clients:
        client.request.side_effect = iter(range(8))
        client.drain.return_value = []
    monkeypatch.setattr(metadata, "MetadataClient", Mock(side_effect=clients))
    return clients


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


def test_broadcast_and_owner_reassembly(quorum, clients, hint):
    quorum.request("hint", "r", hint=hint)
    quorum.request("query", "r", KEYS)
    quorum.request("finish", "r")
    statuses = [
        ["FETCHABLE", "REMOTE_G2"],
        ["HIT", "LOCAL_G2"],
        ["MISS", None],
        ["FETCHING", "REMOTE_G2"],
    ]
    proof = dict(status="FETCHABLE", source_progress_epoch=3, valid_until_monotonic=1.5)
    timeout = dict(status="MISS", source_incarnation=None, valid_until_monotonic=1.25)
    # A prior probe may finish between the READY read and the proof read.
    observations = [proof, proof, timeout, proof]
    for rank, idx in enumerate(([1], [], [0, 2], [3])):
        client = clients[rank]
        part = [KEYS[i] for i in idx]
        assert client.request.call_args_list == [
            call("hint", "r", hint=hint),
            call("query", "r", part) if part else call("poll"),
            call("finish", "r", ()),
        ]
        response = Response(
            id=1,
            statuses=[statuses[i] for i in idx],
            observations=[observations[i] for i in idx],
        )
        replies = [Response(id=0), response, Response(id=2)]
        # Even the empty owner must acknowledge the hint.
        client.drain.side_effect = [[], replies] if rank == 1 else [replies, []]
    assert quorum.drain() == []
    ack, result, finish = quorum.drain()
    assert (ack.id, result.id, finish.id) == (0, 1, 2)
    assert result.statuses == statuses
    assert result.observations == [proof, None, timeout, None]


def _remote_query(quorum, clients, hint, status, observations, *, finish=False):
    quorum.request("hint", "r", hint=hint)
    if finish:
        quorum.request("finish", "r")
    query_id = quorum.request("query", "r", KEYS[:1])
    for rank, client in enumerate(clients):
        replies = [Response(id=i) for i in range(query_id + 1)]
        if rank == HASHES[0] % len(clients):
            replies[-1].statuses = [[status, "REMOTE_G2"]]
            replies[-1].observations = observations
        client.drain.return_value = replies
    return quorum.drain()[-1]


@pytest.mark.parametrize("observations", [[], [None], [{"status": "MISS"}]])
def test_unconfirmed_fetch_is_retried(quorum, clients, hint, observations):
    merged = _remote_query(quorum, clients, hint, "FETCHABLE", observations)
    assert merged.statuses == [["FETCHING", "REMOTE_G2"]]
    assert merged.observations == [None]


def test_invalid_remote_observations(quorum, clients, hint):
    with pytest.raises(ValueError, match="observations"):
        _remote_query(quorum, clients, hint, "FETCHABLE", [None, None])


def test_remote_hit_rejected(quorum, clients, hint):
    with pytest.raises(ValueError, match="status"):
        _remote_query(quorum, clients, hint, "HIT", [])


def test_no_remote_authority_after_finish(quorum, clients, hint):
    with pytest.raises(ValueError, match="status"):
        _remote_query(quorum, clients, hint, "FETCHING", [], finish=True)


def test_hint_requires_scoped_control_message(quorum, clients, hint):
    with pytest.raises(ValueError):
        quorum.request("hint", hint=hint)
    with pytest.raises(ValueError):
        quorum.request("query", "r", KEYS, hint=hint)
    with pytest.raises(ValueError):
        quorum.request("hint", "r")
    for client in clients:
        client.request.assert_not_called()


def test_replaced_fetch_uses_last_valid_scope(hint):
    action = hint["actions"][0]
    hint["actions"].extend(
        [
            dict(action, payload=dict(action["payload"], block_hashes=[0])),
            dict(action, payload=dict(action["payload"], no_retain="invalid")),
        ]
    )
    scope = HintScope.create(_config(), hint, 32)
    for i, key in enumerate(KEYS, 1):
        scope.observe(key, i * 64)
    scope.flush()
    assert [scope.allows(k) for k in KEYS] == [False, True, False, False]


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
                status = ["HIT", "LOCAL_G2"] if hit else ["MISS", None]
                client.drain.return_value = [
                    Response(
                        query,
                        statuses=[status],
                        events=[event] if rank in changed else [],
                    )
                ]
            [merged] = quorum.drain()
            expected = ["HIT", "LOCAL_G2"] if complete else ["MISS", None]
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
