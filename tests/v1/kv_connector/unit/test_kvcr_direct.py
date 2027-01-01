# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the direct KVCR adapter and its sharded Guard endpoint."""

import importlib.util
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import msgspec
import pytest
import zmq

from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct import (
    connector,
    metadata,
    placement,
    spec,
    worker,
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
    REMOTE,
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
    TierFilter,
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
def test_owner_uses_hash_without_group_id(monkeypatch, width):
    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    for raw in [b"\xff", bytes(range(8)), bytes(range(32)), b"\xff" * 32]:
        expected = int.from_bytes(raw[-8:], "big") % width
        for group in (0, 1, 513):
            assert placement.owner(make_offload_key(raw, group), width) == expected


@pytest.mark.parametrize(
    "mode,blocks,finish",
    [
        ("off", 0, False),
        ("arrival", 1024, False),
        ("finish", 0, True),
        ("both", 1024, True),
    ],
)
def test_launcher_lru_refresh_override(monkeypatch, launcher, mode, blocks, finish):
    monkeypatch.setenv("DIRECT_REFRESH_ON_FINISH", "0" if finish else "1")
    monkeypatch.setenv("DIRECT_REFRESH_ON_ARRIVAL_MIN_BLOCKS", "7")
    monkeypatch.setenv("DIRECT_RANK_LOCAL", "0")
    monkeypatch.setenv("DIRECT_MLA_SINGLE", "1")
    monkeypatch.setenv("DIRECT_INSTANCE_HOST", "127.0.0.1")
    command = ["--", "vllm", "serve", "model", "--enable-prefix-caching"]
    opts = launcher.parse_args(["--lru-refresh", mode, *command])
    assert opts.command == command
    cfg = launcher.config_for(
        "guard.sock", "digest", placement.GIB, lru_refresh=opts.lru_refresh
    )
    extra = cfg["kv_connector_extra_config"]
    assert extra["direct_refresh_on_arrival_min_blocks"] == blocks
    assert extra["direct_refresh_on_finish"] is finish


def test_launcher_requests_on_demand_registration_only_for_host_memory(launcher):
    env = launcher.child_environment(["mlx5_0:1"])
    assert env["UCX_REG_NONBLOCK_MEM_TYPES"] == "host"
    assert env["UCX_REG_NONBLOCK_FALLBACK"] == "y"


def test_launcher_uses_one_host_budget_and_one_public_port(monkeypatch, launcher):
    monkeypatch.delenv("DIRECT_REFRESH_ON_FINISH", raising=False)
    monkeypatch.delenv("DIRECT_REFRESH_ON_ARRIVAL_MIN_BLOCKS", raising=False)
    monkeypatch.setenv("DIRECT_INSTANCE_HOST", "127.0.0.1")
    monkeypatch.setenv("DIRECT_INSTANCE_PORT", "17771")
    monkeypatch.setenv("DIRECT_MLA_SINGLE", "1")
    monkeypatch.setenv("DIRECT_RANK_LOCAL", "0")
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
    assert not extra["direct_refresh_on_finish"]
    assert extra["direct_refresh_on_arrival_min_blocks"] == 1024
    monkeypatch.setenv("DIRECT_REFRESH_ON_ARRIVAL_MIN_BLOCKS", "0")
    disabled = launcher.config_for("guard.sock", "digest", budget)
    assert (
        disabled["kv_connector_extra_config"]["direct_refresh_on_arrival_min_blocks"]
        == 0
    )
    monkeypatch.setenv("DIRECT_REFRESH_ON_FINISH", "1")
    monkeypatch.setenv("DIRECT_REFRESH_ON_ARRIVAL_MIN_BLOCKS", "512")
    cfg = launcher.config_for("guard.sock", "digest", budget)
    assert cfg["kv_connector_extra_config"]["direct_refresh_on_finish"]
    assert (
        cfg["kv_connector_extra_config"]["direct_refresh_on_arrival_min_blocks"] == 512
    )
    monkeypatch.setenv("DIRECT_TP_SIZE", "1")
    monkeypatch.setattr(spec, "INSTANCE_MODE", True)
    one = _config(width=1)
    one.extra_config.update(
        launcher.config_for("guard.sock", "digest", budget)["kv_connector_extra_config"]
    )
    assert not spec.KVCRDirectGuardSpec(one).replicated_layout
    monkeypatch.setenv("DIRECT_TP_SIZE", "3")
    monkeypatch.setenv("DIRECT_INSTANCE_PORT", "65535")
    with pytest.raises(ValueError):
        launcher.endpoint()


@pytest.mark.parametrize(("width", "block"), [(1, 32), (3, 64), (4, 128), (8, 16)])
def test_sharded_spec_and_launcher(monkeypatch, launcher, width, block):
    monkeypatch.delenv("DIRECT_REFRESH_ON_ARRIVAL_MIN_BLOCKS", raising=False)
    monkeypatch.setenv("DIRECT_INSTANCE_HOST", "127.0.0.1")
    monkeypatch.setenv("DIRECT_TP_SIZE", str(width))
    monkeypatch.setenv("DIRECT_RANK_LOCAL", "1")
    monkeypatch.setenv("DIRECT_MLA_SINGLE", "0")
    monkeypatch.setenv("DIRECT_BLOCK_TOKENS", str(block))
    monkeypatch.setattr(spec, "INSTANCE_MODE", True)
    config = _config(single=False, rank_local=True, block=block, width=width)
    budget = launcher.pool_budget(smoke=True)
    cfg = launcher.config_for("guard.sock", "digest", budget)
    config.extra_config.update(cfg["kv_connector_extra_config"])
    assert config.extra_config["direct_rank_local"]
    assert not config.extra_config["direct_mla_single"]
    assert config.extra_config["router_hint_block_size"] == block
    assert (
        config.extra_config["direct_refresh_on_arrival_min_blocks"] == 65_536 // block
    )
    assert not spec.KVCRDirectGuardSpec(config).replicated_layout
    binding = launcher.endpoint()
    local = launcher.storage_identity(budget, (), binding)
    monkeypatch.setenv("DIRECT_BLOCK_TOKENS", str(block * 2))
    assert launcher.storage_identity(budget, (), binding) != local
    monkeypatch.setenv("DIRECT_MLA_SINGLE", "1")
    with pytest.raises(ValueError, match="Choose one"):
        launcher.endpoint()
    monkeypatch.setenv("DIRECT_RANK_LOCAL", "0")
    assert launcher.storage_identity(budget, (), binding) != local
    config.extra_config["direct_mla_single"] = True
    with pytest.raises(ValueError, match="Rank-local Guard"):
        spec.KVCRDirectGuardSpec(config)


def test_sharded_launch_requires_endpoint_and_block_size(monkeypatch, launcher):
    monkeypatch.setenv("DIRECT_RANK_LOCAL", "1")
    monkeypatch.delenv("DIRECT_INSTANCE_HOST", raising=False)
    monkeypatch.delenv("DIRECT_MLA_SINGLE", raising=False)
    with pytest.raises(ValueError, match="DIRECT_INSTANCE_HOST"):
        launcher.endpoint()
    monkeypatch.setenv("DIRECT_INSTANCE_HOST", "127.0.0.1")
    monkeypatch.delenv("DIRECT_BLOCK_TOKENS", raising=False)
    with pytest.raises(ValueError, match="DIRECT_BLOCK_TOKENS"):
        launcher.block_tokens()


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


class _ArrivalRequest(ReqContext):
    def __init__(self):
        super().__init__("r")
        # Two hashes per packed page. The last page is incomplete.
        req = SimpleNamespace(
            num_prompt_tokens=255,
            block_hashes=[h for key in KEYS for h in (b"unused", key[:-4])],
            is_finished=lambda: False,
            resumable=False,
            skip_reading_external_kv=False,
        )
        group = SimpleNamespace(
            group_idx=0,
            tokens_per_block=64,
            tokens_per_chunk=64,
            hashes_per_chunk=2,
            requires_cow_source=False,
            sliding_window_size_in_chunks=None,
        )
        self.status = SimpleNamespace(
            req=req,
            req_context=self,
            finished_signaled=False,
            load_failed=False,
            max_load_tokens=None,
            config=SimpleNamespace(
                kv_group_configs=(group,),
                tokens_per_hash=32,
                num_hash_lookahead_tokens=0,
            ),
        )
        self._scheduler = SimpleNamespace(
            _req_status={"r": self.status},
            _offloading_enabled=True,
            access_mode=SimpleNamespace(can_read=True),
        )


@pytest.mark.parametrize("clients", [2, 3, 8], indirect=True)
@pytest.mark.parametrize("sharded", [True, False])
def test_arrival_uses_only_contiguous_quorum(monkeypatch, clients, sharded):
    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    cfg = _config(single=not sharded, rank_local=sharded, width=len(clients))
    cfg.extra_config.update(
        metadata_inventory_gate=True, direct_refresh_on_arrival_min_blocks=2
    )
    manager = DirectGuardManager(cfg)
    try:
        manager.on_schedule_end(None)
        for rank, client in enumerate(clients):
            # A hole on just one rank breaks a sharded prefix for every rank.
            keys = (
                [k for k in KEYS if (k != KEYS[2] or rank != 0)]
                if sharded
                else [k for k in KEYS if placement.owner(k, len(clients)) == rank]
            )
            events = [dict(tier="LOCAL_G2", removed=False, keys=keys)] if keys else []
            client.drain.return_value = [Response(0, events=events)]
        manager._drain()
        ctx = _ArrivalRequest()
        manager.on_new_request(ctx)
        prefix = KEYS[:2] if sharded else KEYS[:3]
        state = manager._requests["r"]
        assert tuple(state.touched) == prefix
        assert not state.hits and not state.queued and not ctx._offload_key_positions
        for client in clients:
            client.drain.return_value = []
            client.outbox.clear()
        manager.on_schedule_end(None)
        assert not state.touched and not state.known
        for rank, client in enumerate(clients):
            part = [
                k for k in prefix if sharded or placement.owner(k, len(clients)) == rank
            ]
            first = _sent(client)[0]
            assert first.kind == ("touch" if part else "poll")
            assert first.request_id == ("r" if part else "")
            assert first.keys == part
    finally:
        manager.shutdown()


@pytest.mark.parametrize("limit, pages", [(128, 0), (129, 2), (192, 2), (193, 3)])
def test_arrival_requires_lookahead_inside_load_limit(client, limit, pages):
    cfg = _config()
    cfg.extra_config.update(
        metadata_inventory_gate=True, direct_refresh_on_arrival_min_blocks=2
    )
    manager = DirectGuardManager(cfg, client=client)
    manager._local_ready.update(KEYS)
    ctx = _ArrivalRequest()
    ctx.status.config.num_hash_lookahead_tokens = 1
    ctx.status.max_load_tokens = limit
    manager.on_new_request(ctx)
    assert tuple(manager._requests["r"].touched) == KEYS[:pages]


@pytest.mark.parametrize("threshold", [-1, True, "3", 65537])
def test_arrival_rejects_invalid_threshold(threshold):
    cfg = _config()
    cfg.extra_config["direct_refresh_on_arrival_min_blocks"] = threshold
    with pytest.raises(ValueError, match="direct_refresh_on_arrival_min_blocks"):
        DirectGuardManager(cfg, client=Mock())


@pytest.mark.parametrize(
    "case",
    [
        "default",
        "tier",
        "skip",
        "hint",
        "abort",
        "waiting",
        "untracked",
        "window",
        "disabled",
        "failed",
        "short",
        "cap",
        "cancel",
        "resumable",
        "lookahead",
    ],
)
def test_arrival_skips_ineligible_or_cancelled_requests(case, clients, hint):
    cfg = _config()
    cfg.extra_config.update(
        metadata_inventory_gate=True, direct_persistent=case == "waiting"
    )
    if case != "default":
        cfg.extra_config["direct_refresh_on_arrival_min_blocks"] = 3
    manager = DirectGuardManager(cfg)
    try:
        manager._local_ready.update(KEYS)
        ctx = _ArrivalRequest()
        req = ctx.status.req
        if case == "tier":
            ctx.load_tier_filter = TierFilter()
        elif case == "skip":
            req.skip_reading_external_kv = True
        elif case == "hint":
            ctx.kv_hints = msgspec.convert(hint, type=KvHintsEnvelope)
        elif case == "abort":
            req.is_finished = lambda: True
        elif case == "untracked":
            ctx._scheduler._req_status.clear()
        elif case == "window":
            ctx.status.config.kv_group_configs[0].sliding_window_size_in_chunks = 1
        elif case == "lookahead":
            ctx.status.config.num_hash_lookahead_tokens = 2
        elif case == "resumable":
            req.resumable = True
        elif case == "disabled":
            ctx._scheduler.access_mode.can_read = False
        elif case == "failed":
            ctx.status.load_failed = True
        elif case == "short":
            req.num_prompt_tokens = 191
        elif case == "cap":
            ctx.status.max_load_tokens = 191
        manager.on_new_request(ctx)
        assert bool(manager._requests["r"].touched) == (case == "cancel")
        manager.on_request_finished(ctx)
        manager.on_schedule_end(None)
        for client in clients:
            assert all(c.kind != "touch" for c in _sent(client))
    finally:
        manager.shutdown()


class _CompletedRequest(ReqContext):
    # The last sampled token has no KV. One more block is in flight.
    num_computed_tokens = 320
    num_in_flight_tokens = 64
    num_prompt_tokens = 128
    num_tokens = 256


@pytest.mark.parametrize("sharded", [False, True])
def test_refresh_piggybacks_on_every_finish(monkeypatch, clients, hint, sharded):
    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    cfg = _config(single=not sharded, rank_local=sharded)
    cfg.extra_config.update(direct_refresh_on_finish=True, metadata_max_pending=1)
    manager = DirectGuardManager(cfg)
    try:
        ctx = _CompletedRequest(
            "r", kv_hints=msgspec.convert(hint, type=KvHintsEnvelope)
        )
        # Simulate GPU-only reuse. No lookup, load, or store in Guard.
        manager.on_new_request(ctx)
        for i in reversed(range(len(KEYS))):
            ctx.set_offload_key_position(KEYS[i], (i + 1) * 64)
        manager.on_request_finished(ctx)
        ctx._offload_key_positions.clear()
        # A full mailbox after the hint must preserve the refresh batch
        # and retire each generation once, including owners with no keys.
        manager.on_schedule_end(None)
        for client in clients:
            assert len(client.outbox) == 1
            client.drain.side_effect = [[Response(0)], []]
        manager.on_schedule_end(None)
        for rank, client in enumerate(clients):
            first, finish = _sent(client)
            assert first.kind == "hint"
            expected = [
                k
                for k in KEYS[:3]
                if sharded or placement.owner(k, len(clients)) == rank
            ]
            assert finish == metadata.Request(1, "finish", first.request_id, expected)
    finally:
        manager.shutdown()


@pytest.mark.parametrize(
    "case", ["default", "failed", "unknown", "oversize", "inflight"]
)
def test_refresh_ignores_uncommitted_keys(case):
    cfg = _config()
    if case != "default":
        cfg.extra_config["direct_refresh_on_finish"] = True
    if case == "oversize":
        cfg.extra_config["metadata_max_keys_per_request"] = 1
    client = Mock()
    client.drain.return_value = []
    manager = DirectGuardManager(cfg, client=client)
    try:
        ctx = ReqContext("r") if case == "unknown" else _CompletedRequest("r")
        if case == "inflight":
            ctx.num_prompt_tokens = ctx.num_tokens = 320
            ctx.num_in_flight_tokens = 256
        manager.on_new_request(ctx)
        ctx.set_offload_key_position(KEYS[1], 128)
        ctx.set_offload_key_position(KEYS[0], 64)
        if case == "failed":
            manager.mark_load_failure(ctx.req_id)
        manager.on_request_finished(ctx)
        manager.on_schedule_end(None)
        expected = [call("finish", "r", KEYS[:1])] if case == "inflight" else []
        assert client.request.call_args_list == [*expected, call("poll")]
    finally:
        manager.shutdown()


def test_finish_retires_hint_even_when_refresh_fails(actor):
    actor.client.align_sequence.side_effect = RuntimeError("unavailable")
    with pytest.raises(RuntimeError, match="unavailable"):
        actor._dispatch(metadata.Request(1, "finish", "busy", list(KEYS)), Response(1))
    actor._poll()
    actor.client.discard_hint.assert_called_once_with("busy")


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


def test_recovery_precedes_live_inventory_from_earlier_ranks(clients):
    cfg = replace(_config(single=False), enable_kv_cache_events=True)
    cfg.extra_config.update(direct_persistent=True, metadata_inventory_gate=True)
    manager = DirectGuardManager(cfg)
    try:
        manager.on_schedule_end(None)
        added, removed, unchanged = KEYS[:3]
        for rank, c in enumerate(clients):
            keys = [removed, unchanged] if rank == 0 else list(KEYS[:3])
            events = [dict(recovered=True, tier="LOCAL_G2", removed=False, keys=keys)]
            if rank == 0:
                events.extend(
                    [
                        dict(tier="LOCAL_G2", removed=False, keys=[added]),
                        dict(tier="LOCAL_G2", removed=True, keys=[removed]),
                    ]
                )
            c.drain.return_value = [Response(0, events=events)]
        manager._drain()
        assert manager._local_ready == {added, unchanged}
        assert [(e.keys, e.removed) for e in manager.take_events()] == [
            ([added], False),
            ([removed], True),
        ]
    finally:
        manager.shutdown()


def test_incomplete_recovery_queries_workers_and_honors_eviction(clients):
    cfg = _config(single=False)
    cfg.extra_config.update(direct_persistent=True, metadata_inventory_gate=True)
    manager = DirectGuardManager(cfg)
    ctx = ReqContext("restart")
    try:
        key = KEYS[0]
        assert manager.lookup(key, ctx) == LookupResult.RETRY
        manager.on_schedule_end(None)
        for rank, c in enumerate(clients):
            keys = None if rank == 2 else [key]
            event = dict(recovered=True, tier="LOCAL_G2", removed=False, keys=keys)
            c.drain.side_effect = [[Response(0, events=[event])], []]
        manager.on_schedule_end(None)
        assert manager.lookup(key, ctx) == LookupResult.RETRY
        for c in clients:
            c.drain.side_effect = [[], [Response(1), Response(2, statuses=[LOCAL])]]
        manager.on_schedule_end(None)
        assert manager.lookup(key, ctx) == LookupResult.HIT
        evicted = dict(tier="LOCAL_G2", removed=True, keys=[key])
        for rank, c in enumerate(clients):
            c.drain.side_effect = [
                [],
                [Response(3, events=[evicted] if rank == 2 else [])],
            ]
        manager.on_schedule_end(None)
        assert manager.lookup(key, ctx) == LookupResult.RETRY
    finally:
        manager.shutdown()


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
    client.remote = after_idle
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
        expected = LookupResult.RETRY if after_idle else LookupResult.MISS
        assert manager.lookup(KEYS[1], ReqContext("next")) == expected
    finally:
        manager.shutdown()


@pytest.mark.parametrize("sharded", [True, False])
def test_prefetch_after_another_request_starts(monkeypatch, clients, sharded):
    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    config = _config(single=not sharded, rank_local=sharded)
    config.extra_config["metadata_inventory_gate"] = True
    manager = DirectGuardManager(config)
    ctx = ReqContext("second")
    try:
        # The first request keeps the scheduler active. Its outstanding poll
        # predates a standalone prefetch that has completed on every worker.
        manager.on_new_request(ReqContext("first"))
        manager.on_schedule_end(None)
        manager.on_new_request(ctx)
        assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY
        manager.on_schedule_end(None)
        for i, client in enumerate(clients):
            query = _sent(client)[1]
            event = dict(tier="LOCAL_G2", keys=query.keys, removed=False)
            events = [event] if query.keys else []
            reply = Response(query.id, [LOCAL] * len(query.keys), events)
            # Rank zero replies a step later than the other ranks.
            client.drain.side_effect = (
                [[Response(0)], [], [reply], []]
                if i == 0
                else [[Response(0), reply], [], [], []]
            )
        manager.on_schedule_end(None)
        assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY
        manager.on_schedule_end(None)
        assert manager.lookup(KEYS[0], ctx) == LookupResult.HIT
        assert manager.lookup(KEYS[1], ctx) == LookupResult.MISS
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
        # A post-store poll cannot rule out a subsequent standalone prefetch.
        assert manager.lookup(KEYS[0], context) == LookupResult.RETRY
        client.drain.side_effect = None
        manager.on_schedule_end(None)
        [query] = manager._queries
        client.drain.side_effect = [[Response(query, statuses=[MISS])], []]
        manager.on_schedule_end(None)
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


def test_fetch_requires_every_rank(clients, hint):
    from vllm.v1.metrics.cache_hit_source import CacheHitSource

    cfg = replace(_config(single=False, rank_local=True), enable_kv_cache_events=True)
    clock = Mock(return_value=4.9)
    manager = DirectGuardManager(cfg, clock=clock)
    ctx = ReqContext("r", kv_hints=msgspec.convert(hint, type=KvHintsEnvelope))
    assert all(manager.lookup(k, ctx) == LookupResult.RETRY for k in KEYS)
    manager.on_schedule_end(None)
    for rank, client in enumerate(clients):
        advice, query, poll = _sent(client)
        assert query.peer == "allow" and query.request_id == advice.request_id
        rows = [REMOTE, PENDING, MISS, LOCAL] if rank == 2 else [LOCAL] * 4
        client.drain.side_effect = [
            [
                Response(advice.id),
                Response(
                    query.id, statuses=rows, peer_expiry=5.0 if rank == 2 else None
                ),
                Response(poll.id),
            ],
            [],
        ]
    manager.on_schedule_end(None)
    assert [manager.lookup(k, ctx) for k in KEYS] == [
        LookupResult.HIT,
        LookupResult.RETRY,
        LookupResult.MISS,
        LookupResult.HIT,
    ]
    assert manager.get_load_source(KEYS[0], ctx) == CacheHitSource.P2P
    assert manager.get_load_source(KEYS[3], ctx) == CacheHitSource.HOST
    assert manager.prepare_load(KEYS[:1], ctx).request_id == advice.request_id
    # A mixed hit depends on rank zero even without a full local quorum.
    evicted = dict(keys=[KEYS[0]], tier="LOCAL_G2", removed=True)
    for rank, c in enumerate(clients):
        c.drain.side_effect = None
        c.drain.return_value = [
            Response(manager._poll_id, events=[evicted] if rank == 0 else [])
        ]
    manager._drain()
    assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY
    assert not manager.take_events()
    clock.return_value = 5.01
    assert manager.lookup(KEYS[3], ctx) == LookupResult.RETRY
    manager.shutdown()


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
    actor.incoming.put(
        worker.IOJob(0, "load", "r", dict(zip(KEYS, range(4))), None, 128)
    )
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
    stale = actor.jobs[1] = worker.IOJob(1, "load", "r", {KEYS[0]: 4}, None, 128)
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
    actor.incoming.put(
        worker.IOJob(0, "load", "r", dict(zip(KEYS, range(4))), None, 128)
    )
    actor._ingest()
    for _ in range(3):
        actor._launch()
    assert [c.args[0].element_indices for c in actor.client.deliver.call_args_list] == [
        [1, 2],
        [3],
        [0],
    ]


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
        # A full scheduler step must not block the next synchronous submission.
        for job in range(256):
            layout.map_indices.return_value = {KEYS[1]: 10 + job}
            client.submit_load(10 + job, spec.DirectSpec(KEYS[1:2], "s"), None)
    layout.map_indices.return_value = {KEYS[0]: 1}
    client.submit_load(5, spec.DirectSpec(KEYS[:1], "r"), None, expedited=expedited)
    if expedited:
        actor.chunk_limit = 1
        layout.map_indices.return_value = {KEYS[2]: 3, KEYS[3]: 4}
        client.submit_load(6, spec.DirectSpec(KEYS[2:], "t"), None, expedited=True)
    actor.client.deliver.side_effect = range(actor.MAX_OPERATIONS)
    actor._ingest()
    actor._launch()
    assert actor.client.deliver.call_args_list[0].args[0].keys == [KEYS[0]]
    if expedited:
        # An urgent load keeps its place until the last chunk is submitted.
        assert [actor.operation_jobs[i][0].job_id for i in range(3)] == [5, 6, 6]
    else:
        with monkeypatch.context() as late:
            late.setattr(worker.time, "monotonic", lambda: float("inf"))
            with pytest.raises(TimeoutError):
                client.get_finished()
        assert 5 in client._active  # A timeout cannot release GPU memory.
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
    del cfg.extra_config["direct_rank_ports"]
    manager = DirectGuardManager(cfg)
    ctx = ReqContext("r", kv_hints=KvHintsEnvelope("0.1", "m", []))
    manager.on_new_request(ctx)
    assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY
    manager.on_schedule_end(None)
    requests = [msg for client in clients for msg in _sent(client)]
    assert [msg.kind for msg in requests if msg.kind != "poll"] == ["query"]


@pytest.mark.parametrize(
    "status, result", [(LOCAL, LookupResult.HIT), (MISS, LookupResult.MISS)]
)
def test_waiting_request_rechecks_expired_hits(client, status, result):
    now = 0.0
    manager = DirectGuardManager(_config(), client=client, clock=lambda: now)
    ctx = ReqContext("waiting")
    for delay, reply in [(0.0, LOCAL), (6.0, LOCAL), (53.0, status)]:
        now += delay
        assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY
        client.drain.side_effect = None
        manager.on_schedule_end(None)
        [qid] = manager._queries
        client.drain.side_effect = [[Response(qid, statuses=[reply])], []]
        manager.on_schedule_end(None)
    assert manager.lookup(KEYS[0], ctx) == result


@pytest.mark.parametrize("status", [LOCAL, REMOTE])
def test_hinted_expiry_depends_on_hit_source(client, status):
    now = 0.0
    client.remote = True
    manager = DirectGuardManager(_config(), client=client, clock=lambda: now)
    ctx = ReqContext("waiting", kv_hints=KvHintsEnvelope("0.1", "m", []))
    for _ in range(2):
        assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY
        client.drain.side_effect = None
        manager.on_schedule_end(None)
        replies = [
            Response(qid, statuses=[status]) if q else Response(qid)
            for qid, q in manager._queries.items()
        ]
        client.drain.side_effect = [replies, []]
        manager.on_schedule_end(None)
        assert manager.lookup(KEYS[0], ctx) == LookupResult.HIT
        now += 6
    expected = LookupResult.MISS if status == REMOTE else LookupResult.RETRY
    assert manager.lookup(KEYS[0], ctx) == expected


@pytest.mark.parametrize(
    "action,expected",
    [
        ("wait", LookupResult.HIT),
        ("cancel", LookupResult.RETRY),
        ("load", LookupResult.RETRY),
        ("store", LookupResult.RETRY),
        ("failed", LookupResult.MISS),
    ],
)
def test_renew_only_while_queued(client, action, expected):
    now = 0
    manager = DirectGuardManager(_config(), client=client, clock=lambda: now)
    ctx = ReqContext("waiting")
    key = KEYS[0]
    assert manager.lookup(key, ctx) == LookupResult.RETRY
    # No foreground lookups for several freshness windows.
    for now in (0, 4, 8, 12):
        start = client.request.call_count
        manager.on_schedule_end(None)
        calls = client.request.call_args_list[start:]
        qid = start + calls.index(call("query", ctx.req_id, (key,), peer=None))
        assert not now or not manager.has_pending_work()
        if now == 12:
            if action == "cancel":
                manager.on_request_finished(ctx)
                ctx = ReqContext(ctx.req_id)
                manager.on_new_request(ctx)
            elif action == "load":
                manager.prepare_load([key], ctx)
            elif action == "store":
                manager.prepare_store([key], ctx, trigger=None)
            elif action == "failed":
                manager.mark_load_failure(ctx.req_id)
        client.drain.side_effect = [[Response(qid, statuses=[LOCAL])], []]
        manager.on_schedule_end(None)
        client.drain.side_effect = None
    now = 14
    assert manager.lookup(key, ctx) == expected


@pytest.mark.parametrize("withdrawal", ["miss", "pending", "invalidate", "no_reply"])
def test_expiry_during_prefix_scan(client, withdrawal):
    now = 0
    manager = DirectGuardManager(_config(), client=client, clock=lambda: now)
    ctx = ReqContext("scan")
    a, b = KEYS[:2]
    for key in (a, b):
        assert manager.lookup(key, ctx) == LookupResult.RETRY
    manager.on_schedule_end(None)
    client.drain.side_effect = [[Response(0, statuses=[LOCAL, MISS])], []]
    manager.on_schedule_end(None)
    client.drain.side_effect = None
    now = 4
    manager.on_schedule_end(None)
    assert manager.lookup(a, ctx) == LookupResult.HIT
    if withdrawal != "no_reply":
        query = call("query", ctx.req_id, (a,), peer=None)
        qid = client.request.call_args_list.index(query)
        removed = dict(keys=[a], tier="LOCAL_G2", removed=True)
        events = (
            [removed, dict(removed, removed=False)]
            if withdrawal == "invalidate"
            else []
        )
        status = {"miss": MISS, "pending": PENDING}.get(withdrawal, LOCAL)
        client.drain.return_value = [Response(qid, statuses=[status], events=events)]
    now = 5
    # A MISS here would let the scheduler count the withdrawn first key.
    assert manager.lookup(b, ctx) == LookupResult.RETRY
    assert manager.lookup(a, ctx) != LookupResult.HIT


def test_recheck_budget_and_backpressure(client):
    now = 0
    ctx = ReqContext("waiting")
    manager = DirectGuardManager(_config(), client=client, clock=lambda: now)
    assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY
    client.request.side_effect = [0, 1, BufferError(), *range(2, 68)]
    manager.on_schedule_end(None)
    client.drain.side_effect = [[Response(0, statuses=[LOCAL])], []]
    manager.on_schedule_end(None)
    client.drain.side_effect = None
    now = 3
    manager.on_schedule_end(None)  # Full transport, no budget spent.
    for qid in range(2, 66):
        manager.on_schedule_end(None)
        manager.on_schedule_end(None)  # No duplicate while pending.
        client.drain.side_effect = [[Response(qid, statuses=[LOCAL])], []]
        manager.on_schedule_end(None)
        client.drain.side_effect = None
        now += 3
    manager.on_schedule_end(None)
    assert client.request.call_count == 67
    now += 3
    assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY
    manager.on_schedule_end(None)
    assert manager.has_pending_work()


@pytest.mark.parametrize("late_reply", [True, False])
def test_stale_queries_eventually_allow_recomputation(client, late_reply):
    cfg = _config(single=False)
    cfg.extra_config["metadata_status_ttl_ms"] = 1
    now = 0.0
    manager = DirectGuardManager(cfg, client=client, clock=lambda: now)
    ctx = ReqContext("r")
    for _ in range(2 if late_reply else 9):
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


@pytest.mark.parametrize("republish", [False, True])
def test_eviction_only_invalidates_overlapping_requests(client, republish):
    cfg = _config(single=republish)
    cfg.extra_config["metadata_inventory_gate"] = republish
    manager = DirectGuardManager(cfg, client=client)
    a, b = ReqContext("a"), ReqContext("b")
    manager.on_schedule_end(None)
    assert manager.lookup(KEYS[0], a) == LookupResult.RETRY
    assert manager.lookup(KEYS[1], b) == LookupResult.RETRY
    manager.on_schedule_end(None)
    event = dict(keys=[KEYS[0]], tier="LOCAL_G2", removed=True)
    events = [event, dict(event, removed=False)] if republish else [event]
    client.drain.side_effect = [
        [
            Response(0, events=events),
            Response(1, statuses=[LOCAL]),
            Response(2, statuses=[LOCAL]),
        ],
        [],
    ]
    manager.on_schedule_end(None)
    assert manager.lookup(KEYS[0], a) == LookupResult.RETRY
    assert manager.lookup(KEYS[1], b) == LookupResult.HIT


def test_event_metadata_waits_for_the_last_overlapping_write(client):
    cfg = replace(_config(), enable_kv_cache_events=True)
    cfg.extra_config["self_describing_kv_events"] = True
    m = DirectGuardManager(cfg, client=client)
    ctx = ReqContext("r")
    for _ in range(2):
        m.prepare_store(KEYS, ctx, trigger=None)
    for i in range(2):
        m.complete_store(KEYS, ctx, trigger=None, success=False)
        m.on_schedule_end(None)
        assert not list(m.take_events())
        client.drain.return_value = [Response(m._poll_id)]
        m._drain()
        client.drain.return_value = []
        if not i:
            assert not list(m.take_events())
    [cleanup] = m.take_events()
    assert cleanup.metadata_only and cleanup.removed and set(cleanup.keys) == set(KEYS)


def test_completed_prefetch_reopens_a_cached_miss(client):
    config = _config(single=False)
    config.extra_config["metadata_query_batch_keys"] = 1
    manager = DirectGuardManager(config, client=client)
    ctx = ReqContext("pending")
    assert manager.lookup(KEYS[0], ctx) == LookupResult.RETRY
    assert manager.lookup(KEYS[1], ctx) == LookupResult.RETRY
    manager.on_schedule_end(None)
    client.drain.side_effect = [[Response(0, statuses=[MISS])], []]
    manager.on_schedule_end(None)
    assert manager.lookup(KEYS[0], ctx) == LookupResult.MISS
    assert not manager.has_pending_work()  # No speculative suffix after a miss.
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
