# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the direct KVCR adapter and its sharded Guard endpoint."""

import importlib.util
from contextlib import closing
from dataclasses import replace
from functools import partial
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
    jobs,
    layout,
    metadata,
    placement,
    spec,
    worker,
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
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    validate_extra_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.events import (
    OffloadingEventGroupSpec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.state import (
    GroupOffloadConfig,
    SchedulerOffloadConfig,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import ManagerConfig
from vllm.v1.kv_hints import KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
    CompletedTransfer,
    CopyRun,
    DevicePointers,
    GPULoadStoreSpec,
    LookupResult,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    TierFilter,
    TransferResult,
    make_offload_key,
)
from vllm.v1.kv_offload.config import (
    OffloadAccessMode,
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
from vllm.v1.request import Request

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


@pytest.fixture(scope="module")
def _launcher():
    path = (
        Path(__file__).resolve().parents[4]
        / "examples/features/kv_connector/guard_direct/run.py"
    )
    module = importlib.util.spec_from_file_location("kvcr_guard_direct_launcher", path)
    assert module and module.loader
    run = importlib.util.module_from_spec(module)
    module.loader.exec_module(run)
    return run


@pytest.fixture
def launcher(monkeypatch, _launcher):
    monkeypatch.setenv("DIRECT_INSTANCE_HOST", "127.0.0.1")
    monkeypatch.setenv("DIRECT_INSTANCE_PORT", "17771")
    monkeypatch.setenv("DIRECT_MLA_SINGLE", "1")
    monkeypatch.setenv("DIRECT_RANK_LOCAL", "0")
    monkeypatch.setenv("DIRECT_POOL_GIB", "4")
    monkeypatch.setenv("DIRECT_TP_SIZE", "4")
    for key in (
        "POOL_GIB_PER_RANK",
        "REFRESH_ON_FINISH",
        "REFRESH_ON_ARRIVAL_MIN_BLOCKS",
    ):
        monkeypatch.delenv(f"DIRECT_{key}", raising=False)
    monkeypatch.setattr(spec, "INSTANCE_MODE", True)
    return _launcher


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
    monkeypatch.setenv("DIRECT_TP_SIZE", "3")
    monkeypatch.setenv("DIRECT_POOL_GIB", "240")
    budget = launcher.pool_budget()
    assert budget == 80 * placement.GIB

    first = KVTransferConfig(**launcher.config_for("guard.sock", "digest", budget))
    extra = first.kv_connector_extra_config
    cls = KVConnectorFactory.get_connector_class(first)
    assert cls is connector.KVCRDirectGuardConnector
    assert OffloadingSpecFactory.get_spec_cls(extra) is spec.KVCRDirectGuardSpec
    assert extra["control_ports"] == [17771]
    assert extra["guard_pool_bytes"] == budget
    assert extra["cpu_bytes_to_use"] == 0
    assert not extra["direct_refresh_on_finish"]
    assert extra["direct_refresh_on_arrival_min_blocks"] == 1024
    monkeypatch.setenv("DIRECT_TP_SIZE", "1")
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
    monkeypatch.setenv("DIRECT_TP_SIZE", str(width))
    monkeypatch.setenv("DIRECT_RANK_LOCAL", "1")
    monkeypatch.setenv("DIRECT_MLA_SINGLE", "0")
    monkeypatch.setenv("DIRECT_BLOCK_TOKENS", str(block))
    config = _config(single=False, rank_local=True, block=block, width=width)
    budget = launcher.pool_budget()
    cfg = launcher.config_for("guard.sock", "digest", budget)
    config.extra_config.update(cfg["kv_connector_extra_config"])
    assert config.extra_config["direct_rank_local"]
    assert not config.extra_config["direct_mla_single"]
    assert config.extra_config["router_hint_block_size"] == block
    assert (
        config.extra_config["direct_refresh_on_arrival_min_blocks"] == 65_536 // block
    )
    validate_extra_config(config)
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
        cache=OffloadingCacheConfig(block, 1, "sha256"),
        parallel=OffloadingParallelConfig(
            0, width, width, width, 1, 1, 1, 0, 1, None, False
        ),
        replicated_layout=single and width > 1,
    )


@pytest.fixture
def guard(request):
    def create(client=None, *, cfg=None, clock=None, **options):
        config = cfg or _config()
        config.extra_config.update(options)
        manager = DirectGuardManager(config, client=client, clock=clock)
        request.addfinalizer(manager.shutdown)
        return manager

    return create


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


def _schedule(manager, client, *replies):
    """Deliver one batch at entry, then drain an empty mailbox after flush."""
    client.drain.side_effect = [list(replies), []]
    pending = manager.on_schedule_end(SCHEDULE)
    client.drain.side_effect = None
    return pending


SCHEDULE = ScheduleEndContext((), (), ())
HASHES = (2, 0, 6, 3)
KEYS = tuple(make_offload_key(n.to_bytes(8, "big"), 0) for n in HASHES)
POSITIONS = (64, 128, 192, 256)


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


def _arrival(case=None):
    # Two hashes per packed page. The last page is incomplete.
    req = Request(
        "r",
        [1] * (191 if case == "short" else 255),
        SamplingParams(max_tokens=2, skip_reading_prefix_cache=case == "skip"),
        None,
        resumable=case == "resumable",
        block_hashes=[h for key in KEYS for h in (b"unused", key[:-4])],
    )
    group = GroupOffloadConfig(
        group_idx=0,
        tokens_per_block=64,
        tokens_per_chunk=64,
        hashes_per_chunk=2,
        kv_event_group_spec=OffloadingEventGroupSpec(None, None),
        sliding_window_size_in_chunks=1 if case == "window" else None,
        block_size=64,
        manager_config=ManagerConfig(
            FullAttentionManager, FullAttentionManager.Params()
        ),
    )
    return req, SchedulerOffloadConfig(
        kv_group_configs=(group,),
        blocks_per_chunk=1,
        tokens_per_hash=32,
        num_workers=4,
        offload_prompt_only=False,
        supports_partial_tail=False,
        scheduler_block_size=64,
        num_hash_lookahead_tokens=0,
    )


@pytest.mark.parametrize("clients", [2, 3, 8], indirect=True)
@pytest.mark.parametrize("sharded", [True, False])
def test_arrival_uses_only_contiguous_quorum(guard, monkeypatch, clients, sharded):
    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    manager = guard(
        cfg=_config(single=not sharded, rank_local=sharded, width=len(clients)),
        metadata_inventory_gate=True,
        direct_refresh_on_arrival_min_blocks=2,
    )
    manager.on_schedule_end(SCHEDULE)
    for rank, client in enumerate(clients):
        # A hole on just one rank breaks a sharded prefix for every rank.
        keys = (
            [k for k in KEYS if (k != KEYS[2] or rank != 0)]
            if sharded
            else [k for k in KEYS if placement.owner(k, len(clients)) == rank]
        )
        events = [_event(keys)] if keys else []
        client.drain.return_value = [Response(0, events=events)]
    manager._drain()
    manager.on_new_request(ReqContext("r"))
    manager.refresh_arrival(*_arrival(), OffloadAccessMode.READWRITE)
    prefix = KEYS[:2] if sharded else KEYS[:3]
    state = manager._requests["r"]
    assert tuple(state.touched) == prefix
    assert not state.hits and not state.queued and state.finish_keys is None
    for client in clients:
        client.drain.return_value = []
        client.outbox.clear()
    manager.on_schedule_end(SCHEDULE)
    assert not state.touched and not state.known
    for rank, client in enumerate(clients):
        part = [
            k for k in prefix if sharded or placement.owner(k, len(clients)) == rank
        ]
        first = _sent(client)[0]
        assert first.kind == ("touch" if part else "poll")
        assert first.request_id == ("r" if part else "")
        assert first.keys == part


@pytest.mark.parametrize("limit, pages", [(128, 0), (129, 2), (192, 2), (193, 3)])
def test_arrival_requires_lookahead_inside_load_limit(guard, client, limit, pages):
    manager = guard(
        client, metadata_inventory_gate=True, direct_refresh_on_arrival_min_blocks=2
    )
    manager._local_ready.update(KEYS)
    req, config = _arrival()
    req.kv_transfer_params = {"max_load_tokens": limit}
    manager.on_new_request(ReqContext("r"))
    manager.refresh_arrival(
        req, config._replace(num_hash_lookahead_tokens=1), OffloadAccessMode.READ
    )
    assert tuple(manager._requests["r"].touched) == KEYS[:pages]


@pytest.mark.parametrize("threshold", [-1, True, "3", 65537])
def test_arrival_rejects_invalid_threshold(guard, threshold):
    with pytest.raises(ValueError, match="direct_refresh_on_arrival_min_blocks"):
        guard(Mock(), direct_refresh_on_arrival_min_blocks=threshold)


@pytest.mark.parametrize(
    "case",
    [
        "default",
        "tier",
        "skip",
        "hint",
        "waiting",
        "window",
        "disabled",
        "short",
        "cancel",
        "resumable",
    ],
)
def test_arrival_skips_ineligible_or_cancelled_requests(guard, case, clients, hint):
    manager = guard(
        metadata_inventory_gate=True,
        direct_persistent=case == "waiting",
        direct_refresh_on_arrival_min_blocks=0 if case == "default" else 3,
    )
    manager._local_ready.update(KEYS)
    req, config = _arrival(case)
    ctx = ReqContext("r")
    if case == "tier":
        ctx = replace(ctx, load_tier_filter=TierFilter())
    elif case == "hint":
        ctx = replace(ctx, kv_hints=msgspec.convert(hint, type=KvHintsEnvelope))
    manager.on_new_request(ctx)
    mode = OffloadAccessMode.WRITE if case == "disabled" else OffloadAccessMode.READ
    manager.refresh_arrival(req, config, mode)
    assert bool(manager._requests["r"].touched) == (case == "cancel")
    manager.on_request_finished(ctx)
    manager.on_schedule_end(SCHEDULE)
    for client in clients:
        assert all(c.kind != "touch" for c in _sent(client))


def _completed_request(req_id, **kwargs):
    # The last sampled token has no KV. One more block is in flight.
    return ReqContext(
        req_id,
        num_computed_tokens=320,
        num_in_flight_tokens=64,
        num_prompt_tokens=128,
        num_tokens=256,
        **kwargs,
    )


@pytest.mark.parametrize("sharded", [False, True])
def test_refresh_piggybacks_on_every_finish(guard, monkeypatch, clients, hint, sharded):
    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    manager = guard(
        cfg=_config(single=not sharded, rank_local=sharded),
        direct_refresh_on_finish=True,
        metadata_max_pending=1,
    )
    ctx = _completed_request("r", kv_hints=msgspec.convert(hint, type=KvHintsEnvelope))
    # Simulate GPU-only reuse. No lookup, load, or store in Guard.
    manager.on_new_request(ctx)
    manager.on_request_keys(KEYS[::-1], POSITIONS[::-1], ctx)
    manager.on_request_finished(ctx)
    # A full mailbox after the hint must preserve the refresh batch
    # and retire each generation once, including owners with no keys.
    manager.on_schedule_end(SCHEDULE)
    for client in clients:
        assert len(client.outbox) == 1
        client.drain.side_effect = [[Response(0)], []]
    manager.on_schedule_end(SCHEDULE)
    for rank, client in enumerate(clients):
        first, finish = _sent(client)
        assert first.kind == "hint"
        expected = [
            k for k in KEYS[:3] if sharded or placement.owner(k, len(clients)) == rank
        ]
        assert finish == metadata.Request(1, "finish", first.request_id, expected)


@pytest.mark.parametrize(
    "case", ["default", "failed", "unknown", "oversize", "inflight"]
)
def test_refresh_ignores_uncommitted_keys(guard, case, client):
    options = {}
    if case != "default":
        options["direct_refresh_on_finish"] = True
    if case == "oversize":
        options["metadata_max_keys_per_request"] = 1
    manager = guard(client, **options)
    ctx = ReqContext("r") if case == "unknown" else _completed_request("r")
    if case == "inflight":
        ctx = replace(
            ctx, num_prompt_tokens=320, num_tokens=320, num_in_flight_tokens=256
        )
    manager.on_new_request(ctx)
    manager.on_request_keys(KEYS[1:2], [128], ctx)
    manager.on_request_keys(KEYS[:1], [64], ctx)
    if case == "failed":
        manager.mark_load_failure(ctx.req_id)
    manager.on_request_finished(ctx)
    manager.on_schedule_end(SCHEDULE)
    expected = [call("finish", "r", KEYS[:1])] if case == "inflight" else []
    assert client.request.call_args_list == [*expected, call("poll")]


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


def test_recovery_precedes_live_inventory_from_earlier_ranks(guard, clients):
    manager = guard(
        cfg=replace(_config(single=False), enable_kv_cache_events=True),
        direct_persistent=True,
        metadata_inventory_gate=True,
    )
    manager.on_schedule_end(SCHEDULE)
    added, removed, unchanged = KEYS[:3]
    for rank, c in enumerate(clients):
        keys = [removed, unchanged] if rank == 0 else list(KEYS[:3])
        events = [_event(keys, recovered=True)]
        if rank == 0:
            events += [_event([added]), _event([removed], removed=True)]
        c.drain.return_value = [Response(0, events=events)]
    manager._drain()
    assert manager._local_ready == {added, unchanged}
    assert [
        (e.keys, e.removed) for e in manager.on_step_end(StepEndContext()).events
    ] == [
        ([added], False),
        ([removed], True),
    ]


def test_incomplete_recovery_queries_workers_and_honors_eviction(guard, clients):
    manager = guard(
        cfg=_config(single=False), direct_persistent=True, metadata_inventory_gate=True
    )
    ctx = ReqContext("restart")
    key = KEYS[0]
    assert manager.lookup([key], ctx)[0] == LookupResult.RETRY
    manager.on_schedule_end(SCHEDULE)
    for rank, c in enumerate(clients):
        keys = None if rank == 2 else [key]
        event = _event(keys, recovered=True)
        c.drain.side_effect = [[Response(0, events=[event])], []]
    manager.on_schedule_end(SCHEDULE)
    assert manager.lookup([key], ctx)[0] == LookupResult.RETRY
    for c in clients:
        c.drain.side_effect = [[], [Response(1), Response(2, statuses=[LOCAL])]]
    manager.on_schedule_end(SCHEDULE)
    assert manager.lookup([key], ctx)[0] == LookupResult.HIT
    evicted = _event([key], removed=True)
    for rank, c in enumerate(clients):
        c.drain.side_effect = [
            [],
            [Response(3, events=[evicted] if rank == 2 else [])],
        ]
    manager.on_schedule_end(SCHEDULE)
    assert manager.lookup([key], ctx)[0] == LookupResult.RETRY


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
def test_lookup_processes_replies_at_schedule_end(guard, client, after_idle):
    manager = guard(
        client, metadata_inventory_gate=True, metadata_max_keys_per_request=1
    )
    client.remote = after_idle
    context = ReqContext("waiting")
    key = KEYS[0]
    if after_idle:
        manager.on_schedule_end(SCHEDULE)
        assert not manager.on_step_end(StepEndContext()).pending
        # A standalone prefetch finished after the last poll.
        events = [_event([key])]
    else:
        manager._local_ready.add(key)
        events = []
    assert manager.lookup([key], context)[0] == LookupResult.RETRY
    assert manager.lookup([KEYS[1]], context)[0] == LookupResult.MISS
    manager.on_schedule_end(SCHEDULE)
    [rid] = manager._queries
    client.drain.reset_mock()
    client.drain.side_effect = [
        [Response(rid, statuses=[LOCAL], events=events)],
        [],
    ]
    assert manager.lookup([key], context)[0] == LookupResult.RETRY
    client.drain.assert_not_called()
    manager.on_schedule_end(SCHEDULE)
    assert manager.lookup([key], context)[0] == LookupResult.HIT
    expected = LookupResult.RETRY if after_idle else LookupResult.MISS
    assert manager.lookup([KEYS[1]], ReqContext("next"))[0] == expected


@pytest.mark.parametrize("sharded", [True, False])
def test_prefetch_after_another_request_starts(guard, monkeypatch, clients, sharded):
    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    manager = guard(
        cfg=_config(single=not sharded, rank_local=sharded),
        metadata_inventory_gate=True,
    )
    ctx = ReqContext("second")
    # The first request keeps the scheduler active. Its outstanding poll
    # predates a standalone prefetch that has completed on every worker.
    manager.on_new_request(ReqContext("first"))
    manager.on_schedule_end(SCHEDULE)
    manager.on_new_request(ctx)
    assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.RETRY
    manager.on_schedule_end(SCHEDULE)
    for i, client in enumerate(clients):
        query = _sent(client)[1]
        event = _event(query.keys)
        events = [event] if query.keys else []
        reply = Response(query.id, [LOCAL] * len(query.keys), events)
        # Rank zero replies a step later than the other ranks.
        client.drain.side_effect = (
            [[Response(0)], [], [reply], []]
            if i == 0
            else [[Response(0), reply], [], [], []]
        )
    manager.on_schedule_end(SCHEDULE)
    assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.RETRY
    manager.on_schedule_end(SCHEDULE)
    assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.HIT
    assert manager.lookup([KEYS[1]], ctx)[0] == LookupResult.MISS


def test_final_store_publishes_even_without_inventory_gate(guard, client):
    manager = guard(client, cfg=replace(_config(), enable_kv_cache_events=True))
    ctx = ReqContext("last")
    manager.on_new_request(ctx)
    done = CompletedTransfer(KEYS, POSITIONS, ctx, StoreTrigger.ON_COMPUTE)
    manager.prepare_store(KEYS, POSITIONS, ctx, trigger=done.trigger)
    manager.on_request_finished(ctx)
    manager.on_schedule_end(SCHEDULE)
    assert manager.on_step_end(StepEndContext([done])).pending
    # The first poll predates the write, so only the second can prove publication.
    assert _schedule(manager, client, Response(0))
    event = _event(list(KEYS))
    client.drain.side_effect = [[Response(1, events=[event])]]
    result = manager.on_step_end(StepEndContext())
    assert not result.pending
    [stored] = result.events
    assert stored.keys == list(KEYS) and not stored.removed


@pytest.fixture
def local_hits(guard, client):
    manager = guard(client)
    ctx = ReqContext("r")
    manager.on_new_request(ctx)
    assert manager.lookup(KEYS, ctx) == [LookupResult.RETRY] * len(KEYS)
    assert manager.on_schedule_end(SCHEDULE)
    client.drain.side_effect = [[Response(0, statuses=[LOCAL] * len(KEYS))]]
    assert not manager.on_step_end(StepEndContext()).pending
    client.drain.side_effect = None
    assert manager.lookup(KEYS, ctx) == [LookupResult.HIT] * len(KEYS)
    return manager, ctx


@pytest.mark.parametrize("preempted", [False, True])
def test_only_restored_prefix_skips_on_hit_write(local_hits, preempted):
    manager, ctx = local_hits
    manager.prepare_load(KEYS[1:], POSITIONS[1:], ctx)
    if preempted:
        manager.on_schedule_end(SCHEDULE._replace(preempted_req_ids=[ctx.req_id]))
    on_hit = manager.prepare_store(KEYS, POSITIONS, ctx, trigger=StoreTrigger.ON_HIT)
    assert on_hit.keys_to_store == (list(KEYS) if preempted else [KEYS[0]])
    assert on_hit.store_spec.keys == tuple(on_hit.keys_to_store)
    computed = manager.prepare_store(
        KEYS, POSITIONS, ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    assert computed.keys_to_store == list(KEYS)


def test_batch_reply_visible_next_step_and_failed_load_recomputes(local_hits):
    manager, ctx = local_hits
    plan = manager.commit_hits(KEYS, POSITIONS, ctx)
    assert plan and plan.readable
    manager.prepare_load(KEYS, POSITIONS, ctx)
    failed = CompletedTransfer(KEYS, POSITIONS, ctx, trigger=None, success=False)
    manager.on_step_end(StepEndContext([failed]))
    assert manager.lookup(KEYS, ctx) == [LookupResult.MISS] * len(KEYS)
    assert manager.commit_hits(KEYS, POSITIONS, ctx) is None


def test_repeated_stores_keep_source_order_and_post_failure_barrier(guard, client):
    manager = guard(client, metadata_inventory_gate=True)
    context = ReqContext("repeated")
    trigger = StoreTrigger.ON_COMPUTE
    manager.on_new_request(context)
    manager._local_ready.update(KEYS[::2])
    output = manager.prepare_store(KEYS, POSITIONS, context, trigger=trigger)
    assert output.keys_to_store == list(KEYS)
    assert output.store_spec.keys == KEYS
    other = ReqContext("overlapping")
    manager.on_new_request(other)
    second = manager.prepare_store(KEYS, POSITIONS, other, trigger=trigger)
    assert second.keys_to_store == list(KEYS)
    assert second.store_spec.request_id == other.req_id
    done = CompletedTransfer(KEYS, POSITIONS, other, trigger)
    manager.on_step_end(StepEndContext([done]))
    assert not manager._post_store_poll
    manager.on_schedule_end(SCHEDULE)
    old_poll = manager._poll_id
    failed = CompletedTransfer(KEYS, POSITIONS, context, trigger, success=False)
    assert manager.on_step_end(StepEndContext([failed])).pending
    assert _schedule(manager, client, Response(id=old_poll))
    poll = manager._poll_id
    assert poll is not None and poll != old_poll
    removal = _event([KEYS[0]], removed=True)
    assert not _schedule(manager, client, Response(id=poll, events=[removal]))
    assert KEYS[0] not in manager._local_ready
    # A post-store poll cannot rule out a subsequent standalone prefetch.
    assert manager.lookup([KEYS[0]], context)[0] == LookupResult.RETRY
    client.drain.side_effect = None
    manager.on_schedule_end(SCHEDULE)
    [query] = manager._queries
    _schedule(manager, client, Response(query, statuses=[MISS]))
    assert manager.lookup([KEYS[0]], context)[0] == LookupResult.MISS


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


def test_fetch_requires_every_rank(guard, clients, hint):
    from vllm.v1.metrics.cache_hit_source import CacheHitSource

    clock = Mock(return_value=4.9)
    manager = guard(
        cfg=replace(
            _config(single=False, rank_local=True), enable_kv_cache_events=True
        ),
        clock=clock,
    )
    ctx = ReqContext("r", kv_hints=msgspec.convert(hint, type=KvHintsEnvelope))
    answers = manager.lookup(KEYS, ctx, record_sync=False)
    assert answers == [LookupResult.RETRY] * len(KEYS)
    manager.on_schedule_end(SCHEDULE)
    for rank, client in enumerate(clients):
        advice, query, poll = _sent(client)
        assert query.peer == "allow" and query.request_id == advice.request_id
        rows = [REMOTE, PENDING, MISS, LOCAL] if rank == 2 else [LOCAL] * 4
        expiry = 5.0 if rank == 2 else None
        reply = Response(query.id, statuses=rows, peer_expiry=expiry)
        client.drain.side_effect = [[Response(advice.id), reply, Response(poll.id)], []]
    manager.on_schedule_end(SCHEDULE)
    assert manager.lookup(KEYS, ctx) == [
        LookupResult.HIT,
        LookupResult.RETRY,
        LookupResult.MISS,
        LookupResult.HIT,
    ]
    assert manager.commit_hits(KEYS, POSITIONS, ctx) is None
    assert manager.commit_hits((), (), ctx) is None
    disabled = replace(ctx, load_tier_filter=TierFilter())
    assert manager.lookup(KEYS, disabled) == [LookupResult.MISS] * len(KEYS)
    assert manager.commit_hits(KEYS[::3], POSITIONS[::3], disabled) is None
    ready = manager.commit_hits(KEYS[::3], POSITIONS[::3], ctx)
    assert ready and ready.readable
    assert ready.sources == {KEYS[0]: CacheHitSource.P2P, KEYS[3]: CacheHitSource.HOST}
    assert manager.prepare_load(KEYS[:1], [64], ctx).request_id == advice.request_id
    # A mixed hit depends on rank zero even without a full local quorum.
    evicted = _event([KEYS[0]], removed=True)
    for rank, c in enumerate(clients):
        c.drain.side_effect = None
        c.drain.return_value = [
            Response(manager._poll_id, events=[evicted] if rank == 0 else [])
        ]
    manager._drain()
    assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.RETRY
    assert not manager.on_step_end(StepEndContext()).events
    clock.return_value = 5.01
    assert manager.lookup([KEYS[3]], ctx)[0] == LookupResult.RETRY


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


@pytest.fixture
def gpu_worker(monkeypatch, actor):
    import torch

    # Replace the GPU and I/O boundary, exercise real submission and completion.
    layout = Mock(page_bytes=4096, device_index=0)
    io = Mock(
        single=False, error=None, incoming=actor.incoming, completed=actor.completed
    )
    monkeypatch.setattr(worker, "PackedLayout", lambda *_: layout)
    monkeypatch.setattr(worker, "DirectIOActor", lambda *_: io)
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: None)
    return worker.DirectGuardWorker(_config(single=False), None)


def test_already_hashed_load_needs_no_transfer(gpu_worker, actor):
    import numpy as np

    empty = np.empty(0, dtype=np.uint64)
    pointers = DevicePointers(empty, empty, (0,), (1,), (3,))
    load = spec.DirectSpec((), "r")
    gpu_worker.submit_load(1, load, pointers)
    [result] = gpu_worker.get_finished()
    assert result.job_id == 1 and result.success
    assert actor.incoming.empty()
    with pytest.raises(ValueError):
        gpu_worker.submit_load(2, load, replace(pointers, group_block_counts=(1,)))


@pytest.mark.parametrize("expedited", [False, True])
def test_load_failure_before_forward(monkeypatch, expedited, actor, gpu_worker):

    client = gpu_worker
    layout, io = client.layout, client.actor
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
            client.make_compute_wait({5})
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


def test_isolated_lookups_ignore_router_hints(guard, clients):
    cfg = _config()
    del cfg.extra_config["direct_rank_ports"]
    manager = guard(cfg=cfg)
    ctx = ReqContext("r", kv_hints=KvHintsEnvelope("0.1", "m", []))
    manager.on_new_request(ctx)
    assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.RETRY
    manager.on_schedule_end(SCHEDULE)
    requests = [msg for client in clients for msg in _sent(client)]
    assert [msg.kind for msg in requests if msg.kind != "poll"] == ["query"]


@pytest.mark.parametrize(
    "status, result", [(LOCAL, LookupResult.HIT), (MISS, LookupResult.MISS)]
)
def test_waiting_request_rechecks_expired_hits(guard, client, status, result):
    now = 0.0
    manager = guard(client, clock=lambda: now)
    ctx = ReqContext("waiting")
    for delay, reply in [(0.0, LOCAL), (6.0, LOCAL), (53.0, status)]:
        now += delay
        assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.RETRY
        manager.on_schedule_end(SCHEDULE)
        [qid] = manager._queries
        _schedule(manager, client, Response(qid, statuses=[reply]))
    assert manager.lookup([KEYS[0]], ctx)[0] == result


@pytest.mark.parametrize("status", [LOCAL, REMOTE])
def test_hinted_expiry_depends_on_hit_source(guard, client, status):
    now = 0.0
    client.remote = True
    manager = guard(client, clock=lambda: now)
    ctx = ReqContext("waiting", kv_hints=KvHintsEnvelope("0.1", "m", []))
    for _ in range(2):
        assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.RETRY
        manager.on_schedule_end(SCHEDULE)
        replies = [
            Response(qid, statuses=[status]) if q else Response(qid)
            for qid, q in manager._queries.items()
        ]
        _schedule(manager, client, *replies)
        assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.HIT
        now += 6
    expected = LookupResult.MISS if status == REMOTE else LookupResult.RETRY
    assert manager.lookup([KEYS[0]], ctx)[0] == expected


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
def test_renew_only_while_queued(guard, client, action, expected):
    now = 0
    manager = guard(client, clock=lambda: now)
    ctx = ReqContext("waiting")
    key = KEYS[0]
    assert manager.lookup([key], ctx)[0] == LookupResult.RETRY
    # No foreground lookups for several freshness windows.
    for now in (0, 4, 8, 12):
        start = client.request.call_count
        manager.on_schedule_end(SCHEDULE)
        calls = client.request.call_args_list[start:]
        qid = start + calls.index(call("query", ctx.req_id, (key,), peer=None))
        assert not now or not manager.on_step_end(StepEndContext()).pending
        if now == 12:
            if action == "cancel":
                manager.on_request_finished(ctx)
                ctx = ReqContext(ctx.req_id)
                manager.on_new_request(ctx)
            elif action == "load":
                manager.prepare_load([key], [64], ctx)
            elif action == "store":
                manager.prepare_store([key], [64], ctx, trigger=StoreTrigger.ON_COMPUTE)
            elif action == "failed":
                manager.mark_load_failure(ctx.req_id)
        _schedule(manager, client, Response(qid, statuses=[LOCAL]))
    now = 14
    assert manager.lookup([key], ctx)[0] == expected


@pytest.mark.parametrize("withdrawal", ["miss", "pending", "invalidate", "no_reply"])
def test_expiry_during_prefix_scan(guard, client, withdrawal):
    now = 0
    manager = guard(client, clock=lambda: now)
    ctx = ReqContext("scan")
    a, b = KEYS[:2]
    for key in (a, b):
        assert manager.lookup([key], ctx)[0] == LookupResult.RETRY
    manager.on_schedule_end(SCHEDULE)
    _schedule(manager, client, Response(0, statuses=[LOCAL, MISS]))
    now = 4
    manager.on_schedule_end(SCHEDULE)
    assert manager.lookup([a], ctx)[0] == LookupResult.HIT
    if withdrawal != "no_reply":
        query = call("query", ctx.req_id, (a,), peer=None)
        qid = client.request.call_args_list.index(query)
        removed = _event([a], removed=True)
        events = (
            [removed, dict(removed, removed=False)]
            if withdrawal == "invalidate"
            else []
        )
        status = {"miss": MISS, "pending": PENDING}.get(withdrawal, LOCAL)
        client.drain.return_value = [Response(qid, statuses=[status], events=events)]
    now = 5
    # A MISS here would let the scheduler count the withdrawn first key.
    assert manager.lookup([b], ctx)[0] == LookupResult.RETRY
    assert manager.lookup([a], ctx)[0] != LookupResult.HIT


def test_recheck_budget_and_backpressure(guard, client):
    now = 0
    ctx = ReqContext("waiting")
    manager = guard(client, clock=lambda: now)
    assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.RETRY
    client.request.side_effect = [0, 1, BufferError(), *range(2, 68)]
    manager.on_schedule_end(SCHEDULE)
    _schedule(manager, client, Response(0, statuses=[LOCAL]))
    now = 3
    manager.on_schedule_end(SCHEDULE)  # Full transport, no budget spent.
    for qid in range(2, 66):
        manager.on_schedule_end(SCHEDULE)
        manager.on_schedule_end(SCHEDULE)  # No duplicate while pending.
        _schedule(manager, client, Response(qid, statuses=[LOCAL]))
        now += 3
    manager.on_schedule_end(SCHEDULE)
    assert client.request.call_count == 67
    now += 3
    assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.RETRY
    manager.on_schedule_end(SCHEDULE)
    assert manager.on_step_end(StepEndContext()).pending


@pytest.mark.parametrize("late_reply", [True, False])
def test_stale_queries_eventually_allow_recomputation(guard, client, late_reply):
    now = 0.0
    manager = guard(
        client, cfg=_config(single=False), metadata_status_ttl_ms=1, clock=lambda: now
    )
    ctx = ReqContext("r")
    for _ in range(2 if late_reply else 9):
        assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.RETRY
        manager.on_schedule_end(SCHEDULE)
        [query] = manager._queries
        if late_reply:
            now += 0.005
        _schedule(manager, client, Response(query, statuses=[LOCAL]))
        now += 0.005
    assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.MISS


@pytest.mark.parametrize("republish", [False, True])
def test_eviction_only_invalidates_overlapping_requests(guard, client, republish):
    manager = guard(
        client, cfg=_config(single=republish), metadata_inventory_gate=republish
    )
    a, b = ReqContext("a"), ReqContext("b")
    manager.on_schedule_end(SCHEDULE)
    assert manager.lookup([KEYS[0]], a)[0] == LookupResult.RETRY
    assert manager.lookup([KEYS[1]], b)[0] == LookupResult.RETRY
    manager.on_schedule_end(SCHEDULE)
    event = _event([KEYS[0]], removed=True)
    events = [event, dict(event, removed=False)] if republish else [event]
    _schedule(
        manager,
        client,
        Response(0, events=events),
        Response(1, statuses=[LOCAL]),
        Response(2, statuses=[LOCAL]),
    )
    assert manager.lookup([KEYS[0]], a)[0] == LookupResult.RETRY
    assert manager.lookup([KEYS[1]], b)[0] == LookupResult.HIT


def test_event_metadata_waits_for_the_last_overlapping_write(guard, client):
    manager = guard(
        client,
        cfg=replace(_config(), enable_kv_cache_events=True),
        self_describing_kv_events=True,
    )
    ctx = ReqContext("r")
    done = CompletedTransfer(
        KEYS, POSITIONS, ctx, StoreTrigger.ON_COMPUTE, success=False
    )
    for _ in range(2):
        manager.prepare_store(KEYS, POSITIONS, ctx, trigger=done.trigger)

    # Poll 0 can only acknowledge the first write, even if both are done
    # when the reply arrives. Metadata must survive until poll 1 returns.
    assert manager.on_step_end(StepEndContext([done])).pending
    manager.on_schedule_end(SCHEDULE)
    assert manager.on_step_end(StepEndContext([done])).pending
    assert _schedule(manager, client, Response(0))
    assert not manager.on_step_end(StepEndContext()).events
    client.drain.return_value = [Response(1)]
    [cleanup] = manager.on_step_end(StepEndContext()).events
    assert cleanup.metadata_only and cleanup.removed and set(cleanup.keys) == set(KEYS)


def test_completed_prefetch_reopens_a_cached_miss(guard, client):
    manager = guard(client, cfg=_config(single=False), metadata_query_batch_keys=1)
    ctx = ReqContext("pending")
    assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.RETRY
    assert manager.lookup([KEYS[1]], ctx)[0] == LookupResult.RETRY
    manager.on_schedule_end(SCHEDULE)
    _schedule(manager, client, Response(0, statuses=[MISS]))
    assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.MISS
    # No speculative suffix after a miss.
    assert not manager.on_step_end(StepEndContext()).pending
    event = _event([KEYS[0]])
    _schedule(manager, client, Response(1, events=[event]))
    # A publication authorizes another exact query, never a hit on its own.
    assert manager.lookup([KEYS[0]], ctx)[0] == LookupResult.RETRY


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
