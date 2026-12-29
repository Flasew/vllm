# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the direct KVCR adapter and its sharded Guard endpoint."""

import importlib.util
from contextlib import closing
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, call

import msgspec
import pytest

from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct import (
    connector,
    metadata,
    placement,
    spec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.layout import (
    BlockPositions,
    PackedLayout,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.manager import (
    DirectGuardManager,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.metadata import (
    RankQuorum,
    Response,
)
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.worker import (
    DirectGuardWorker,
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
    TransferResult,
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
    actor.client._core = actor.client
    actor.client.poll_completed.return_value = []
    return actor


def _worker_query(actor, keys):
    request = metadata.Request(id=1, kind="query", keys=keys, request_id="req")
    reply = Response(1)
    actor._dispatch(request, reply)
    return reply


def test_worker_probe_shares_poll_with_transfers(actor, hint, monkeypatch):
    import kvcr.types as kt

    keys = [b"local", b"peer", b"peer", b"absent"]
    local = (kt.QueryStatus.HIT, kt.CacheTier.LOCAL_G2)
    remote = (kt.QueryStatus.FETCHABLE, kt.CacheTier.REMOTE_G2)
    now = 1.0
    monkeypatch.setattr("time.monotonic", lambda: now)
    actor._probe_ttl = 0.02
    actor.client.query.return_value = [local]
    actor.client.probe.return_value = 11
    assert _worker_query(actor, keys[:1]).statuses == [["HIT", "LOCAL_G2"]]
    actor.client.query.assert_called_once_with(keys[:1], None, expected_layout=["p0"])
    actor.client.probe.assert_not_called()
    monkeypatch.setattr(kt, "OpEntryResult", SimpleNamespace(confirmation=None))
    actor._dispatch(metadata.Request(0, "hint", "req", hint=hint), Response(0))
    actor.client.query.return_value = [local, remote, remote, remote]
    for _ in range(2):
        assert (
            _worker_query(actor, keys).statuses
            == [["HIT", "LOCAL_G2"]] + [["FETCHING", "REMOTE_G2"]] * 3
        )
    proof = _proof(0)
    batch = [b"peer", b"absent"]
    proofs = actor.client.probe.call_args.kwargs.get("proofs")
    if proofs is None:
        remote_call = call(
            batch, request_id="req", expected_layout=["p0"], confirm=True
        )
    else:
        remote_call = call(batch, "req", ["p0"], proofs=proofs)
        proofs[b"peer"] = proof
    assert actor.client.probe.call_args_list == [remote_call]
    result = SimpleNamespace(success=True, confirmation=proof)
    store = SimpleNamespace(failed=False, pending_keys={b"other"})
    actor.operation_jobs[12] = store, {b"other"}
    actor.client.poll_completed.return_value = [
        (
            11,
            {
                b"peer": result,
                b"absent": SimpleNamespace(success=True, confirmation=None),
            },
        ),
        (12, {b"other": result}),
    ]
    actor._poll()
    actor.client.poll_completed.return_value = []
    reply = _worker_query(actor, keys)
    assert reply.statuses == [
        ["HIT", "LOCAL_G2"],
        ["FETCHABLE", "REMOTE_G2"],
        ["FETCHABLE", "REMOTE_G2"],
        ["MISS", None],
    ]
    assert reply.observations == [None, proof, proof, None]
    assert not store.pending_keys and not actor.operation_jobs and not actor._probe_jobs
    now += 0.021
    actor.client.query.return_value[0] = (kt.QueryStatus.MISS, None)
    assert _worker_query(actor, keys).statuses[:2] == [
        ["MISS", None],
        ["FETCHING", "REMOTE_G2"],
    ]


def test_worker_probe_batch_limit_and_local_compatibility(actor, hint, monkeypatch):
    import kvcr.types as kt
    from kvcr.hints import readiness

    monkeypatch.delattr(readiness, "probe_blocks", raising=False)
    monkeypatch.setattr(kt, "OpEntryResult", object)
    actor._dispatch(metadata.Request(0, "hint", "req", hint=hint), Response(0))
    actor.client.query.return_value = [(kt.QueryStatus.MISS, None)]
    assert _worker_query(actor, [b"k"]).statuses == [["MISS", None]]
    actor.client.query.assert_called_once_with([b"k"], None, expected_layout=["p0"])
    actor.client.probe.assert_not_called()
    monkeypatch.setattr(kt, "OpEntryResult", SimpleNamespace(confirmation=None))
    actor._dispatch(metadata.Request(1, "hint", "req", hint=hint), Response(1))
    keys = [i.to_bytes(2, "big") for i in range(257)]
    actor.client.query.return_value = [
        (kt.QueryStatus.FETCHABLE, kt.CacheTier.REMOTE_G2)
    ] * len(keys)
    actor.client.probe.side_effect = [11, 12]
    assert _worker_query(actor, keys).statuses == [["FETCHING", "REMOTE_G2"]] * len(
        keys
    )
    assert [c.args[0] for c in actor.client.probe.call_args_list] == [
        keys[:256],
        keys[256:],
    ]


def test_worker_partial_probe_admission_and_duplicates(actor):
    from kvcr.types import CacheTier, QueryStatus

    actor._probe_rows["req"] = {}
    actor.client.probe.side_effect = [11, BufferError()]
    keys = [i.to_bytes(2, "big") for i in range(257)]
    batch = keys + [keys[0], keys[-1]]
    actor.client.query.return_value = [
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)
    ] * len(batch)
    wait, miss = ["FETCHING", "REMOTE_G2"], ["MISS", None]
    assert _worker_query(actor, batch).statuses == [wait] * 256 + [miss, wait, miss]
    assert set(actor._probe_rows["req"]) == set(keys[:256])


def test_worker_discards_late_probes(actor, monkeypatch):
    from kvcr.types import CacheTier, QueryStatus

    now = 1.0
    monkeypatch.setattr("time.monotonic", lambda: now)
    actor.client.query.return_value = [(QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)]
    actor.client.probe.side_effect = [11, 12, BufferError()]
    for _ in range(2):
        actor._probe_rows["req"] = {}
        assert _worker_query(actor, [b"k"]).statuses == [["FETCHING", "REMOTE_G2"]]
        if actor.client.probe.call_count == 1:
            actor._finish_request("req")
            assert not actor._probe_rows
    result = SimpleNamespace(success=True, confirmation=_proof(0))
    actor.client.poll_completed.return_value = [(11, {b"k": result})]
    actor._poll()
    assert _worker_query(actor, [b"k"]).statuses == [["FETCHING", "REMOTE_G2"]]
    now += 5.0
    assert _worker_query(actor, [b"k"]).statuses == [["MISS", None]]
    actor.client.poll_completed.return_value = [(12, {b"k": result})]
    actor._poll()
    assert _worker_query(actor, [b"k"]).statuses == [["MISS", None]]
    assert _worker_query(actor, [b"busy"]).statuses == [["MISS", None]]
    assert not actor._probe_jobs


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
    from kvcr.hints.partition import shard_for_hash

    monkeypatch.setattr(placement, "INSTANCE_MODE", True)
    for raw in [b"\xff", bytes(range(8)), bytes(range(32)), b"\xff" * 32]:
        expected = shard_for_hash(int.from_bytes(raw[-8:], "big"), width)
        for group in (0, 1, 513):
            assert placement.owner(make_offload_key(raw, group), width) == expected


def test_launcher_uses_one_host_budget_and_one_public_port(monkeypatch, launcher):
    monkeypatch.delenv("DIRECT_REFRESH_ON_FINISH", raising=False)
    monkeypatch.delenv("DIRECT_REFRESH_ON_ARRIVAL_MIN_BLOCKS", raising=False)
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
    assert not extra["direct_refresh_on_finish"]
    assert extra["direct_refresh_on_arrival_min_blocks"] == 0
    monkeypatch.setenv("DIRECT_REFRESH_ON_FINISH", "1")
    monkeypatch.setenv("DIRECT_REFRESH_ON_ARRIVAL_MIN_BLOCKS", "512")
    cfg = launcher.config_for("guard.sock", "digest", budget)
    assert cfg["kv_connector_extra_config"]["direct_refresh_on_finish"]
    assert (
        cfg["kv_connector_extra_config"]["direct_refresh_on_arrival_min_blocks"] == 512
    )
    monkeypatch.setenv("DIRECT_INSTANCE_PORT", "27773")
    with pytest.raises(ValueError, match="overlapping"):
        launcher.endpoint()


@pytest.mark.parametrize(("width", "block"), [(1, 32), (3, 64), (4, 128), (8, 16)])
def test_sharded_spec_and_launcher(monkeypatch, launcher, width, block):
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
            **({"direct_private_base": 5000} if single or rank_local else {}),
        },
        engine_id="test",
        model=OffloadingModelConfig("test", "fp8_ds_mla" if single else "float16"),
        cache=OffloadingCacheConfig(block, 1),
        parallel=OffloadingParallelConfig(
            0, width, width, width, 1, 1, 1, 0, 1, None, False
        ),
        replicated_layout=single,
    )


@pytest.fixture
def clients(monkeypatch, request):
    # Only the IPC boundary is simulated. Use the real quorum and wire replies.
    width = getattr(request, "param", 4)
    clients = [Mock(spec=metadata.MetadataClient) for _ in range(width)]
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


@pytest.mark.parametrize("end", [None, 0, -64, 63, 65])
def test_remote_position_requires_a_whole_block(end):
    positions = BlockPositions(64, 4)
    positions.observe(KEYS[0], end)
    assert not positions.allows(KEYS[0])


def test_remote_position_conflicts_and_reuse():
    positions = BlockPositions(64, 4)
    first, other, moved, stable = KEYS
    positions.observe(first, 64)
    positions.observe(first, 64)
    assert positions.allows(first)
    positions.observe(other, 64)
    assert not positions.allows(first) and not positions.allows(other)
    positions.observe(moved, 128)
    positions.observe(moved, 192)
    assert not positions.allows(moved)
    positions.observe(stable, 256)
    positions.release(stable)
    assert not positions.allows(stable)
    positions.observe(stable, 256)
    assert positions.allows(stable)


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
        assert (
            not state.statuses and not state.queued and not ctx._offload_key_positions
        )
        for client in clients:
            client.drain.return_value = []
            client.request.reset_mock()
        manager.on_schedule_end(None)
        assert not state.touched and not state.known
        for rank, client in enumerate(clients):
            part = [
                k for k in prefix if sharded or placement.owner(k, len(clients)) == rank
            ]
            first = client.request.call_args_list[0]
            if part:
                assert first.args[:2] == ("touch", "r")
                assert list(first.args[2]) == part
            else:
                assert first == call("poll")
    finally:
        manager.shutdown()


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
            ctx.status.config.num_hash_lookahead_tokens = 1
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
            assert all(c.args[0] != "touch" for c in client.request.call_args_list)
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
            client.request.assert_called_once()
            client.drain.side_effect = [[Response(0)], []]
        manager.on_schedule_end(None)
        for rank, client in enumerate(clients):
            first, finish = client.request.call_args_list
            assert first.args[0] == "hint"
            expected = [
                k
                for k in KEYS[:3]
                if sharded or placement.owner(k, len(clients)) == rank
            ]
            assert finish.args[:2] == ("finish", first.args[1])
            assert list(finish.args[2]) == expected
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
        expected = KEYS[:1] if case == "inflight" else ()
        assert client.request.call_args_list == [
            call("finish", "r", expected),
            call("poll"),
        ]
    finally:
        manager.shutdown()


def test_finish_retires_hint_even_when_refresh_fails():
    actor = Mock()
    finish = metadata.Request(0, "finish", "empty")
    DirectIOActor._dispatch(actor, finish, Response(0))
    actor.client.align_sequence.side_effect = RuntimeError("unavailable")
    finish = metadata.Request(1, "finish", "busy", list(KEYS))
    with pytest.raises(RuntimeError, match="unavailable"):
        DirectIOActor._dispatch(actor, finish, Response(1))
    assert actor.mock_calls == [
        call._finish_request("empty"),
        call.client.align_sequence(list(KEYS), use_current_time=True),
        call._finish_request("busy"),
    ]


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


def _proof(rank, **extra):
    proof = dict(
        status="FETCHABLE",
        source_endpoint="tcp://source:1",
        source_incarnation=f"peer-{rank}",
        source_progress_epoch=1,
        request_generation=f"request-{rank}",
        residency_generation=1,
        observed_at_monotonic=1.0,
        valid_until_monotonic=5.0,
    )
    return dict(proof, **extra)


@pytest.mark.parametrize(
    "clients,block", [(1, 32), (3, 64), (4, 128), (8, 16)], indirect=["clients"]
)
def test_sharded_load_requires_every_slice(clients, block, hint):
    cfg = _config(single=False, rank_local=True, width=len(clients), block=block)
    now = 2.0
    manager = DirectGuardManager(cfg, clock=lambda: now)
    ctx = ReqContext("r", kv_hints=msgspec.convert(hint, type=KvHintsEnvelope))
    try:
        manager.on_new_request(ctx)
        first, second = keys = KEYS[:2]
        for i, key in enumerate(keys, 1):
            ctx.set_offload_key_position(key, i * block)
            assert manager.lookup(key, ctx) == LookupResult.RETRY
        manager.on_schedule_end(None)
        for rank, client in enumerate(clients):
            native = client.request.call_args_list[0].args[1]
            assert client.request.call_args_list[:2] == [
                call("hint", native, hint=hint),
                call("query", native, keys),
            ]
            reply = Response(
                id=1,
                statuses=[["HIT", "LOCAL_G2"], ["FETCHABLE", "REMOTE_G2"]],
                observations=[None, _proof(rank, valid_until_monotonic=5.0 - rank / 4)],
            )
            replies = [Response(id=0), reply, Response(id=2)]
            client.drain.side_effect = [[], replies] if rank == 0 else [replies, []]
        manager._drain()
        assert manager.lookup(second, ctx) == LookupResult.RETRY
        manager._drain()
        assert manager.lookup(first, ctx) == LookupResult.HIT
        assert manager.lookup(second, ctx) == LookupResult.HIT
        spec = manager.prepare_load(keys, ctx)
        assert spec.keys == keys and spec.local_only == (0,) and not spec.stale
        now = 5.0 - (len(clients) - 1) / 4
        # Expiry can be detected during the same prefix scan or at allocation.
        if len(clients) > 1:
            assert manager.lookup(KEYS[2], ctx) == LookupResult.RETRY
        assert manager.prepare_load(keys, ctx).stale
        assert manager.lookup(second, ctx) == LookupResult.RETRY
        with pytest.raises(ValueError, match="lacks confirmed"):
            manager.prepare_load(keys, ctx)
    finally:
        manager.shutdown()


def test_stale_load_fails_without_dma_or_fanout():
    worker = DirectGuardWorker.__new__(DirectGuardWorker)
    worker.actor = Mock(error=None, completed=Queue())
    worker._active, worker._finished, worker._load_deadlines = set(), {}, {}
    worker.overlap_nixl = True
    stale = spec.DirectSpec(KEYS, "r", stale=True)
    assert worker.submit_load(7, stale, None)
    assert worker.get_finished() == [TransferResult(7, False)]
    assert not worker._active and not worker._load_deadlines
    with pytest.raises(RuntimeError, match="synchronous load"):
        worker.submit_load(8, stale, None, expedited=True)
    worker.actor.incoming.put.assert_not_called()


def test_sharded_query_rejects_mixed_or_unproven_sources(clients, hint):
    cfg = _config(single=False, rank_local=True)
    with closing(RankQuorum(cfg, max_pending=8)) as q:
        q.request("hint", "r", hint=hint)
        q.request("query", "r", KEYS)
        q.request("finish", "r")
        remote = ["FETCHABLE", "REMOTE_G2"]
        pending = ["FETCHING", "REMOTE_G2"]
        miss = ["MISS", None]
        local = ["HIT", "LOCAL_G2"]
        for rank, client in enumerate(clients):
            proof = _proof(rank)
            reply = Response(
                id=1, statuses=[remote] * len(KEYS), observations=[proof] * len(KEYS)
            )
            if rank == 2:
                reply.statuses = [local, miss, pending, remote]
                reply.observations = [None, _proof(rank, status="MISS"), proof, None]
            client.drain.return_value = [Response(id=0), reply, Response(id=2)]
        _, merged, _ = q.drain()
        assert merged.statuses == [miss, miss, pending, pending]
        negative = {"ranks": [None, None, _proof(2, status="MISS"), None]}
        assert merged.observations == [None, negative, None, None]
        # Finishing the request revokes authority for subsequent queries.
        query = q.request("query", "r", KEYS[:1])
        for client in clients:
            client.drain.return_value = [Response(id=query, statuses=[remote])]
        with pytest.raises(ValueError, match="status"):
            q.drain()


def test_sharded_source_restart_expires_all_remote_blocks(clients, hint):
    cfg = _config(single=False, rank_local=True)
    manager = DirectGuardManager(cfg, clock=lambda: 3.0)
    ctx = ReqContext("r", kv_hints=msgspec.convert(hint, type=KvHintsEnvelope))
    manager.on_new_request(ctx)
    state = manager._requests["r"]

    def validate(proofs):
        return manager._remote_observation_deadline(
            state, {"ranks": proofs}, "FETCHABLE", 6.0, KEYS[:1], KEYS[0]
        )

    try:
        old = [_proof(i) for i in range(len(clients))]
        with pytest.raises(ValueError, match="Incomplete"):
            validate(old[:-1])
        with pytest.raises(ValueError, match="source differs"):
            validate([*old[:-1], _proof(3, source_endpoint="tcp://other:1")])
        assert validate(old) == 5.0
        state.statuses[KEYS[1]] = ("FETCHABLE", "REMOTE_G2")
        state.statuses[KEYS[2]] = ("HIT", "LOCAL_G2")
        state.inflight.add(KEYS[3])
        new = _proof(3, source_incarnation="new", observed_at_monotonic=2.0)
        assert validate([*old[:-1], new]) == 5.0
        assert state.statuses == {KEYS[2]: ("HIT", "LOCAL_G2")}
        assert set(state.queued) == {KEYS[1]}
        assert state.deferred_requery == {KEYS[3]}
        assert validate(old) is None
    finally:
        manager.shutdown()


@pytest.mark.parametrize("replicated", [True, False])
def test_placement_uses_transfer_config(monkeypatch, replicated):
    from vllm.config.kv_transfer import KVCacheAccess

    # A stale process environment must not determine the new instance's layout.
    monkeypatch.setenv("DIRECT_MLA_FANOUT", "" if replicated else "nixl")
    cfg = SimpleNamespace(kv_connector_extra_config={"direct_mla_single": replicated})
    access = connector.KVCRDirectGuardConnector.kv_cache_access(cfg)
    assert access & KVCacheAccess.REGISTERS
    assert bool(access & KVCacheAccess.EXPORTS_FABRIC) == replicated


def test_lookup_processes_replies_at_schedule_end(monkeypatch):
    monkeypatch.setenv("DIRECT_DRAIN_BEFORE_LOOKUP", "1")
    config = _config()
    config.extra_config["metadata_inventory_gate"] = True
    client = Mock()
    client.request.side_effect = iter(range(10))
    client.drain.return_value = []
    manager = DirectGuardManager(config, client=client)
    context = ReqContext("waiting")
    key = KEYS[0]
    try:
        manager._local_ready.add(key)
        assert manager.lookup(key, context) == LookupResult.RETRY
        manager.on_schedule_end(None)
        [rid] = manager._queries
        client.drain.reset_mock()
        client.drain.side_effect = [
            [Response(id=rid, statuses=[["HIT", "LOCAL_G2"]])],
            [],
        ]
        assert manager.lookup(key, context) == LookupResult.RETRY
        client.drain.assert_not_called()
        manager.on_schedule_end(None)
        assert manager.lookup(key, context) == LookupResult.HIT
    finally:
        manager.shutdown()


def test_repeated_stores_keep_source_order_and_post_failure_barrier():
    from vllm.v1.kv_offload.base import StoreTrigger

    config = _config()
    config.extra_config.update(metadata_inventory_gate=True, enable_telemetry=True)
    client = Mock()
    client.request.side_effect = iter(range(10))
    client.drain.return_value = []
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
