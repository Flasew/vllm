# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-free TP smoke, actual vLLM descriptors, NIXL, GPU and Guard."""

import argparse
import hashlib
import json
import multiprocessing
import os
import time

from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.placement import (
    launched_size,
    owner,
)


def block_sizes():
    # Arbitrary packed payloads. A serving worker takes geometry from vLLM.
    return [int(os.environ.get("DIRECT_PAGE_BYTES", "1822720"))]


def page_maps(count, rank, tp):
    """Opposite rotations preserve logical RNG order but vary local page IDs."""
    if not 0 <= rank < tp <= count:
        raise ValueError("Need at least one page per rank")
    shift = rank * count // tp
    src = [1 + (i - shift) % count for i in range(count)]
    dst = [1 + count + (i + shift) % count for i in range(count)]
    return src, dst


def page_spans(src_rows, dst_rows, start, length):
    """Pair contiguous slices even if either GPU range wraps independently."""
    count = len(src_rows)
    if not 0 <= start < start + length <= count:
        raise ValueError("Invalid source interval")
    while length:
        src, dst = src_rows[start], dst_rows[start]
        n = min(length, count + 1 - src, 2 * count + 1 - dst)
        yield slice(src, src + n), slice(dst, dst + n)
        start += n
        length -= n


def exercise(rank, barrier, transfer, after_store=None, peer=None):
    import torch

    tp = launched_size()
    torch.cuda.set_device(rank)
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct import connector
    from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.spec import (
        DirectSpec,
    )
    from vllm.v1.kv_offload.base import (
        CanonicalKVCacheRef,
        CanonicalKVCaches,
        CanonicalKVCacheTensor,
        GPULoadStoreSpec,
        LookupResult,
        ReqContext,
        ScheduleEndContext,
        StoreTrigger,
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

    cfg = KVTransferConfig(**transfer)
    cls = KVConnectorFactory.get_connector_class(cfg)
    if cls is not connector.KVCRDirectGuardConnector:
        raise ValueError("Wrong connector")
    sizes = block_sizes()
    instance = "direct_private_base" in cfg.kv_connector_extra_config
    single = cfg.kv_connector_extra_config.get("direct_mla_single", False)
    sharded = cfg.kv_connector_extra_config.get("direct_rank_local", False)
    tokens = cfg.kv_connector_extra_config["router_hint_block_size"]
    if (
        sharded == single
        or cfg.kv_connector_extra_config.get("direct_one_guard")
        or len(cfg.kv_connector_extra_config["control_ports"])
        != (1 if instance else tp)
        or cfg.kv_connector_extra_config["cpu_bytes_to_use"] != 0
    ):
        raise ValueError("Sharded test requires one Guard per GPU and no CPU primary")
    if len(sizes) != 1:
        raise ValueError("Use VLLM_KV_CACHE_LAYOUT=BLHNC for packed MLA")
    count = 2 * tp  # Two distinct rows per owner in the small test.
    src_rows, dst_rows = page_maps(count, rank, tp)
    config = OffloadingConfig(
        groups=(OffloadingGroupConfig(tokens, tuple(map(str, range(len(sizes)))), 0),),
        worker_kv_bytes_per_block=sum(sizes),
        enable_kv_cache_events=False,
        extra_config=cfg.kv_connector_extra_config,
        engine_id="direct-smoke",
        model=OffloadingModelConfig(
            "smoke", "nvfp4" if sharded else "fp8_ds_mla", 4096
        ),
        cache=OffloadingCacheConfig(tokens, 1),
        parallel=OffloadingParallelConfig(rank, tp, tp, tp, 1, 1, 1, 0, 1, None, False),
        replicated_layout=single,
        canonical_layout=False,
    )
    spec = OffloadingSpecFactory.create_spec(config)
    if spec.replicated_layout or spec.extra_config.get("cpu_bytes_to_use", 0):
        raise ValueError("Unexpected CPU primary or replicated layout")
    device = torch.device(f"cuda:{rank}")
    layers = [
        torch.zeros([max(16, 2 * count + 1), n], dtype=torch.int8, device=device)
        for n in sizes
    ]
    # Detect cross-rank swaps even when every rank has the same logical keys.
    torch.manual_seed(64000 + (rank if sharded else 0))
    for layer in layers:
        for row in src_rows:
            layer[row].random_(-128, 128)
    caches = CanonicalKVCaches(
        [CanonicalKVCacheTensor(layer, n) for layer, n in zip(layers, sizes)],
        [[CanonicalKVCacheRef(0, sizes[0])]],
    )

    def test_key(i):
        digest = hashlib.sha256(i.to_bytes(4, "big")).digest()
        # Exercise every ordered reader/owner pair in the small test.
        if instance:
            digest = digest[:-8] + i.to_bytes(8, "big")
        else:
            digest = bytes([i % tp]) + digest[1:]
        return make_offload_key(digest, 0)

    keys = tuple(test_key(i) for i in range(count))

    def local_count(subset):
        if sharded:
            return len(subset)
        return sum(owner(k, tp) == rank for k in subset)

    stored = local_count(keys)
    if stored * sum(sizes) > config.extra_config["guard_pool_bytes"]:
        raise ValueError("A shard exceeds its budget. Reduce DIRECT_PAGE_BYTES")
    print(f"DIRECT_SHARD_SOURCE_ROWS {rank} {src_rows[0]} {count}", flush=True)

    print(f"DIRECT_SHARD_DEST_ROWS {rank} {dst_rows[0]} {count}", flush=True)

    def matches(layer, start, length):
        # No gather or extra GPU buffer. Compare outside the measured interval.
        return all(
            torch.equal(layer[src], layer[dst])
            for src, dst in page_spans(src_rows, dst_rows, start, length)
        )

    def ptrs(rows):
        return resolve_device_pointers(GPULoadStoreSpec(rows, [len(rows)], [0]), caches)

    worker = spec.get_worker(caches)
    manager = spec.get_manager() if rank == 0 else None

    def expect_success(job_id, expected):
        worker.wait({job_id})
        results = worker.get_finished()
        if len(results) != 1 or (
            results[0].job_id,
            results[0].success,
            results[0].transfer_size,
        ) != (job_id, True, expected * sum(sizes)):
            raise RuntimeError(f"TP{rank} failed job {job_id}: {results}")

    def drain_scheduler():
        deadline = time.monotonic() + 30
        while manager.has_pending_work():
            manager.on_schedule_end(ScheduleEndContext([], []))
            if time.monotonic() > deadline:
                raise TimeoutError("Scheduler still awaiting metadata")
            time.sleep(0.001)

    def peer_fetch(endpoint, pipes):
        from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct import (
            worker as direct_worker,
        )
        from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
        from vllm.v1.metrics.cache_hit_source import CacheHitSource

        for job_id, action in enumerate(("kv.fetch", "kv.evict_on_fetch"), 1):
            if manager:
                payload = dict(
                    source_control_endpoint=endpoint,
                    block_hashes=[direct_worker.Keys.encode_to_router(k) for k in keys],
                )
                hint = KvHintsEnvelope(
                    "0.1", action, [KvHintAction("load", action, "1.0", payload)]
                )
                ctx = ReqContext(action, kv_hints=hint)
                for i, key in enumerate(keys, 1):
                    ctx.set_offload_key_position(key, tokens * i)
                manager.on_new_request(ctx)
                deadline = time.monotonic() + 30
                while True:
                    states = [manager.lookup(key, ctx) for key in keys]
                    if all(s == LookupResult.HIT for s in states):
                        break
                    if LookupResult.MISS in states or time.monotonic() > deadline:
                        raise RuntimeError(f"Remote readiness failed: {states}")
                    manager.on_schedule_end(ScheduleEndContext([], []))
                    time.sleep(0.001)
                if any(
                    manager.get_load_source(k, ctx) != CacheHitSource.P2P for k in keys
                ):
                    raise RuntimeError("Expected remote KV for every block")
                load = manager.prepare_load(keys, ctx)
                for pipe in pipes:
                    pipe.send(load)
            else:
                load = pipes.recv()
            layers[0][count + 1 :].zero_()
            torch.cuda.synchronize()
            barrier.wait()
            if not worker.submit_load(job_id, load, ptrs(dst_rows)):
                raise RuntimeError("Remote load refused")
            expect_success(job_id, stored)
            if not matches(layers[0], 0, count):
                raise RuntimeError(f"{action} returned wrong bytes for rank {rank}")
            print(
                "DIRECT_REMOTE_VERIFIED", action, rank, stored * sum(sizes), flush=True
            )
            barrier.wait()
            if manager:
                manager.complete_load(keys, ctx)
                manager.on_request_finished(ctx)
                drain_scheduler()
            # All metadata channels must stay open through the finish replies.
            barrier.wait()

    try:
        if peer and peer[0]:
            peer_fetch(*peer)
            return
        put, get = ReqContext("store"), ReqContext("reload")
        store = DirectSpec(keys, put.req_id)
        if manager:
            manager.on_new_request(put)
            store = manager.prepare_store(
                keys, put, trigger=StoreTrigger.ON_COMPUTE
            ).store_spec
            # vLLM can retire a completed prompt before its last transfer acks.
            manager.on_request_finished(put)
            drain_scheduler()
        torch.cuda.synchronize()
        barrier.wait()
        if not worker.submit_store(1, ptrs(src_rows), store):
            raise RuntimeError("Store refused")
        expect_success(1, stored)
        if after_store is not None:
            after_store(rank, config.extra_config, keys)
        barrier.wait()
        load = DirectSpec(keys, get.req_id)
        if manager:
            manager.complete_store(
                keys, put, trigger=StoreTrigger.ON_COMPUTE, success=True
            )
            drain_scheduler()
            manager.on_new_request(get)
            if any(manager.lookup(key, get) == LookupResult.MISS for key in keys):
                raise RuntimeError("Completed store missing after scheduler went idle")
            deadline = time.monotonic() + 30
            while True:
                manager.on_schedule_end(ScheduleEndContext([], []))
                states = [manager.lookup(key, get) for key in keys]
                if all(state == LookupResult.HIT for state in states):
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"No TP quorum: {states}, inventory={manager._local_ready}"
                    )
                time.sleep(0.001)
            if not peer:
                load = manager.prepare_load(keys, get)
            print(
                "DIRECT_QUORUM",
                len(load.keys),
                "confirmed owners",
                flush=True,
            )
        if peer:
            if manager:
                manager.on_request_finished(get)
                drain_scheduler()
                print("DIRECT_SOURCE_READY", flush=True)
                deadline = time.monotonic() + 240
                # The inventory withdraws a key at the first eviction. Keep the
                # source alive until the final shard has released its copy.
                while (
                    any(manager._client.owners.get(k) for k in keys)
                    if sharded
                    else bool(manager._local_ready.intersection(keys))
                ):
                    manager.on_schedule_end(ScheduleEndContext([], []))
                    if time.monotonic() > deadline:
                        raise TimeoutError("Waiting for target evict-on-fetch")
                    time.sleep(0.01)
            barrier.wait()
            return
        barrier.wait()
        if not worker.submit_load(2, load, ptrs(dst_rows)):
            raise RuntimeError("Load refused")
        expect_success(2, stored)
        torch.cuda.synchronize()
        for i, layer in enumerate(layers):
            if not matches(layer, 0, count):
                raise RuntimeError(f"TP{rank} layer {i} failed byte check")
        # A repeated key must route to its original owner.
        one = DirectSpec(keys[1:2], put.req_id)
        if not worker.submit_store(3, ptrs(src_rows[1:2]), one):
            raise RuntimeError("Duplicate store refused")
        expect_success(3, local_count(one.keys))
        # One concurrent single-key load per owner. Change destinations
        # again to expose stale maps from the earlier full restore.
        slots = {i: dst_rows[(i + 1) % count] for i in range(tp)}
        first = 4
        job_ids = set(range(first, first + tp))
        layers[0][count + 1 :].zero_()
        torch.cuda.synchronize()
        barrier.wait()
        for i, slot in slots.items():
            sub = DirectSpec((keys[i],), get.req_id)
            if not worker.submit_load(first + i, sub, ptrs([slot])):
                raise RuntimeError("Concurrent load refused")
        worker.wait(job_ids)
        finished = worker.get_finished()
        results = {r.job_id: r for r in finished}
        if len(finished) != len(job_ids) or set(results) != job_ids:
            raise RuntimeError("Missing or duplicate concurrent result")
        for i, slot in slots.items():
            result = results[first + i]
            if (
                not result.success
                or result.transfer_size != sum(sizes) * local_count((keys[i],))
                or not torch.equal(layers[0][src_rows[i]], layers[0][slot])
            ):
                raise RuntimeError(f"Bad concurrent single-owner load {result}")
        # A post-query eviction on one owner must fail the load on every rank.
        missing = DirectSpec((test_key(count + 3),), get.req_id)
        miss_id = first + tp
        if not worker.submit_load(miss_id, missing, ptrs([dst_rows[0]])):
            raise RuntimeError("Missing-key test refused")
        worker.wait({miss_id})
        [result] = worker.get_finished()
        if (
            result.job_id != miss_id
            or result.success
            or result.transfer_size not in (0, None)
        ):
            raise RuntimeError(f"Missing owner did not fail closed {result}")
        print("DIRECT_MISSING_OWNER_VERIFIED", rank, flush=True)
        print("DIRECT_BYTES_VERIFIED", rank, len(keys) * sum(sizes), flush=True)
        barrier.wait()
        if manager:
            manager.complete_load(keys, get)
            manager.on_request_finished(get)
    finally:
        if manager:
            manager.shutdown()
        worker.shutdown()


def main(*, after_store=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kv-transfer-config", type=json.loads, required=True)
    role = parser.add_mutually_exclusive_group()
    role.add_argument("--smoke-source", action="store_true")
    role.add_argument("--smoke-from")
    args = parser.parse_args()
    cfg = args.kv_transfer_config
    context = multiprocessing.get_context("spawn")
    tp = launched_size()
    barrier = context.Barrier(tp, timeout=300)
    peers = [None] * tp
    if args.smoke_from is not None:
        if not args.smoke_from.startswith("tcp://"):
            parser.error("Expected a source tcp://HOST:PORT")
        channels = [context.Pipe(duplex=False) for _ in range(tp - 1)]
        peers = [(args.smoke_from, [tx for _, tx in channels])]
        peers.extend((args.smoke_from, rx) for rx, _ in channels)
    elif args.smoke_source:
        peers = [(None, None)] * tp
    workers = [
        context.Process(target=exercise, args=(r, barrier, cfg, after_store, peers[r]))
        for r in range(tp)
    ]
    for worker in workers:
        worker.start()
    try:
        while any(worker.is_alive() for worker in workers):
            if any(worker.exitcode not in (0, None) for worker in workers):
                raise RuntimeError("Direct GPU smoke failed")
            time.sleep(0.2)
        for worker in workers:
            worker.join()
            if worker.exitcode != 0:
                raise RuntimeError(f"GPU smoke worker exited {worker.exitcode}")
    finally:
        barrier.abort()
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
    print("DIRECT_SMOKE_PASS", flush=True)


if __name__ == "__main__":
    main()
