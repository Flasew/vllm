# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the direct KVCR adapter and its sharded Guard endpoint."""

import importlib.util
from functools import partial
from unittest.mock import Mock

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct import (
    jobs,
    layout,
    placement,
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


HASHES = (2, 0, 6, 3)
KEYS = tuple(make_offload_key(n.to_bytes(8, "big"), 0) for n in HASHES)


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
