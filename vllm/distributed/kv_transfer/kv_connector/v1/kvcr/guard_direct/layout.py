# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from hxieustc/vllm guard_direct/layout.py for vLLM DevicePointers.
"""Validate vLLM device pointers, register live GPU pages and fence native writes."""

import ctypes
import json
import os
import time
from pathlib import Path

import numpy as np

from .placement import PACKED_BLOCK_TOKENS, from_config


def validate_page_span(config, *, required=False):
    block = config.extra_config.get("router_hint_block_size")
    if block is None and not required:
        return None
    unit = config.cache.tokens_per_hash
    if (
        type(block) is not int
        or block <= 0
        or type(unit) is not int
        or unit <= 0
        or block % unit
        or config.cache.blocks_per_chunk != 1
        or len(config.groups) != 1
        or config.groups[0].tokens_per_block != block
        or (
            not config.extra_config.get("direct_rank_local")
            and block != PACKED_BLOCK_TOKENS
        )
    ):
        raise ValueError(
            "Direct requires one aligned KV group matching router_hint_block_size"
        )
    return block


class BlockPositions:
    """Only unambiguous, complete vLLM pages may be supplied by a peer."""

    def __init__(self, block_size, limit):
        self.block_size, self.limit = block_size, limit
        self.ends, self.keys = {}, {}

    def observe(self, key, end):
        if type(end) is not int or end <= 0 or end % self.block_size:
            end = None
        old = self.ends.get(key)
        if old is not None and old != end:
            self.keys[old] = None
            end = None
        if end is not None:
            if end not in self.keys and len(self.keys) >= self.limit:
                raise BufferError("direct position bound exceeded")
            if self.keys.setdefault(end, key) != key:
                self.keys[end] = None
        self.ends[key] = end

    def allows(self, key):
        return self.keys.get(self.ends.get(key)) == key

    def release(self, key):
        self.ends.pop(key, None)


class PackedLayout:
    def __init__(self, config, caches):
        self.tp_size = from_config(config.parallel)
        if config.cache.blocks_per_chunk != 1 or len(config.groups) != 1:
            raise ValueError(
                "Expected one full-attention group with one block per chunk"
            )
        if len(caches.group_data_refs) != 1 or not caches.group_data_refs[0]:
            raise ValueError("Unexpected group references")
        single = getattr(config, "extra_config", {}).get("direct_mla_single", False)
        if single and (
            len(caches.tensors) != 1
            or len(caches.group_data_refs[0]) != 1
            or caches.group_data_refs[0][0].tensor_idx != 0
        ):
            raise ValueError("Single-copy Guard requires one packed tensor")
        self.caches = caches
        self.group_suffix = config.groups[0].group_id.to_bytes(4, "big")
        first = caches.tensors[0].tensor
        self.device_index, self.count = first.device.index, first.shape[0]
        self.regions = []
        for i, ref in enumerate(caches.group_data_refs[0]):
            tensor = caches.tensors[ref.tensor_idx].tensor
            size = int(ref.page_size_bytes)
            if (
                tensor.device.type != "cuda"
                or tensor.device.index != self.device_index
                or tensor.element_size() != 1
                or len(tensor.shape) != 2
                or int(tensor.shape[0]) != self.count
                or not 0 < size <= int(tensor.shape[1])
                or tensor.stride(0) < size
                or tensor.stride(1) != 1
                # vLLM can attach an optional canonical map even when
                # canonical_layout=False. We always copy each local page.
                or (
                    ref.mapping is not None
                    and ref.mapping.local_page_size_bytes != size
                )
            ):
                raise ValueError("Unsupported cache geometry or canonical mapping")
            if single and (
                ref.mapping is not None
                or size != int(tensor.shape[1])
                or size != tensor.stride(0)
                or size % 8
                or tensor.data_ptr() % 8
            ):
                raise ValueError("Single-copy Guard requires a full packed page")
            self.regions.append(
                dict(
                    mem_type="VRAM",
                    device_Id=self.device_index,
                    addr=tensor.data_ptr(),
                    stride=int(tensor.stride(0)),
                    size=size,
                    count=self.count,
                    label=f"p{i}",
                )
            )
        self.labels = tuple(r["label"] for r in self.regions)
        self.pool_layouts = [(r["label"], r["size"]) for r in self.regions]
        self.page_bytes = sum(r["size"] for r in self.regions)
        if self.page_bytes > config.worker_kv_bytes_per_block:
            raise ValueError("Payload exceeds worker KV allocation")
        self.addresses = np.asarray([r["addr"] for r in self.regions], dtype=np.uint64)
        self.strides = np.asarray([r["stride"] for r in self.regions], dtype=np.uint64)
        self.sizes = np.asarray([r["size"] for r in self.regions], dtype=np.uint64)

    def wait_for_guard(self, config):
        # Size one Guard pool per tensor from the actual padded/packed geometry.
        # The supervisor starts the service only after all geometries agree.
        rank = config.parallel.rank
        root = Path(os.environ["DIRECT_RUN_DIR"])
        path = root / f"regions-{rank}.json"
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(self.pool_layouts))
        temporary.replace(path)
        deadline = time.monotonic() + 900
        while not (root / "guard-ready").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Guard service did not bind after layout handoff")
            time.sleep(0.1)

    def map_indices(self, keys, gpu_spec):
        keys = tuple(bytes(k) for k in keys)
        count = len(keys)
        if (
            not count
            or len(set(keys)) != count
            or any(len(k) < 5 or not k.endswith(self.group_suffix) for k in keys)
        ):
            raise ValueError("Unexpected or duplicate key")
        if gpu_spec.group_block_counts != (
            count,
        ) or gpu_spec.group_data_ref_counts != (len(self.regions),):
            raise ValueError("GPU page count does not match descriptors")
        # vLLM flattens pointers in [reference, block] order. Check every
        # pointer, including aliases and row strides, before indexing NIXL.
        ptrs = gpu_spec.ptrs.reshape(len(self.regions), count)
        sizes = gpu_spec.sizes.reshape(ptrs.shape)
        ids = (ptrs[0] - self.addresses[0]) // self.strides[0]
        if np.any(ids == 0) or np.any(ids >= self.count):
            raise ValueError("GPU block is null or outside the registered tensor")
        if not np.all(sizes == self.sizes[:, None]):
            raise ValueError("Unexpected page length")
        if not np.array_equal(
            ptrs, self.addresses[:, None] + self.strides[:, None] * ids
        ):
            raise ValueError("GPU pointers span different blocks within a key")
        return dict(zip(keys, ids.tolist(), strict=True))


class GPUVisibility:
    """Enforce write visibility for the GPU owner after native DMA completes."""

    # cuda.h CU_DEVICE_ATTRIBUTE_* and CU_FLUSH_GPU_DIRECT_RDMA_WRITES_*.
    _ORDERING = 118
    _FLUSH_OPTIONS = 117
    _HOST_FLUSH = 1
    _TO_OWNER = 100

    def __init__(self, ordering, options, flush):
        self._needs_flush = ordering < self._TO_OWNER
        self._flush = flush
        if self._needs_flush and not options & self._HOST_FLUSH:
            raise RuntimeError("GPU cannot prove owner visibility for GPUDirect writes")

    @classmethod
    def for_device(cls, ordinal):
        library = ctypes.CDLL("libcuda.so.1")
        get = library.cuDeviceGetAttribute
        get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]

        def attribute(number):
            value = ctypes.c_int()
            code = get(ctypes.byref(value), number, int(ordinal))
            if code:
                raise RuntimeError(f"cuDeviceGetAttribute({number}) failed: {code}")
            return value.value

        def flush():
            code = library.cuFlushGPUDirectRDMAWrites(0, cls._TO_OWNER)  # CURRENT_CTX
            if code:
                raise RuntimeError(f"cuFlushGPUDirectRDMAWrites failed: {code}")

        return cls(attribute(cls._ORDERING), attribute(cls._FLUSH_OPTIONS), flush)

    def complete_reads(self):
        if self._needs_flush:
            self._flush()
