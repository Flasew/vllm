# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate the local TP group and map OffloadKeys to Guard owners."""

import os

import regex as re

GIB = 1 << 30
MAX_HOST_GIB = 640
PACKED_BLOCK_TOKENS = 64
INSTANCE_MODE = "DIRECT_INSTANCE_HOST" in os.environ
DIRECT_TRANSPORT = dict(
    UCX_TLS="rc,cuda_copy",
    UCX_MAX_RMA_RAILS="1",
    NIXL_UCX_SGL_ENABLE="1",
    KVCR_NVTX_LEVEL="off",
)


def rank_ports(extra):
    # Older single-endpoint launchers used a reserved port range as a mode flag.
    return extra.get("direct_rank_ports", "direct_private_base" in extra)


def size(value):
    if type(value) is str and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 1 <= value <= 256:
        raise ValueError("Local TP size must fit one-byte mesh and key identifiers")
    return value


def launched_size():
    return size(os.getenv("DIRECT_TP_SIZE"))


def rank_devices(tp):
    devices = tuple(s.strip() for s in os.getenv("DIRECT_RANK_DEVICES", "").split(","))
    valid = re.compile(r"[A-Za-z0-9_.-]+:[1-9][0-9]*").fullmatch
    if len(devices) != size(tp) or not all(map(valid, devices)):
        raise ValueError(
            f"Set DIRECT_RANK_DEVICES to {tp} NIC:port entries in GPU order"
        )
    return devices


def from_config(parallel):
    tp = size(parallel.tp_size)
    if not (
        parallel.world_size == parallel.local_world_size == tp == launched_size()
        and parallel.rank in range(tp)
    ):
        raise ValueError("Direct requires one local TP group matching DIRECT_TP_SIZE")
    return tp


def router_hash(key: bytes) -> int:
    """The group ID occupies the last four bytes of a vLLM OffloadKey."""
    return int.from_bytes(key[-12:-4], "big")


def owner(key: bytes, tp=None) -> int:
    if not isinstance(key, bytes) or len(key) < 5:
        raise ValueError("Expected a block hash and a four-byte group ID")
    width = launched_size() if tp is None else tp
    if not INSTANCE_MODE:
        return key[0] % width
    # The router uses the low 64 hash bits preceding the four-byte group ID.
    if width & (width - 1) == 0:
        return key[-5] & (width - 1)
    return router_hash(key) % width


def stripes(mapping, limit, tp):
    """One GPU exchange per slice across all owners, including empty owners."""
    groups = [[] for _ in range(tp)]
    for key in mapping:
        groups[owner(key, tp)].append(key)
    for offset in range(0, max(map(len, groups)), limit):
        yield {
            k: mapping[k] for group in groups for k in group[offset : offset + limit]
        }
