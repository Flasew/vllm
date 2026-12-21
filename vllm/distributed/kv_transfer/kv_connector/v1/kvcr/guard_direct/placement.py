# SPDX-License-Identifier: Apache-2.0
"""Validate the local TP group and map OffloadKeys to Guard owners."""

import os
import re

# These are limits of the validated packed adapter, independent of TP width.
GIB = 1 << 30
MAX_HOST_GIB = 640
PACKED_BLOCK_TOKENS = 64


def size(value):
    if type(value) is str and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 1 <= value <= 256:
        raise ValueError("Local TP size must fit one-byte mesh and key identifiers")
    return value


def launched_size():
    return size(os.environ.get("DIRECT_TP_SIZE"))


def rank_devices(tp):
    """Require a deliberate map, including repeated entries for shared NICs."""
    entries = os.environ.get("DIRECT_RANK_DEVICES", "").split(",")
    devices = tuple(entry.strip() for entry in entries)
    if len(devices) != size(tp) or not all(
        re.fullmatch(r"[A-Za-z0-9_.-]+:[1-9][0-9]*", entry) for entry in devices
    ):
        raise ValueError(
            f"Set DIRECT_RANK_DEVICES to {tp} NIC:port entries in GPU order"
        )
    return devices


def from_config(parallel):
    tp = size(parallel.tp_size)
    if (
        parallel.world_size != tp
        or parallel.local_world_size != tp
        or parallel.rank not in range(tp)
        or tp != launched_size()
    ):
        raise ValueError(
            "Direct requires one complete local TP group matching DIRECT_TP_SIZE"
        )
    return tp


# The launcher pins layout for the process lifetime and binds it to the
# recovery digest. Never re-read the environment while moving a batch.
INSTANCE_MODE = "DIRECT_INSTANCE_HOST" in os.environ


def owner(key: bytes, tp=None) -> int:
    # OffloadKey is a block hash followed by a four-byte cache group ID.
    if not isinstance(key, bytes) or len(key) < 5:
        raise ValueError("Expected a block hash and a four-byte group ID")
    width = launched_size() if tp is None else tp
    if not INSTANCE_MODE:
        return key[0] % width
    # Route using the exact uint64 the router sees, before the group ID.
    # Power-of-two widths up to 256 only need the least significant byte.
    if width & (width - 1) == 0:
        return key[-5] & (width - 1)
    return int.from_bytes(key[-12:-4], "big") % width


def stripes(mapping, limit, tp):
    """Match one native batch per owner to one GPU exchange, including empty owners."""
    groups = [[] for _ in range(tp)]
    for key in mapping:
        groups[owner(key, tp)].append(key)
    for offset in range(0, max(map(len, groups)), limit):
        yield {
            key: mapping[key]
            for group in groups
            for key in group[offset : offset + limit]
        }
