# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional LRU refresh for GPU-resident prefixes that bypass Guard."""

from vllm.v1.kv_offload.base import make_offload_key


def arrival_prefix(ctx, state, manager):
    """Touch only a contiguous published prompt prefix before scheduling."""
    if (
        not manager._inventory_gate
        or manager._initial_inventory
        or not state.read_local
    ):
        return ()
    if state.hint_id or state.load_failed or state.known:
        return ()
    scheduler = getattr(ctx, "_scheduler", None)
    if scheduler is None or not scheduler._offloading_enabled:
        return ()
    if not scheduler.access_mode.can_read:
        return ()
    status = scheduler._req_status.get(ctx.req_id)
    if not status or status.req_context is not ctx:
        return ()
    req, cfg = status.req, status.config
    if status.finished_signaled or status.load_failed or req.is_finished():
        return ()
    if req.resumable or req.skip_reading_external_kv:
        return ()
    if len(cfg.kv_group_configs) != 1 or cfg.num_hash_lookahead_tokens not in (0, 1):
        return ()
    group = cfg.kv_group_configs[0]
    stride = group.hashes_per_chunk
    if group.requires_cow_source or group.sliding_window_size_in_chunks is not None:
        return ()
    if stride <= 0 or stride * cfg.tokens_per_hash != group.tokens_per_chunk:
        return ()
    if group.tokens_per_chunk != group.tokens_per_block:
        return ()
    limit = req.num_prompt_tokens
    if status.max_load_tokens is not None:
        limit = min(limit, status.max_load_tokens)
    # MTP hashes a page with the next token. Keep that token inside the
    # allowed prompt prefix even when the request already has more hashes.
    limit -= cfg.num_hash_lookahead_tokens
    pages = min(limit // group.tokens_per_chunk, len(req.block_hashes) // stride)
    if not manager._arrival_min_blocks <= pages <= manager._max_keys:
        return ()
    prefix = []
    for i in range(stride - 1, pages * stride, stride):
        key = make_offload_key(req.block_hashes[i], group.group_idx)
        if key not in manager._local_ready:
            break
        prefix.append(key)
    return prefix if len(prefix) >= manager._arrival_min_blocks else ()


def completed_prefix(ctx, max_keys):
    positions = ctx._offload_key_positions
    if not positions or len(positions) > max_keys:
        return ()
    computed, inflight = ctx.num_computed_tokens, ctx.num_in_flight_tokens
    prompt, total = ctx.num_prompt_tokens, ctx.num_tokens
    if any(type(n) is not int or n < 0 for n in (computed, inflight, prompt, total)):
        return ()
    limit = min(computed - inflight, max(prompt, total - 1))
    prefix = [k for k, end in positions.items() if 0 < end <= limit]
    return tuple(sorted(prefix, key=positions.__getitem__))
