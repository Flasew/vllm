# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional LRU refresh for GPU-resident prefixes that bypass Guard."""

from vllm.v1.kv_offload.base import make_offload_key


def arrival_prefix(req, cfg, local_ready, min_blocks, max_keys):
    """Touch only a contiguous published prompt prefix before scheduling."""
    if req.is_finished() or req.resumable or req.skip_reading_external_kv:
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
    cap = (req.kv_transfer_params or {}).get("max_load_tokens")
    if type(cap) is int and cap >= 0:
        limit = min(limit, cap)
    # MTP hashes a page with the next token. Keep that token inside the
    # allowed prompt prefix even when the request already has more hashes.
    limit -= cfg.num_hash_lookahead_tokens
    pages = min(limit // group.tokens_per_chunk, len(req.block_hashes) // stride)
    if not min_blocks <= pages <= max_keys:
        return ()
    prefix = []
    for i in range(stride - 1, pages * stride, stride):
        key = make_offload_key(req.block_hashes[i], group.group_idx)
        if key not in local_ready:
            break
        prefix.append(key)
    return prefix if len(prefix) >= min_blocks else ()


def completed_prefix(ctx, keys_by_end):
    computed, inflight = ctx.num_computed_tokens, ctx.num_in_flight_tokens
    prompt, total = ctx.num_prompt_tokens, ctx.num_tokens
    if any(type(n) is not int or n < 0 for n in (computed, inflight, prompt, total)):
        return ()
    limit = min(computed - inflight, max(prompt, total - 1))
    return tuple(keys_by_end[end] for end in sorted(keys_by_end) if 0 < end <= limit)
