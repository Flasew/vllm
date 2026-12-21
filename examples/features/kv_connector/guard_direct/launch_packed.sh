#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Benchmark only. The synthetic MTP setting deliberately changes generation.
set -euo pipefail
if [[ $# -ne 1 || ! -f "$1/config.json" ]]; then
  printf '%s\n' 'Usage: bash launch_packed.sh /path/to/verified/GLM-5.3-NVFP4' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
# DIRECT_POOL_GIB is the total across all local shards.
: "${DIRECT_TP_SIZE:?set TP equal to the number of local GPU workers}"
: "${DIRECT_RANK_DEVICES:?set one NIC:port per TP rank, comma separated}"
: "${DIRECT_POOL_GIB:?set the total host cache budget in GiB}"
export DIRECT_MLA_SINGLE=1 DIRECT_MLA_FANOUT=nixl DIRECT_BATCH_LOOKUP=1
export DIRECT_ASYNC_NIXL=1 DIRECT_DRAIN_BEFORE_LOOKUP=1
export DIRECT_MLA_PREFETCH=0 DIRECT_SAFE_STORE_SKIP=0
export DIRECT_SKIP_READY=1 DIRECT_RANK_NICS=1 VLLM_KV_CACHE_LAYOUT=BLHNC
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1
export VLLM_USE_RUST_FRONTEND=0 VLLM_ENGINE_READY_TIMEOUT_S=5400 OMP_NUM_THREADS=1
export VLLM_SERVER_DEV_MODE=1
exec python3 "$here/run.py" -- python3 -m vllm.entrypoints.openai.api_server \
  --model "$1" --served-model-name RadixArk/GLM-5.3-NVFP4 --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size "$DIRECT_TP_SIZE" --distributed-executor-backend mp --trust-remote-code \
  --dtype bfloat16 --kv-cache-dtype fp8_ds_mla --block-size 64 \
  --max-model-len 1048576 --max-num-seqs 4 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.97 --enable-prefix-caching --disable-hybrid-kv-cache-manager \
  --kv-cache-metrics --enable-prompt-tokens-details --reasoning-parser glm45 \
  --enable-auto-tool-choice --tool-call-parser glm47 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":5,"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.61}'
