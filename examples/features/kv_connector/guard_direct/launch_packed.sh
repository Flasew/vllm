#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
if [[ $# -lt 1 || ! -f "$1/config.json" ]]; then
  printf '%s\n' 'Usage: bash launch_packed.sh /local/checkpoint [--lru-refresh off|arrival|finish|both] [vLLM server options]' >&2
  exit 2
fi
: "${DIRECT_INSTANCE_HOST:?set an address reachable by all peers}"
: "${DIRECT_TP_SIZE:?set the local tensor parallel width}"
: "${DIRECT_RANK_DEVICES:?set one NIC:port per rank, comma separated}"
: "${DIRECT_POOL_GIB:?set the total host cache budget in GiB}"
here=$(cd -- "$(dirname -- "$0")" && pwd)
model=$1
shift
launcher=()
case ${1:-} in
  --lru-refresh)
    launcher=("$1" "${2:?missing --lru-refresh mode}")
    shift 2 ;;
  --lru-refresh=*)
    launcher=("$1")
    shift ;;
esac
export VLLM_KV_CACHE_LAYOUT=BLHNC DIRECT_RANK_NICS=1
if [[ ${DIRECT_RANK_LOCAL:-0} == 1 ]]; then
  : "${DIRECT_BLOCK_TOKENS:?set the page size in tokens}"
  export DIRECT_MLA_SINGLE="${DIRECT_MLA_SINGLE:-0}"
  block=$DIRECT_BLOCK_TOKENS
else
  export DIRECT_MLA_SINGLE="${DIRECT_MLA_SINGLE:-1}"
  export DIRECT_MLA_FANOUT="${DIRECT_MLA_FANOUT:-nixl}"
  block=64
fi
exec python "$here/run.py" "${launcher[@]}" -- vllm serve "$model" \
  --host 127.0.0.1 --tensor-parallel-size "$DIRECT_TP_SIZE" \
  --distributed-executor-backend mp --enable-prefix-caching \
  --disable-hybrid-kv-cache-manager --block-size "$block" "$@"
