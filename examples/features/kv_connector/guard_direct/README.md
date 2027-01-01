<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Serve with KVCR Guard

The Direct Guard connector moves KV pages between GPU memory and KVCR's
host cache through NIXL. It uses vLLM's `OffloadingConnector` and
`OffloadingSpec` with the vLLM CPU primary disabled. A replica advertises
one address to the router. Each tensor parallel (TP) worker leases one
shard of the host cache.

## Install

Use the same `Flasew/vllm` checkout of `guard-direct/clean-300` on every
host. This connector targets [vLLM main at 3a5cc38](https://github.com/vllm-project/vllm/commit/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373)
and uses its batched offloading API. The pinned KVCR includes
[rank routing](https://github.com/ai-dynamo/kvcr/pull/300). Each worker
supplies its rank and TP group size when attaching to Guard. This setup
uses KVCR main without the standalone hint broadcast in [#291](https://github.com/ai-dynamo/kvcr/pull/291).

From the vLLM repository root, build the branch and install KVCR in the
same environment. Start a fresh Guard pool when upgrading.

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --torch-backend=auto -e . 'nixl==1.5.2' \
  'kvcr @ git+https://github.com/ai-dynamo/kvcr.git@379c290f4d56b0c92a1da85def906248093d4712'
```

The launcher requires CUDA, UCX, libatomic, `msgspec>=0.21,<1` and
pyzmq 25 through 27. Check host RAM, shared memory, locked memory and GPU
capacity. Use a trusted network for KVCR control ports.

The launcher requests UCX on-demand paging for host memory. On supported
NICs this avoids pinning the entire Guard pool at startup. The first
remote access can incur page faults. UCX can fall back to ordinary
registration when the transport lacks support.

## Choose a layout

Use one local TP group, one full-attention KV group, one block per chunk,
and DP, PP, PCP and DCP of 1. HiSparse host pools are unsupported.
All peers need the same model revision, TP
width, rank order, cache format, page geometry, hash function and hash seed.
Use the same ordered piece labels and byte sizes on every peer. Each
writer must publish all local pieces of a block together. Ordinary
`query()` can report a hit on a partial block, so do not share Guard
pools with writers that publish subsets.

Check the NIC order with `nvidia-smi topo -m` and `ibdev2netdev`. Replace
these example devices with one NIC and port per GPU in local rank order.

```bash
export DIRECT_INSTANCE_HOST="${POD_IP:-127.0.0.1}"
export DIRECT_TP_SIZE=4
export DIRECT_RANK_DEVICES=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1
export VLLM_KV_CACHE_LAYOUT=BLHNC
example=examples/features/kv_connector/guard_direct
```

Choose **one** placement mode below and use it on every peer. The connector
decides which ranks store each page. KVCR routes messages by rank and cannot
detect a placement mismatch between peers.

- **Replicated MLA** requires byte-identical packed pages on every rank.
  One rank stores each 64-token page and fans it out to the other GPUs
  over NIXL on restore. The owner is the low 64 bits of the block hash
  modulo TP width, excluding the cache group ID.

  ```bash
  export DIRECT_MLA_SINGLE=1 DIRECT_RANK_LOCAL=0
  ```

- **Rank-local KV** keeps each rank's distinct slice under the same
  logical key. A hit requires every slice. Set `DIRECT_BLOCK_TOKENS` to
  the actual cache block size. This example uses 128 tokens.

  ```bash
  export DIRECT_MLA_SINGLE=0 DIRECT_RANK_LOCAL=1 DIRECT_BLOCK_TOKENS=128
  ```

Loopback works for a local check. For multiple hosts, set
`DIRECT_INSTANCE_HOST` to each host's reachable IPv4 address and use the
same `PYTHONHASHSEED` before starting Python. Advertise only the base
port (`DIRECT_INSTANCE_PORT`, default 17771). Allow peer traffic on
base through base + TP − 1. Omitting the host selects isolated
replicated mode with one loopback port per rank and first-byte ownership.
In this isolated mode the connector ignores router hints. At TP1 there is
no peer redistribution.

## Verify and serve

Run the CPU checks with KVCR installed.

```bash
python -m pytest -q tests/v1/kv_connector/unit/test_kvcr_direct.py
```

Set `DIRECT_POOL_GIB` to the **total host cache budget** in whole GiB
(1 through 640). At TP4, 64 GiB gives each worker 16 GiB. A full shard
cannot borrow another shard's free space. Leave additional RAM for
journals, alignment and vLLM. Start a compatible checkpoint with

```bash
export DIRECT_POOL_GIB=64
bash "$example/launch_packed.sh" /path/to/checkpoint
```

Append any checkpoint-specific options, such as `--kv-cache-dtype fp8_ds_mla`
for a compatible MLA model. The wrapper binds the server to loopback and
generates `--kv-transfer-config`. To provide your own vLLM command use
`python "$example/run.py" -- vllm serve ...` with the same layout and TP
settings. Set `DIRECT_ASYNC_NIXL=1` to allow asynchronous replicated
fanout. Loads still depend on completion across all required ranks.

### GLM-5.3 on one GB200 host

The [TP4 Kubernetes example](glm53-direct.yaml) uses the connector-only
`guard-direct/clean-300` branch and its KVCR pin. Supply your image, checkpoint
PVC and site-specific RDMA interfaces. The wrapper starts one Guard
service, one vLLM replica and four local workers. It sets 64-token blocks
and uses NIXL to redistribute replicated MLA pages. The 640 GiB pool is
the total for the replica. The example uses real MTP acceptance.

For the historical AgentX performance test only, replace the YAML value
of `--speculative-config` with the following single string. Simulated
acceptance changes generation and cannot measure output quality.

```json
{"method":"mtp","num_speculative_tokens":5,"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.61}
```

After replacing the placeholders, start the pod from the vLLM root.

```bash
kubectl apply -f "$example/glm53-direct.yaml"
kubectl port-forward pod/glm53-direct 8000:8000
```

This example runs the standalone vLLM API server. A Dynamo frontend,
router discovery and hint delivery need their own deployment configuration.

## Router hints and residency

Set `DIRECT_INSTANCE_HOST` on both replicas. Attach `kv.fetch` or
`kv.evict_on_fetch` to the request through a frontend that passes
`kv_hints` to vLLM. The standard OpenAI completion endpoint does not
expose this argument. Supply the source replica's advertised base address.
The connector distributes the hint to the workers. KVCR routes each
worker's transfer to the matching rank on the source replica.

Standalone hints sent to rank 0 reach that rank only. This applies to
`kv.prefetch`, `kv.move`, `kv.invalidate` and `kv.no_retain`. The pinned
KVCR revision does not broadcast these hints to the other workers.

Allow remote CPU reads in `kv_transfer_params["kv_load_tiers"]`. An empty
list disables external reads. A remote-only filter skips a local hit
even when a peer also has the page.

Each worker calls `query` with the request ID for peer lookups and
`None` for local-only lookups. For a remote block, `probe` checks the
required pieces while the scheduler continues serving other requests.
Once all required ranks confirm, vLLM commits the read plan and `deliver`
copies peer data directly into GPU pages. The plan does not pin the data.
Keep the launcher's default asynchronous loads (`sync_load_budget_bytes=0`)
so vLLM can recompute if the peer evicts a page before delivery.

While an unhinted request waits for an execution slot, the scheduler
rechecks local hits in the second half of their freshness window. Only
a fresh reply from the required workers can renew a hit. These checks
run after foreground work, with up to one batch of keys per step, eight
checks outstanding across all requests and 64 checks per request.

When a local hit expires while a request waits for an execution slot,
the scheduler rechecks it on demand up to eight times. This also applies
to hinted requests that hit entirely in local memory. Late replies and
batches with expired peer confirmations get one retry. After that, vLLM
recomputes the missing prefix.

When vLLM offers an entire prefix for storage after a hit, the connector
writes only the GPU pages it did not just restore from Guard. Newly computed
pages, including those recomputed after a failed load, still go to Guard.

### Host recency updates

GPU hits can bypass Guard and leave a hot prefix vulnerable to eviction.
The default is `arrival`. Set `--lru-refresh` to `off`, `arrival`, `finish` or
`both`. This controls eviction order only. It never pins pages, authorizes
loads or disables the independent lookup freshness checks.

```bash
bash "$example/launch_packed.sh" /path/to/checkpoint --lru-refresh both
python "$example/run.py" --lru-refresh arrival -- vllm serve /path/to/checkpoint ...
```

For the shell wrapper, put the flag immediately after the checkpoint.
An explicit mode overrides both variables below and uses the default
threshold for arrival. Omit the flag to use environment settings.

- `DIRECT_REFRESH_ON_FINISH=1` refreshes committed keys still resident
  when a request ends. This extra pass is off by default.
- `DIRECT_REFRESH_ON_ARRIVAL_MIN_BLOCKS` controls the minimum contiguous
  resident prefix. The launcher defaults to 65,536 tokens rounded up to
  whole blocks (1,024 blocks of 64 or 512 of 128). Set it to 0 to disable.
  Only unhinted, non-resumable requests eligible for local reads qualify.
  With one-token hash lookahead, the following token must also be inside
  the allowed prompt prefix for a block to count.

## Restart workers without dropping the pool

The worker registers GPU pages for its lifetime. Sleep mode and releasing
KV memory in place are unsupported. Restart the workers to free GPU memory.

A connector cache reset returns `False`. Guard cannot atomically clear every
shard through this API. After changing weights, restart with a fresh pool and
a new model revision before serving traffic.

By default the launcher stops Guard with the workers. For warm recovery,
set `DIRECT_GUARD_DIR` to an absolute private tmpfs directory,
`DIRECT_MODEL_REVISION` to the immutable checkpoint ID and
`DIRECT_PAGE_BYTES` to the measured packed page size. Use the same
environment and model command in two separately supervised processes.

```bash
python "$example/run.py" --guard-service -- "${vllm_command[@]}"
# In the worker process, after the service socket is ready
python "$example/run.py" -- "${vllm_command[@]}"
```

After worker loss, restart only the worker command. In-flight requests are
lost. The connector rediscovers cached blocks without announcing them as
new stores. If that fails, vLLM queries the workers directly. The router
may miss available blocks or see repeated removals until the next successful restart.

Service loss requires a cold restart. Start with empty pools when changing
the model, layout or code. The launcher hashes the installed service,
connector and launcher sources to reject incompatible restarts.

Adapted from the [original Direct adapter](https://github.com/hxieustc/vllm/tree/239b61aae8ab62114a8543891c769ca6f0d664e0/vllm/distributed/kv_transfer/kv_connector/v1/kvcr/guard_direct).
