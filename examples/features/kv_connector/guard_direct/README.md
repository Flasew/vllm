<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Direct Guard for vLLM

Each serving replica advertises one KVCR control address to the router. Each tensor-parallel worker
leases a Guard shard and registers its local GPU pages with NIXL. Choose
one layout for every replica in a pool. There is no CPU primary.

This branch extends vLLM **0.35.0** through the existing
`OffloadingConnector` and `OffloadingSpec` extension points. The
matching single-endpoint KVCR service
owns peer routing, leases and shard placement. Install it separately
only on hosts using Direct Guard. The connector is derived from the
[original Direct adapter](https://github.com/hxieustc/vllm/tree/239b61aae8ab62114a8543891c769ca6f0d664e0/vllm/distributed/kv_transfer/kv_connector/v1/kvcr/guard_direct).

## Installation

Use the [matching KVCR branch](https://github.com/Flasew/kvcr/tree/guard-direct/single-endpoint).
The worker checks each local block's complete layout before using it,
including after prefetch. For remote reads it asks the peer to confirm
the required pieces before skipping prefill. The adapter uses KVCR's
readiness helpers for these checks and accepts the earlier draft's
client methods during an upgrade. A router hint alone cannot authorize
a remote load.

The manager forwards request hints once. KVCR interprets the actions,
routes them to the appropriate ranks and checks the lifetime of remote
answers. The manager uses the answers to select a contiguous prefix and
vLLM assigns the destination GPU pages. A pending lookup can be retried
without repeating the hint. Independent actions can also go directly to
Guard. Register new actions that use an existing delivery mode in KVCR.

Use matching installations on every node. With a vLLM 0.35.0 build
environment and both compatible source trees, install KVCR and patched vLLM
from the vLLM repository root. Use a dedicated environment.

```bash
uv pip install -e /path/to/kvcr "nixl>=1.5,<1.6"
VLLM_VERSION_OVERRIDE=0.35.0 uv pip install --no-build-isolation -e .
```

The supervisor supplies the complete transfer configuration. For an
existing deployment that builds its own configuration, keep the class
names and use these import paths.

| Field | Value |
| --- | --- |
| `kv_connector` | `KVCRDirectGuardConnector` |
| `kv_connector_module_path` | `vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.connector` |
| `kv_connector_extra_config.spec_name` | `KVCRDirectGuardSpec` |
| `kv_connector_extra_config.spec_module_path` | `vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.spec` |

The launcher hashes the installed KVCR, adapter and launcher sources.
Start with empty pools when migrating from the standalone example.

## Placement and constraints

For **replicated MLA** set `DIRECT_MLA_SINGLE=1`. One rank stores each
complete 64-token block. On restore it reads once and copies to the other GPUs.
With `DIRECT_INSTANCE_HOST` set, the owner is the router's unsigned
64-bit hash modulo TP, excluding the cache group suffix. The legacy per-rank mode uses the first hash byte modulo TP.
All ranks join every exchange, even ranks with zero local hits.
A missing owner fails the logical load.

For **sharded KV** set `DIRECT_RANK_LOCAL=1`, `DIRECT_MLA_SINGLE=0`,
`DIRECT_INSTANCE_HOST` and `DIRECT_BLOCK_TOKENS` equal to the cache block
size (for example 128). Every rank stores its own bytes under the same
vLLM OffloadKey. A request-scoped `kv.fetch` names one source endpoint.
The connector queries all ranks. The service routes each request to the
matching rank, which writes its slice directly to the corresponding GPU.
Only a complete set of local hits or a complete set of confirmed remote
hits from that source can supply a block. A partial result triggers a miss.
Independent prefetch, move and invalidation hints reach all ranks. The
caller supplies the hints. The connector does not choose a remote peer.

Use one local TP group with DP, PP, PCP and DCP of 1, one full-attention KV
group, one block per chunk, and the same model revision, TP width, rank
ordering, page layout and dtypes on all peers. The protocol rejects different
widths and ownership modes. Operators must ensure model and layout identity.
Cross-TP conversion, hybrid groups and multi-host TP are unsupported.
Verify layout and NIC placement before using a new model or host.

Use `DIRECT_POOL_GIB` for the **total host KV budget** in whole GiB
(1 through 640). Each Guard gets an equal share rounded down to the
host page size. For TP4 a 640 GiB total yields 160 GiB per rank. For
TP8 it yields 80 GiB. Journals, mapping alignment, RAM used by vLLM,
and other service overhead require additional host memory. Capacity
cannot move between shards. Check each shard individually. A skewed
hash distribution in replicated mode can fill one early. Changing TP requires a fresh
service and empty pools.

### Request and store handling

All offered rows are submitted. Inventory is polled after both successful
and failed stores.
`DIRECT_ASYNC_NIXL=1` allows eligible replicated MLA fanout to complete
via the asynchronous worker path. Every replica still waits for all required
owner completions. Explicit router hints travel over the metadata channel
before a query. The load carries the confirmed request scope without
resubmitting those hints.

### Host cache recency

GPU prefix hits can bypass Guard reads and writes. Under cache pressure,
the host LRU can evict a prefix that is still hot on GPU. To refresh
recency on completion, set `DIRECT_REFRESH_ON_FINISH=1` or set
`direct_refresh_on_finish` to `true` in the connector extra configuration.
The default is off. Each worker receives its ordered subset of committed
block keys in the existing finish message. KVCR updates recency for keys
still present in the pool. Missing blocks stay absent. The update adds
metadata and LRU work proportional to prefix length.

To refresh long prefixes while requests wait for admission, set
`DIRECT_REFRESH_ON_ARRIVAL_MIN_BLOCKS=512` or set
`direct_refresh_on_arrival_min_blocks` to an integer in the connector extra
configuration. Zero disables this option by default. With 128-token pages,
512 blocks require at least 65,536 consecutive prompt tokens already in
the local Guard inventory. This needs `metadata_inventory_gate=true` (set by
the launcher), a single full-attention group and no hash lookahead. Only
unhinted, non-resumable inputs eligible for local reads qualify. The scan
stops at the first missing page. At the next scheduler flush the TP touch
path updates recency for pages still present. It does not pin, fetch or
authorize a hit. A request retired before the flush drops its pending touch.

## Launch

Use a trusted isolated development host with vLLM 0.35.0, NIXL 1.5.x,
the CUDA and UCX runtimes, msgspec 0.21 or later below 1, pyzmq 25 through
27, packaging, NumPy and libatomic. Verify sufficient free host RAM,
shared memory, locked memory, GPU capacity and peer access. Confirm the
rank-ordered NIC map using `nvidia-smi topo -m` and `ibdev2netdev`.
The example below assumes the measured GB200 mapping. Substitute the actual
NIC and port for each local GPU. Duplicate entries intentionally share a
NIC. The launcher never guesses the topology.

From the vLLM tree run the model-free smoke test before full serving.

```bash
export DIRECT_INSTANCE_HOST="${POD_IP:-127.0.0.1}"
export DIRECT_INSTANCE_PORT=17771 DIRECT_PRIVATE_BASE=27771
export DIRECT_TP_SIZE=4
export DIRECT_RANK_DEVICES=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1
export VLLM_KV_CACHE_LAYOUT=BLHNC DIRECT_MLA_SINGLE=1 DIRECT_RANK_NICS=1
export DIRECT_MLA_FANOUT=nixl DIRECT_ASYNC_NIXL=1
export DIRECT_PEER_SGL=1 OPENBLAS_NUM_THREADS=1
unset DIRECT_POOL_GIB_PER_RANK
python3 -B examples/features/kv_connector/guard_direct/run.py --smoke
```

The smoke test uses a 4 GiB host budget and checks for zero CPU primary
bytes. Require `DIRECT_BYTES_VERIFIED` per GPU, missing-owner failure on
every rank and a final `DIRECT_SMOKE_PASS`. Use the instance IP to serve
matching remote peers.
Loopback is sufficient for a local smoke test. With the matching KVCR
branch, peers need one TCP port per rank starting at `DIRECT_INSTANCE_PORT`.
At TP4 the default range is 17771–17774. Advertise only 17771. The launcher
enables rank ports for the service when `DIRECT_INSTANCE_HOST` is set.
Keep the range separate from other replicas in the same network namespace.
`DIRECT_PRIVATE_BASE` is retained for compatibility with earlier launchers.
Upgrade both replicas together. The earlier single-port proxy uses a
different peer protocol.

### Two-host sharded transfer check

Use disposable hosts. On each host use the settings above with the host's
own reachable `DIRECT_INSTANCE_HOST`, and switch to sharded mode as follows.
The example uses 128 tokens and 1,822,720 test bytes per rank per block.

```bash
export DIRECT_RANK_LOCAL=1 DIRECT_MLA_SINGLE=0 DIRECT_BLOCK_TOKENS=128
export DIRECT_PAGE_BYTES=1822720
runner=examples/features/kv_connector/guard_direct/run.py
python3 -B "$runner" --smoke
```

On the source run `python3 -B "$runner" --smoke-source`. After
`DIRECT_SOURCE_READY`, run the following on the other host with
`SOURCE_IP` set to the source address.

```bash
python3 -B "$runner" --smoke-from "tcp://${SOURCE_IP}:17771"
```

The target checks every byte on each GPU for both `kv.fetch` and
`kv.evict_on_fetch`. The fixture generates different data and GPU page IDs
per rank. The source waits for eviction. Require `DIRECT_SMOKE_PASS` on
both hosts. For replicated KV use the original MLA settings with
`DIRECT_RANK_LOCAL=0` and run the same two commands.

## Serving a local checkpoint

For a supported packed checkpoint, keep the device map and placement settings
from the smoke test. Choose a total pool budget that fits the host, then pass
any additional server arguments after the checkpoint directory. For example,
to run replicated 64-token MLA, set `DIRECT_RANK_LOCAL=0` and use

```bash
export DIRECT_POOL_GIB=64 DIRECT_MLA_SINGLE=1
bash examples/features/kv_connector/guard_direct/launch_packed.sh /path/to/model --kv-cache-dtype fp8_ds_mla
```

For sharded KV, set `DIRECT_RANK_LOCAL=1`, `DIRECT_MLA_SINGLE=0` and
`DIRECT_BLOCK_TOKENS` to the model's cache block size. Supply a compatible KV
dtype. The script binds to loopback by default. It leaves generation,
speculative decoding and parser choices to the deployment. Every peer must use
the same model revision, page geometry and cache format.

## Using router hints

The connector spans two processes. The scheduler needs a prefix length
before it can allocate pages. The workers hold the KVCR clients that can
check residency and transfer data. A request with a remote hit follows
this path. The query can be retried without resending the hint.

```mermaid
sequenceDiagram
    participant R as Router
    participant S as vLLM scheduler + manager
    participant W as Workers + KVCR clients
    participant G as Peer Guard
    R->>S: Prompt + kv.fetch
    S->>W: Forward hint once per request
    S->>W: Query eligible block keys
    W->>G: Confirm remote availability
    G-->>W: Which blocks are still present
    W-->>S: Status and expiry across required ranks
    Note over S: Select prefix and allocate GPU pages
    S->>W: Load keys into these GPU pages
    W->>G: Claim source blocks
    G->>W: Transfer KV to destination GPUs
    W-->>S: Load completion or failure
    Note over R,G: Independent alternative
    R->>G: kv.prefetch sent directly to the source
    G->>W: Ask destination KVCR to stage the blocks
    W->>G: Pull blocks into destination Guard
```

Run the two peers with matching TP width, model revision, packed cache
layout, hash function and hash seed. Set `PYTHONHASHSEED` consistently before
starting Python. Use the source instance's advertised control address and
the unsigned 64-bit hashes from its KV events. Send the base port in the hint.
KVCR computes the rank's port for peer traffic.

| Action | Send to | Effect |
| --- | --- | --- |
| `kv.fetch` | Destination request | Read confirmed blocks on demand and retain the source. |
| `kv.evict_on_fetch` | Destination request | Each owner removes its source copy after its transfer succeeds. Local hits leave the source untouched. |
| `kv.prefetch` | Source | Stage blocks at the destination independently of a request. |
| `kv.move` | Source | Stage at the destination and retire eligible source copies after success. |
| `kv.no_retain` | Instance that should change its admission policy | Set or clear persistent advice for subsequent optional deposits. |
| `kv.invalidate` | Instance holding the rows | Withdraw the specified blocks from use. |

For a request that should read from a peer, pass a vLLM 0.35 envelope
to the destination engine. The following example assumes an existing
`AsyncLLM` engine and a prefix shared with the source.

```python
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope

hint = KvHintsEnvelope(
    "0.1",
    request_id,
    [
        KvHintAction(
            "load",
            "kv.fetch",
            "1.0",
            {
                "source_control_endpoint": source_uri,  # tcp://<source-ip>:17771
                "block_hashes": list(prefix_hashes),
            },
        )
    ],
)
stream = engine.generate(prompt, sampling_params, request_id, kv_hints=hint)
```

The request path requires a frontend that passes `kv_hints` through to
vLLM. The stock OpenAI completion endpoint does not expose this argument.
The public control socket accepts independent actions. It has no request
context and cannot authorize a fetch. A fetch can also carry
`no_retain=True` or `False` to set or clear the destination's retention
advice on arrival. Omitting it leaves existing advice unchanged.

The vLLM request parameter `kv_transfer_params["kv_load_tiers"]` controls
which reads can satisfy a prefix. Direct classifies Guard DRAM as CPU,
with locality LOCAL or REMOTE. An empty matcher list disables all external
reads. A LOCAL-only matcher prevents peer probes. A REMOTE-only matcher
cannot count a locally resident row as a remote hit. A filtered-out row
can shorten the reusable prefix. These filters leave independent actions
and retention advice intact.

The Direct manager sends the envelope before the first lookup, even if
the request finishes before a scheduling step. Independent actions in
the envelope run only on the owners of their keys. A request can name one
remote source. The last valid fetch from that source replaces its hash
list. Every remote hit requires a live source observation for every
required shard. If the probe queue is full the affected lookup batch misses.
Only replicated MLA uses GPU fanout. In rank-local mode each transfer
terminates at its own GPU. Evictions and moves are per shard. A failed
transfer may leave partial residency, which cannot satisfy a full hit.
The default asynchronous path reports failed loads for recomputation.
If a previously confirmed hit expires before allocation, all ranks skip
the copy. An expedited synchronous load must instead stop before compute,
since that step already depends on the pages. A remote hit never establishes a
local Guard residency. Without `DIRECT_INSTANCE_HOST`, workers only use
local hits for request hints.

## Worker recovery

By default the launcher owns the service. For warm worker recovery,
supervise it separately with the same model command and environment.
Set `DIRECT_GUARD_DIR` to a private shared tmpfs directory,
`DIRECT_MODEL_REVISION` to the immutable checkpoint ID and
`DIRECT_PAGE_BYTES` to the measured packed page size. Start the
service first and wait for its socket before starting the workers.

```bash
python3 examples/features/kv_connector/guard_direct/run.py --guard-service -- "${vllm_command[@]}"
python3 examples/features/kv_connector/guard_direct/run.py -- "${vllm_command[@]}"
```

Restart only the second command after worker loss. The restarted scheduler
waits for committed inventory from every owner and confirms hits with them.
Service loss requires a cold restart. In-flight requests and lost host
contents cannot be recovered. Changing the code, model or layout requires
a fresh service and empty pools. Keep control ports on a trusted network.

## Tests

With KVCR installed, run the CPU checks from the vLLM repository root.

```bash
.venv/bin/python -m pytest -q tests/v1/kv_connector/unit/test_kvcr_direct.py
```

Use `run.py --smoke` for GPU validation with the device map and layout above.
