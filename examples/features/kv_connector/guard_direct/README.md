<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Direct Guard for vLLM

One KVCR service exposes one control address. Each tensor-parallel worker
leases a Guard shard and registers its local GPU pages with NIXL. The owner
stores one copy of each replicated MLA block in host memory. On restore,
the owner reads the block into its GPU and fans it out to the other ranks.
There is no CPU primary.

This branch extends vLLM **0.35.0** through the existing
`OffloadingConnector` and `OffloadingSpec` extension points. The
[KVCR service](https://github.com/Flasew/kvcr/tree/guard-direct/single-endpoint)
owns peer routing, leases and shard placement. Install it separately
only on hosts using Direct Guard. The connector is derived from the
[original Direct adapter](https://github.com/hxieustc/vllm/tree/239b61aae8ab62114a8543891c769ca6f0d664e0/vllm/distributed/kv_transfer/kv_connector/v1/kvcr/guard_direct).

## Installation

Use matching installations on every node. With a vLLM 0.35.0 build
environment and a checkout of each branch, install KVCR and this fork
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

With `DIRECT_INSTANCE_HOST` set, the owner is the router's unsigned
64-bit hash modulo TP, excluding the cache group suffix. The legacy per-rank mode uses the first hash byte modulo TP.
All ranks join every exchange, even ranks with zero local hits.
A missing owner fails the logical load.

The adapter requires a single local TP group, DP, PP, PCP and DCP of 1,
replicated packed MLA, 64-token blocks and one block per chunk. Its TP
width comes from the launch configuration. Verify layout and NIC placement
before using a new model or host.

Use `DIRECT_POOL_GIB` for the **total host KV budget** in whole GiB
(1 through 640). Each Guard gets an equal share rounded down to the
host page size. For TP4 a 640 GiB total yields 160 GiB per rank. For
TP8 it yields 80 GiB. Journals, mapping alignment, RAM used by vLLM,
and other service overhead require additional host memory. Capacity
cannot move between shards. Check each shard individually. A skewed
hash distribution can fill one early. Changing TP requires a fresh
service and empty pools.

## Launch

Use a trusted isolated development host with vLLM 0.35.0, NIXL 1.5.x,
the CUDA and UCX runtimes, msgspec 0.21 or later below 1, pyzmq 25 through
27, packaging, NumPy and libatomic. Verify sufficient free host RAM,
shared memory, locked memory, GPU capacity and peer access. Confirm the
rank-ordered NIC map using `nvidia-smi topo -m` and `ibdev2netdev`.
The example below assumes the measured GB200 mapping. Substitute the actual
NIC and port for each local GPU. Duplicate entries intentionally share a
NIC. The launcher never guesses the topology.

From the KVCR tree run the model-free smoke test before full serving.

```bash
export DIRECT_INSTANCE_HOST="${POD_IP:-127.0.0.1}"
export DIRECT_INSTANCE_PORT=17771 DIRECT_PRIVATE_BASE=27771
export DIRECT_TP_SIZE=4
export DIRECT_RANK_DEVICES=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1
export VLLM_KV_CACHE_LAYOUT=BLHNC DIRECT_MLA_SINGLE=1 DIRECT_RANK_NICS=1
export DIRECT_MLA_FANOUT=nixl DIRECT_ASYNC_NIXL=1 DIRECT_SKIP_READY=1
export DIRECT_SAFE_STORE_SKIP=0 DIRECT_MLA_PREFETCH=0 DIRECT_BATCH_LOOKUP=1
export DIRECT_PEER_SGL=1 OPENBLAS_NUM_THREADS=1
unset DIRECT_POOL_GIB_PER_RANK
python3 -B examples/features/kv_connector/guard_direct/run.py --smoke
```

The smoke test uses a 4 GiB host budget. Require one `DIRECT_READY` and
`DIRECT_BYTES_VERIFIED` per GPU, duplicate suppression, missing-owner
failure on every rank and a final `DIRECT_SMOKE_PASS`. Check each
`DIRECT_READY` for zero primary bytes and the expected Python and libc
UCX device. Use the instance IP to serve matching remote peers.
Loopback is sufficient for the local smoke test. One public control
port defaults to 17771. Reserve a non-overlapping loopback range of TP
ports for each instance sharing a network namespace. The service
reserves the whole range before accepting any public traffic.

## GLM benchmark example

To launch a separate local benchmark server using a trusted
[GLM-5.3-NVFP4 snapshot](https://huggingface.co/RadixArk/GLM-5.3-NVFP4/tree/6e389189d564d9d3e4ea7fa284fe91f136d8ae2a),
retain the rank map and set the aggregate host budget.

```bash
export DIRECT_POOL_GIB=640
bash examples/features/kv_connector/guard_direct/launch_packed.sh /path/to/GLM-5.3-NVFP4
```

This shell example retains the synthetic MTP acceptance setting of 3.61
tokens for benchmarking. It changes generated output. Its maximum of four
active sequences is a workload choice independent of TP. The external
Dynamo replay wrapper has separate event, routing and GPU-block settings.
Neither shell command starts a distributed replay.

## Using router hints

Run the two peers with matching TP width, model revision, packed cache
layout, hash function and hash seed. Set `PYTHONHASHSEED` consistently before
starting Python. Use the source instance's advertised control address and
the unsigned 64-bit hashes from its KV events. The source port is shared by
all owners. Never use a rank's private port.

| Action | Send to | Effect |
| --- | --- | --- |
| `kv.fetch` | Destination request | Read confirmed blocks on demand and retain the source. |
| `kv.evict_on_fetch` | Destination request | Remove eligible source blocks after successful whole-block transfer. Local hits leave the source untouched. |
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
list. Every remote hit requires a live source observation for the owning
shard. If the probe queue is full the affected lookup batch misses.
Delivery transfers into the owner's GPU, followed by local NIXL fanout.
Failed loads enter vLLM's recompute path. A remote hit never establishes a
local Guard residency. The legacy per-rank port layout remains local-only
for request hints.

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

Use `run.py --smoke` for GPU validation and `run.py --bench` for the
restore microbenchmark in this example directory. Both need the device
map and layout settings shown above.
