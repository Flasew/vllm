# Optional MiniMax M3.1 Flash NVFP4 decoder on vLLM 0.35.0

This overlay adapts the [GB200 recipe](https://github.com/vllm-project/vllm/commit/ddd43a54d91bd686a46e3cf42e3e50a9dbf09917) to [vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0).
The [upstream source manifest](https://github.com/vllm-project/vllm/blob/ddd43a54d91bd686a46e3cf42e3e50a9dbf09917/docker/m3p1-gb300/vllm-files.sha256) identifies the 22 Python files needed from the recipe. The stock vLLM 0.35 source supplies the model. Both sources use Apache-2.0.

The benchmark image retains the underlying 0.34 nightly version string containing `153dc0464`. That commit alone lacks the recipe. Use the exact recipe revision below. This port does not replace the native FP8 specialized backend. It keeps the v0.35 DSpark implementation and native model runner. Separate tweaks from the benchmark image are outside the scope of this overlay.

## Install the kernel sources

The branch contains the v0.35 model dispatch and three adapted modules. Before installing vLLM from this branch, run the installer at the repository root. It fetches 19 unchanged Apache-2.0 files from the pinned public recipe commit and checks each SHA-256 before writing. It refuses to overwrite edited files. Verification with `--check` requires no network connection.

```sh
python3 tools/minimax_nvfp4/install_kernels.py
python3 tools/minimax_nvfp4/install_kernels.py --check
```

For a fully offline install, pass `--recipe /path/to/recipe` to the first command. That directory must contain the `vllm/` sources from commit `ddd43a54d91bd686a46e3cf42e3e50a9dbf09917`. To populate an alternate checkout with the four adapted files already present, pass `--target /path/to/checkout`. In a container with the four files already applied, the target should be the directory containing the installed `vllm/` package.

Use a disposable environment with a fresh process and compilation cache. The release ARM64 wheel specifies PyTorch 2.14.0, flashinfer-python 0.7.6.post1 and nvidia-cutlass-dsl[cu13] 4.8.0. The target also needs the CUDA driver bindings and a working CuTe JIT. The native FP8 decoder and the stock v0.35 DSpark path keep their original source.

The stock MiniMax Q8KV4 prefill in 0.35 requires a CUDA toolkit at least as recent as 13.4, even with the optional decoder disabled. The release ARM64 image we tested ships 13.2. For validation we kept its PyTorch wheel and provided the CUDA 13.5 compiler, headers and development libraries separately. Point CUDA_HOME at the newer toolkit before importing vLLM.

```sh
export CUDA_HOME=/usr/local/cuda-13.5
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
"$CUDACXX" --version
```

## Run

Enable the new decoder with `--additional-config '{"decode_backend":"latency_specialized_nvfp4"}'`. Stock `auto` and `latency_specialized` remain on their original paths. Use the following settings for the target model.

- TP4 on a single SM100 or SM103 node with NVLink multicast, BF16 activations, ModelOpt MXFP8 attention and dense linears, monolithic TRTLLM NVFP4 experts, CuTe DSL and FlashInfer low-latency MXFP8 kernels
- `--block-size 128 --kv-cache-dtype nvfp4 --attention-config '{"indexer_kv_dtype":"nvfp4","use_prefill_query_quantization":true}' --disable-hybrid-kv-cache-manager`
- FULL decode graphs with PIECEWISE or eager prefills. For DSpark with seven draft tokens, include 8, 16, 24 and 32 rows in the captured sizes. Larger batches, mixed batches, prefill and eager forwards use stock layers.
- For the benchmark variants, set `VLLM_MINIMAX_M3_LOW_BATCH_ATTN_CLUSTER=1` and `VLLM_MINIMAX_M3_LOW_BATCH_FUSED_FRONT=1` on every rank. Clustering applies to the sparse attention. The fused front applies to eligible sparse layers of up to 16 rows after a deferred MoE finalize.
- Use no connector, stock MooncakeStoreConnector, OffloadingConnector, SimpleCPUOffloadConnector, or KVCRDirectGuardConnector from `vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.connector`. These transfer around each step. Layerwise transfers and third-party module overrides are unsupported.

## Verify

Run `pytest -q tests/models/test_minimax_m3_nvfp4_decode.py` against an assembled tree for host checks. The CPU tests exercise dispatch and metadata checks with GPU dependency stand-ins. They cannot validate CUDA compilation or numerical parity.

Before collecting scores, confirm logs show the NVFP4 startup message on each rank, the requested flags enabled and actual 8/16/24/32-row captures. Compare against a no-speculation deterministic stock execution with the same NVFP4 layout, then repeat with a true prefix restore. Inspect token agreement, cache hit counters and transfer failures. Add DSpark only after the no-draft check. The tuned image has separate kernel and drafter changes. Measure this port independently.

### Validation scope

On four GB200 GPUs the opt-in decoder captured and replayed FULL graphs at 1–4 rows without speculation and at 8, 16, 24 and 32 rows with seven DSpark draft tokens. In a Direct Guard restore check with DSpark, all 256 rank-specific pages matched their original GPU bytes after delivery (64 logical blocks across four ranks). This verifies page transport for that workload.

Treat the decoder as experimental. Greedy token sequences can change relative to the standard v0.35 executor even on cold prompts. In a small repetitive prompt test, all first-token top-five log probabilities agreed at the recorded precision, but only 3 of 18 generations agreed for all 32 tokens. The test reused four prompts across different cache states and batch sizes. It cannot establish quality equivalence. Check application accuracy before opting in.
