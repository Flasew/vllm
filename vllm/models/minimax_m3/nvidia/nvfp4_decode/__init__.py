# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental MiniMax M3.1 Flash NVFP4 decoder, isolated from v0.35's FP8 path.

Adapted from vllm-project/vllm ddd43a54d91b. The model explicitly selects this
module only for decode_backend=latency_specialized_nvfp4. Keep the stage
constants in sync with the pinned CuTe kernels.
"""

import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

HIDDEN = 6144
EXPERTS = 128
TOP_K = 4
INTERMEDIATE_PER_RANK = 768
LOW_BATCH_FFN_TP8 = "VLLM_MINIMAX_M3_LOW_BATCH_FFN_TP8"
LOW_BATCH_ATTN_PAD_HEADS = "VLLM_MINIMAX_M3_LOW_BATCH_ATTN_PAD_HEADS"
LOW_BATCH_ATTN_CLUSTER = "VLLM_MINIMAX_M3_LOW_BATCH_ATTN_CLUSTER"
LOW_BATCH_FUSED_FRONT = "VLLM_MINIMAX_M3_LOW_BATCH_FUSED_FRONT"
BACKEND = "latency_specialized_nvfp4"
_V1 = "vllm.distributed.kv_transfer.kv_connector.v1."

# These exact v0.35 connectors have no-op wait_for_layer_load and save_kv_layer
# hooks. A connector supplied under a familiar name can still be layerwise.
_STEP_CONNECTORS = {
    "SimpleCPUOffloadConnector": _V1 + "simple_cpu_offload_connector",
    "OffloadingConnector": _V1 + "offloading_connector",
    "MooncakeStoreConnector": _V1 + "mooncake_store.connector",
    "KVCRDirectGuardConnector": _V1 + "kvcr.guard_direct.connector",
}


def require_kernels() -> None:
    """Make the optional source dependency explicit before loading weights."""
    root = Path(__file__).parent
    for source in ("attention", "moe", "kernels", "runtime"):
        if not (root / source / "__init__.py").is_file():
            raise RuntimeError(
                "The NVFP4 decoder requires the pinned MiniMax kernel sources. "
                "Run python3 tools/minimax_nvfp4/install_kernels.py in the "
                "vLLM checkout before installing vLLM."
            )


def ffn_widths() -> tuple[int, ...]:
    return (INTERMEDIATE_PER_RANK,)


def attention_pads_heads() -> bool:
    return False


def attention_cluster() -> bool:
    return os.environ.get(LOW_BATCH_ATTN_CLUSTER) == "1"


def _step_connector(transfer) -> bool:
    if transfer is None:
        return True
    name = transfer.kv_connector
    module = transfer.kv_connector_module_path
    if name not in _STEP_CONNECTORS:
        return False
    if not module:
        return name != "KVCRDirectGuardConnector"
    return module == _STEP_CONNECTORS[name]


def unsupported(config: "VllmConfig") -> list[str]:
    """Host-only validation. Report all unsupported deployment flags together."""
    from vllm.config import CompilationMode, CUDAGraphMode

    parallel = config.parallel_config
    compilation = config.compilation_config
    graph = compilation.cudagraph_mode
    model = config.model_config
    text = model.hf_text_config
    spec = config.speculative_config
    query_len = 1 if spec is None else 1 + int(spec.num_speculative_tokens or 0)
    cache = config.cache_config
    attention = config.attention_config
    quant = config.quant_config
    requirements = {
        "TP4 on one node without DP, PP, EP, context parallelism or micro-batching": (
            parallel.tensor_parallel_size == parallel.world_size == 4
            and parallel.nnodes_within_dp == 1
            and parallel.pipeline_parallel_size == 1
            and parallel.data_parallel_size == 1
            and not parallel.enable_expert_parallel
            and parallel.decode_context_parallel_size == 1
            and parallel.prefill_context_parallel_size == 1
            and not parallel.use_ubatching
        ),
        "MiniMax M3.1 Flash dimensions": (
            text.hidden_size == HIDDEN
            and text.num_local_experts == EXPERTS
            and text.num_experts_per_tok == TOP_K
            and text.intermediate_size == 4 * INTERMEDIATE_PER_RANK
            and text.index_block_size == 128
            and text.index_topk_blocks == 16
        ),
        "ModelOpt MXFP8 linears with TRTLLM NVFP4 routed experts": (
            quant is not None
            and quant.get_name() == "modelopt_mxfp8"
            and getattr(quant, "moe_quant_algo", None) == "NVFP4"
            and config.kernel_config.moe_backend != "deep_gemm_mega_moe"
        ),
        "NVFP4 main and index caches without indexer context parallelism": (
            cache.cache_dtype == "nvfp4"
            and attention.indexer_kv_dtype == "nvfp4"
            and not attention.indexer_decode_cp
            and not attention.minimax_m3_indexer_cp
        ),
        "128-token blocks and at most 8192 pages per request": (
            cache.block_size == 128 and 0 < model.max_model_len <= 128 * 8192
        ),
        "async scheduling": bool(config.scheduler_config.async_scheduling),
        "no speculation or DSpark with 1–7 fixed draft tokens": (
            spec is None
            or (
                spec.method == "dspark"
                and 2 <= query_len <= 8
                and not spec.enable_adaptive_verification
            )
        ),
        "decode-only FULL graphs with a complete decode batch of 1–32 rows": (
            graph is not None
            and graph.decode_mode() == CUDAGraphMode.FULL
            and graph.mixed_mode() != CUDAGraphMode.FULL
            and compilation.mode != CompilationMode.STOCK_TORCH_COMPILE
            and any(
                0 < size <= 32 and size % query_len == 0
                for size in (compilation.cudagraph_capture_sizes or ())
            )
        ),
        "no sleep mode or LoRA": (
            not model.enable_sleep_mode and config.lora_config is None
        ),
        "a supported step-level connector or no KV transfer": _step_connector(
            config.kv_transfer_config
        ),
        "binary cluster and fused front settings": all(
            os.getenv(name, "0") in ("0", "1")
            for name in (LOW_BATCH_ATTN_CLUSTER, LOW_BATCH_FUSED_FRONT)
        ),
    }
    return [message for message, ok in requirements.items() if not ok]


def validate_config(config: "VllmConfig") -> None:
    """Agree on deployment and kernel flags before any NVLink collective."""
    import torch
    import torch.distributed as dist

    import vllm.envs as envs
    from vllm.distributed import get_tp_group
    from vllm.platforms import current_platform

    missing = unsupported(config)
    if not current_platform.is_cuda() or not (
        current_platform.is_device_capability(100)
        or current_platform.is_device_capability(103)
    ):
        missing.append("SM100 or SM103")
    if config.model_config.dtype != torch.bfloat16 or envs.VLLM_BATCH_INVARIANT:
        missing.append("BF16 activations without batch invariance")
    votes = torch.tensor(
        [bool(missing), attention_cluster(), os.getenv(LOW_BATCH_FUSED_FRONT) == "1"],
        dtype=torch.int32,
        device="cpu",
    )
    group = get_tp_group()
    dist.all_reduce(votes, op=dist.ReduceOp.SUM, group=group.cpu_group)
    failed, cluster, front = votes.tolist()
    if failed:
        reason = ", ".join(missing) or "a compatible configuration on every rank"
        raise ValueError(f"{BACKEND} requires {reason}")
    if cluster not in (0, group.world_size) or front not in (0, group.world_size):
        raise ValueError(f"{BACKEND} requires matching kernel flags on all TP ranks")
