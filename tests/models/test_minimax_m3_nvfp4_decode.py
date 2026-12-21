# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the NVFP4 configuration, graph dispatcher and output contract.

These tests do not compile the CuTe kernels. The decoder is loaded with narrow
stand-ins for GPU-only imports to exercise its actual decision and data paths.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

BASE = (
    Path(__file__).resolve().parents[2] / "vllm/models/minimax_m3/nvidia/nvfp4_decode"
)


def _load(name, path, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _stub(monkeypatch, name, **members):
    module = ModuleType(name)
    vars(module).update(members)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture
def port(monkeypatch):
    _stub(
        monkeypatch,
        "vllm.config",
        CompilationMode=SimpleNamespace(STOCK_TORCH_COMPILE=2),
        CUDAGraphMode=SimpleNamespace(FULL=3),
    )
    module = _load("_nvidia.nvfp4_decode", BASE / "__init__.py", monkeypatch)
    monkeypatch.delenv(module.LOW_BATCH_ATTN_CLUSTER, raising=False)
    monkeypatch.delenv(module.LOW_BATCH_FUSED_FRONT, raising=False)
    return module


@pytest.fixture
def cfg():
    ns = SimpleNamespace
    return ns(
        parallel_config=ns(
            tensor_parallel_size=4,
            world_size=4,
            nnodes_within_dp=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            use_ubatching=False,
        ),
        compilation_config=ns(
            cudagraph_mode=ns(decode_mode=lambda: 3, mixed_mode=lambda: 1),
            cudagraph_capture_sizes=[8, 16, 24, 32, 40],
            mode=1,
        ),
        model_config=ns(
            hf_text_config=ns(
                hidden_size=6144,
                num_local_experts=128,
                num_experts_per_tok=4,
                intermediate_size=3072,
                index_block_size=128,
                index_topk_blocks=16,
            ),
            max_model_len=1048576,
            enable_sleep_mode=False,
            dtype=torch.bfloat16,
        ),
        speculative_config=ns(
            method="dspark",
            num_speculative_tokens=7,
            enable_adaptive_verification=False,
        ),
        cache_config=ns(cache_dtype="nvfp4", block_size=128),
        attention_config=ns(
            indexer_kv_dtype="nvfp4",
            indexer_decode_cp=False,
            minimax_m3_indexer_cp=False,
        ),
        quant_config=ns(get_name=lambda: "modelopt_mxfp8", moe_quant_algo="NVFP4"),
        kernel_config=ns(moe_backend="auto"),
        scheduler_config=ns(async_scheduling=True),
        lora_config=None,
        kv_transfer_config=None,
    )


@pytest.mark.parametrize(
    ("name", "module", "valid"),
    [
        ("OffloadingConnector", None, True),
        ("SimpleCPUOffloadConnector", None, True),
        ("MooncakeStoreConnector", None, True),
        (
            "KVCRDirectGuardConnector",
            "vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.connector",
            True,
        ),
        ("KVCRDirectGuardConnector", None, False),
        ("MooncakeStoreConnector", "some.other.connector", False),
        ("MultiConnector", None, False),
        ("NixlConnector", None, False),
    ],
)
def test_transfer_contract(port, cfg, name, module, valid):
    cfg.kv_transfer_config = SimpleNamespace(
        kv_connector=name, kv_connector_module_path=module
    )
    assert (port.unsupported(cfg) == []) == valid


@pytest.mark.parametrize(
    ("part", "field", "value"),
    [
        ("cache_config", "cache_dtype", "fp8"),
        ("attention_config", "indexer_kv_dtype", "fp8"),
        ("cache_config", "block_size", 64),
        ("parallel_config", "tensor_parallel_size", 8),
        ("model_config", "max_model_len", 1048577),
        ("speculative_config", "num_speculative_tokens", 8),
        ("speculative_config", "enable_adaptive_verification", True),
        ("compilation_config", "cudagraph_capture_sizes", [3, 40]),
        ("kernel_config", "moe_backend", "deep_gemm_mega_moe"),
        ("scheduler_config", "async_scheduling", False),
    ],
)
def test_incompatible_deployment(port, cfg, part, field, value):
    assert not port.unsupported(cfg)
    setattr(getattr(cfg, part), field, value)
    assert port.unsupported(cfg)


def test_flags(port, cfg, monkeypatch):
    assert not port.attention_cluster()
    monkeypatch.setenv(port.LOW_BATCH_ATTN_CLUSTER, "1")
    monkeypatch.setenv(port.LOW_BATCH_FUSED_FRONT, "1")
    assert port.attention_cluster()
    assert not port.unsupported(cfg)
    monkeypatch.setenv(port.LOW_BATCH_ATTN_CLUSTER, "yes")
    assert port.unsupported(cfg)


@pytest.fixture
def decoder(port, monkeypatch):
    ns = SimpleNamespace
    logger = Mock()
    context = ns(attn_metadata={})
    _stub(monkeypatch, "vllm.logger", init_logger=lambda _: logger)
    _stub(monkeypatch, "vllm.distributed", get_tp_group=Mock())
    _stub(
        monkeypatch,
        "vllm.forward_context",
        get_forward_context=lambda: context,
        is_forward_context_available=lambda: True,
    )
    _stub(
        monkeypatch,
        "vllm.model_executor.layers.fused_allreduce_gemma_rms_norm",
        fused_allreduce_gemma_rms_norm=lambda x, y, norm: norm(x, y),
    )
    _stub(monkeypatch, "vllm.model_executor.layers.fused_moe.moe_output", MoEOutput=ns)
    _stub(
        monkeypatch,
        "vllm.models.minimax_m3.common.sparse_attention",
        MiniMaxM3SparseMetadata=ns,
    )
    _stub(monkeypatch, "vllm.sequence", IntermediateTensors=ns)
    _stub(
        monkeypatch,
        "_nvidia.specialized_decode.runtime.decode",
        captures_pure_decode=lambda prefixes: True,
    )
    _stub(
        monkeypatch,
        "_nvidia.nvfp4_decode.attention",
        MAX_PAGES=8192,
        AttentionStep=ns,
        build_low_batch_attention=Mock(),
        prepare_step=lambda t, seq, q: ns(num_reqs=seq.numel(), query_len=q),
    )
    _stub(
        monkeypatch,
        "_nvidia.nvfp4_decode.moe",
        MAX_ROWS=32,
        LowBatchFfn=Mock(),
        unsupported_reason=Mock(),
    )
    module = _load(
        "_nvidia.nvfp4_decode.runtime.decode", BASE / "runtime/decode.py", monkeypatch
    )
    d = module.SpecializedDecode.__new__(module.SpecializedDecode)
    d._prefixes = ["layer", "index"]
    d.sparse = [
        ns(
            low_batch_attention=ns(accepts=lambda n, q: 1 <= q <= 8),
            layer_name="layer",
            indexer=ns(index_cache=ns(prefix="index")),
        )
    ]
    slots = torch.arange(16)
    context.attn_metadata.update(
        layer=ns(
            num_prefills=0,
            num_decodes=2,
            num_decode_tokens=16,
            slot_mapping=slots,
            decode=ns(
                block_table=torch.ones(2, 8, dtype=torch.int32),
                seq_lens=torch.tensor([8, 8]),
                decode_query_len=8,
            ),
        ),
        index=ns(slot_mapping=slots),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    return module, d, context


def test_capture_only(decoder, monkeypatch):
    module, d, _ = decoder
    pos = torch.arange(16)
    assert d.plan(pos, None).attention.query_len == 8
    assert d.plan(torch.arange(40), None) is None
    assert d.plan(pos, object()) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert d.plan(pos, None) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(module, "captures_pure_decode", lambda _: False)
    assert d.plan(pos, None) is None


def test_mismatched_cache_metadata(decoder):
    _, d, context = decoder
    context.attn_metadata["index"].slot_mapping = torch.arange(16)
    with pytest.raises(RuntimeError, match="matching KV and index"):
        d.plan(torch.arange(16), None)


@pytest.mark.parametrize("fused", [False, True])
def test_final_norm_and_aux(decoder, fused):
    _, d, _ = decoder
    step = d.plan(torch.arange(16), None)
    d.backbone = SimpleNamespace(
        fuse_final_norm_allreduce=fused,
        norm=lambda x, y: (x + y, y),
        aux_hidden_state_layers={3},
        end_layer=3,
    )
    residual = torch.ones(3)
    d.run = lambda x, pos, aux, attn: (x, residual)
    output, aux = step.run(torch.ones(3), torch.arange(16))
    assert torch.equal(output, torch.full((3,), 2.0))
    assert len(aux) == 1 and aux[0].data_ptr() != residual.data_ptr()
    d.backbone.aux_hidden_state_layers.clear()
    assert torch.equal(step.run(torch.ones(3), torch.arange(16)), output)


@pytest.mark.parametrize(
    ("votes", "ok"),
    [
        ([0, 4, 4], True),
        ([1, 4, 4], False),
        ([0, 2, 4], False),
        ([0, 4, 3], False),
    ],
)
def test_tp_agreement(port, cfg, monkeypatch, votes, ok):
    """A mismatch or unsupported rank stops before the first GPU collective."""
    package = _stub(monkeypatch, "vllm")
    package.envs = _stub(monkeypatch, "vllm.envs", VLLM_BATCH_INVARIANT=False)
    group = SimpleNamespace(world_size=4, cpu_group=object())
    _stub(monkeypatch, "vllm.distributed", get_tp_group=lambda: group)
    _stub(
        monkeypatch,
        "vllm.platforms",
        current_platform=SimpleNamespace(
            is_cuda=lambda: True, is_device_capability=lambda n: n == 100
        ),
    )
    monkeypatch.setenv(port.LOW_BATCH_ATTN_CLUSTER, "1")
    monkeypatch.setenv(port.LOW_BATCH_FUSED_FRONT, "1")

    def all_reduce(data, op, group):
        assert data.device.type == "cpu" and data.tolist() == [0, 1, 1]
        assert op == torch.distributed.ReduceOp.SUM
        data.copy_(torch.tensor(votes))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    if ok:
        port.validate_config(cfg)
    else:
        with pytest.raises(ValueError, match=port.BACKEND):
            port.validate_config(cfg)


def test_requested_cluster_must_compile(decoder, port, monkeypatch):
    module, d, _ = decoder
    d.backbone = SimpleNamespace(use_sequence_parallel=False)
    d.sparse[0].impl = SimpleNamespace(use_cutlass_decode=True)
    d.sparse[0].indexer_kv_dtype = "nvfp4"
    monkeypatch.setenv(port.LOW_BATCH_ATTN_CLUSTER, "1")
    module.build_low_batch_attention.return_value = SimpleNamespace(
        kernels=SimpleNamespace(cluster=False)
    )
    with pytest.raises(ValueError, match="unsupported low-batch attention"):
        d._bind()


def test_capture_requires_uniform_verify_rows(decoder):
    _, d, context = decoder
    context.attn_metadata["layer"].num_decodes = 1
    with pytest.raises(RuntimeError, match="matching KV and index"):
        d.plan(torch.arange(16), None)


def test_optional_kernels_are_checked_before_loading(port, tmp_path, monkeypatch):
    monkeypatch.setattr(port, "__file__", str(tmp_path / "__init__.py"))
    with pytest.raises(RuntimeError, match="install_kernels.py"):
        port.require_kernels()
    for name in ("attention", "moe", "kernels", "runtime"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").touch()
    port.require_kernels()


def test_incompatible_built_front_cannot_change_collective_order(decoder):
    _, d, _ = decoder
    layer = SimpleNamespace(self_attn=d.sparse[0], forward_input_norm=Mock())
    d.layers = [layer]
    d.backbone = SimpleNamespace(start_layer=0, aux_hidden_state_layers=[])
    d.front = SimpleNamespace(
        max_rows=16, layers={id(layer): object()}, takes=Mock(return_value=False)
    )
    with pytest.raises(RuntimeError, match="incompatible front"):
        d.run(torch.ones(1), torch.arange(8), [], object())
    layer.forward_input_norm.assert_not_called()
