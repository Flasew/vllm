# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified to integrate the ddd43a5 NVFP4 decoder with vLLM v0.35.0.
"""The specialized decode executor.

``SpecializedDecode`` runs the decoder layers of ``MiniMaxM3Model`` for FULL
CUDA graph captures of pure decode steps of 1-32 rows (``moe.MAX_ROWS``).
``plan`` decides per forward whether it runs; the backbone then hands its
layers to ``DecodeStep.run`` after the embedding. The step also runs the final norm.
Every other forward (prefill, mixed, eager, PIECEWISE, larger batches) runs
the stock layers, which the executor leaves unchanged.

Per layer the executor runs the stock modules through its own steps:

- the input norm, which finalizes the previous MoE layer in the fused
  ``ops/finalize_allreduce_norm.py`` kernel;
- the attention: on the sparse layers, the stock qkv projection and KV
  insert, then ``attention.LowBatchAttention`` (indexer, sparse attention and
  o_proj) when the step's requests and queries fit it, the stock modules
  otherwise; with ``VLLM_MINIMAX_M3_LOW_BATCH_FUSED_FRONT=1``, steps of up to
  16 rows replace the input norm, qkv projection and KV insert ahead of the
  low-batch attention with one fused front launch (``front.py``);
- the fused all-reduce + post-attention norm;
- the FFN: ``moe.LowBatchFfn`` on the MoE layers that leave their finalize to
  the next layer, the stock modules on the others.

The fused kernels issue TP collectives, so every decision reads host state that
all TP ranks share (the step's rows, request and query counts and the capture
state); nothing is read back from the GPU.
"""

from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
    fused_allreduce_gemma_rms_norm,
)
from vllm.model_executor.layers.fused_moe.moe_output import MoEOutput
from vllm.models.minimax_m3.common.sparse_attention import MiniMaxM3SparseMetadata
from vllm.sequence import IntermediateTensors

from ...specialized_decode.runtime.decode import captures_pure_decode
from .. import BACKEND, attention_cluster
from ..attention import (
    MAX_PAGES,
    AttentionStep,
    build_low_batch_attention,
    prepare_step,
)
from ..moe import MAX_ROWS, LowBatchFfn, unsupported_reason

if TYPE_CHECKING:
    from ...model import MiniMaxM3DecoderLayer, MiniMaxM3Model
    from .front import FusedFront

logger = init_logger(__name__)


def _same_tensor(a: torch.Tensor | None, b: torch.Tensor) -> bool:
    return (
        a is not None
        and a.data_ptr() == b.data_ptr()
        and a.shape == b.shape
        and a.stride() == b.stride()
    )


class DecodeStep(NamedTuple):
    """One captured decode step."""

    executor: "SpecializedDecode"
    attention: AttentionStep

    def run(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        # v0.35 hands the entire forward, including final norm, to the step.
        model = self.executor.backbone
        aux: list[torch.Tensor] = []
        hidden, residual = self.executor.run(
            hidden_states, positions, aux, self.attention
        )
        if model.fuse_final_norm_allreduce:
            hidden, residual = fused_allreduce_gemma_rms_norm(
                hidden, residual, model.norm
            )
        else:
            hidden, residual = model.norm(hidden, residual)
        if model.end_layer in model.aux_hidden_state_layers:
            aux.append(residual.clone())
        return (hidden, aux) if aux else hidden


class SpecializedDecode:
    """The decoder binds addresses only after the last weight transform."""

    def __init__(self, backbone: "MiniMaxM3Model") -> None:
        from ...model import MiniMaxM3SparseAttention
        from . import front

        self.backbone = backbone
        self.layers: list[MiniMaxM3DecoderLayer] = list(
            backbone.layers[backbone.start_layer : backbone.end_layer]
        )
        self.sparse = [
            layer.self_attn
            for layer in self.layers
            if isinstance(layer.self_attn, MiniMaxM3SparseAttention)
        ]
        prefixes = set()
        for layer in self.layers:
            attn = layer.self_attn
            if isinstance(attn, MiniMaxM3SparseAttention):
                prefixes.add(attn.layer_name)
                prefixes.add(attn.indexer.index_cache.prefix)
            else:
                prefixes.add(attn.attn.layer_name)
        self._prefixes = sorted(prefixes)
        # No collectives inside _bind. A local JIT failure must not leave
        # peers in the fused front's NVLink setup.
        error = None
        ffn_layers = 0
        try:
            ffn_layers = self._bind()
        except Exception as exc:
            error = exc
        group = get_tp_group()
        ok = torch.tensor([int(error is None)], dtype=torch.int32, device="cpu")
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group.cpu_group)
        if not ok.item():
            detail = str(error) if error else "another rank failed"
            raise ValueError(f"{BACKEND} kernel binding failed: {detail}") from error
        self.front: FusedFront | None = None
        if front.requested():
            self.front = front.build_fused_front(self)
            if self.front is None:
                raise RuntimeError(f"{BACKEND} requested fused front failed to build")
        logger.info_once(
            "%s ready, %d sparse layers, %d FFN layers, cluster=%s, fused_front=%s, "
            "FULL decode rows 1–%d. Other steps use stock layers.",
            BACKEND,
            len(self.sparse),
            ffn_layers,
            attention_cluster(),
            self.front is not None,
            MAX_ROWS,
            scope="process",
        )

    def _bind(self) -> int:
        if not self.sparse or self.backbone.use_sequence_parallel:
            raise ValueError("Expected non-sequence-parallel MiniMax sparse layers")
        for attn in self.sparse:
            if not (
                getattr(attn.impl, "use_cutlass_decode", False)
                and attn.indexer_kv_dtype == "nvfp4"
            ):
                raise ValueError("Expected CUTLASS decode and an NVFP4 index cache")
            attention = build_low_batch_attention(attn)
            if attention is None or attention.kernels.cluster != attention_cluster():
                raise ValueError(
                    f"unsupported low-batch attention on {attn.layer_name}"
                )
            attn.low_batch_attention = attention
        count = 0
        for layer in self.layers:
            if not layer.is_moe_layer:
                continue
            moe = layer.block_sparse_moe
            moe.use_low_batch_ffn = moe.defers_finalize(1)
            if moe.use_low_batch_ffn:
                if not moe.defers_finalize(MAX_ROWS):
                    raise ValueError("Expected deferred finalize through 32 rows")
                if (reason := unsupported_reason(moe)) is not None:
                    raise ValueError(f"unsupported low-batch FFN: {reason}")
                moe.low_batch_ffn = LowBatchFfn(moe)
                count += 1
        if not count:
            raise ValueError("Expected deferred MoE finalize with NVLink multicast")
        return count

    def plan(
        self,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
    ) -> DecodeStep | None:
        """The step this forward runs, or None to run the stock layers."""
        rows = positions.shape[0]
        if (
            intermediate_tensors is not None
            or not 0 < rows <= MAX_ROWS
            or not is_forward_context_available()
            or not torch.cuda.is_current_stream_capturing()
            or not captures_pure_decode(self._prefixes)
        ):
            return None
        attention = self._attention_step(rows)
        if attention is None:
            raise RuntimeError(
                f"{BACKEND} needs matching KV and index block tables for "
                f"the {rows}-row pure decode graph"
            )
        logger.info_once(
            "%s captured %d rows (%d requests x %d queries), cluster=%s",
            BACKEND,
            rows,
            attention.num_reqs,
            attention.query_len,
            attention_cluster(),
        )
        return DecodeStep(self, attention)

    def _attention_step(self, rows: int) -> AttentionStep | None:
        """The step's low-batch attention metadata, when its requests and
        queries fit and every layer with the low-batch path reads the same
        decode block table, of at most ``MAX_PAGES`` pages, for its KV and
        its index cache."""
        built = [a for a in self.sparse if a.low_batch_attention is not None]
        attn_metadata = get_forward_context().attn_metadata
        if not built or not isinstance(attn_metadata, dict):
            return None
        low_batch = built[0].low_batch_attention
        md = attn_metadata.get(built[0].layer_name)
        if not isinstance(md, MiniMaxM3SparseMetadata) or low_batch is None:
            return None
        decode = md.decode
        if decode is None or md.num_prefills or md.num_decode_tokens != rows:
            return None
        table = decode.block_table
        if (
            table.shape[1] > MAX_PAGES
            or table.shape[0] != md.num_decodes
            or decode.seq_lens.shape[0] != md.num_decodes
            or md.num_decodes * decode.decode_query_len != rows
            or not low_batch.accepts(md.num_decodes, decode.decode_query_len)
        ):
            return None
        for attn in built:
            main = attn_metadata.get(attn.layer_name)
            index = attn_metadata.get(attn.indexer.index_cache.prefix)
            # Metadata of one KV-cache group shares its slot mapping, so the
            # index cache's pages follow the same block table.
            if (
                not isinstance(main, MiniMaxM3SparseMetadata)
                or main.decode is None
                or main.num_prefills
                or main.num_decode_tokens != rows
                or main.num_decodes != md.num_decodes
                or main.decode.decode_query_len != decode.decode_query_len
                or not _same_tensor(main.slot_mapping, md.slot_mapping)
                or not _same_tensor(main.decode.block_table, table)
                or not _same_tensor(
                    getattr(index, "slot_mapping", None), md.slot_mapping
                )
            ):
                return None
        return prepare_step(table, decode.seq_lens, decode.decode_query_len)

    def run(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        aux_hidden_states: list[torch.Tensor],
        attention: AttentionStep | None,
    ) -> tuple[torch.Tensor | MoEOutput, torch.Tensor]:
        aux_layers = self.backbone.aux_hidden_state_layers
        front = self.front if attention is not None else None
        fronts = 0
        residual = None
        for idx, layer in enumerate(self.layers, start=self.backbone.start_layer):
            low_batch = getattr(layer.self_attn, "low_batch_attention", None)
            if (
                front is not None
                and positions.shape[0] <= front.max_rows
                and id(layer) in front.layers
            ):
                if low_batch is None or not front.takes(
                    layer, hidden_states, residual, positions
                ):
                    # A local fallback would change the TP collective order.
                    raise RuntimeError(f"{BACKEND} incompatible front at layer {idx}")
                # One launch for the input boundary, qkv_proj and the KV insert.
                q, index_q, residual = front.run(
                    layer, hidden_states, residual, positions
                )
                fronts += 1
                if idx in aux_layers:
                    aux_hidden_states.append(residual.clone())
                attn = layer.self_attn
                hidden_states = low_batch.run(
                    attention,
                    q,
                    index_q,
                    attn.kv_cache,
                    attn.indexer.index_cache.kv_cache,
                )
                hidden_states, residual = fused_allreduce_gemma_rms_norm(
                    hidden_states, residual, layer.post_attention_layernorm
                )
                hidden_states = self._ffn(layer, hidden_states)
                continue
            hidden_states, residual = layer.forward_input_norm(hidden_states, residual)
            # Aux hidden state k is the residual stream entering layer k.
            if idx in aux_layers:
                aux_hidden_states.append(residual.clone())
            if attention is not None and low_batch is not None:
                hidden_states = layer.self_attn(
                    positions=positions,
                    hidden_states=hidden_states,
                    low_batch=partial(low_batch.run, attention),
                )
            else:
                hidden_states = layer.self_attn(
                    positions=positions, hidden_states=hidden_states
                )
            hidden_states, residual = fused_allreduce_gemma_rms_norm(
                hidden_states, residual, layer.post_attention_layernorm
            )
            hidden_states = self._ffn(layer, hidden_states)
        if front is not None:
            if positions.shape[0] <= front.max_rows and fronts != len(front.layers):
                raise RuntimeError(f"{BACKEND} did not activate all requested fronts")
            logger.info_once(
                "MiniMax-M3 specialized decode: FULL-graph decode step of %d rows "
                "captured with the fused attention front on %d of %d sparse layers.",
                positions.shape[0],
                fronts,
                len(self.sparse),
            )
        return hidden_states, residual

    @staticmethod
    def _ffn(
        layer: "MiniMaxM3DecoderLayer", hidden_states: torch.Tensor
    ) -> torch.Tensor | MoEOutput:
        if not layer.is_moe_layer:
            return layer.mlp(hidden_states)
        moe = layer.block_sparse_moe
        if not moe.defers_finalize(hidden_states.shape[0]):
            return moe(hidden_states)
        ffn = moe.low_batch_ffn
        if not ffn.accepts(hidden_states):
            raise RuntimeError(f"{BACKEND} invalid FFN weights or input layout")
        return ffn.run(hidden_states)
