# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pinned offloading stats conversion and constant-cardinality direct metrics."""

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.v1.kv_offload.base import (
    OffloadingCounterMetadata,
    OffloadingGaugeMetadata,
    OffloadingHistogramMetadata,
)

METADATA_QUERIES = "vllm:kvcr_direct_metadata_queries"
METADATA_KEYS = "vllm:kvcr_direct_metadata_query_keys"
RECEIVE_FAILURES = "vllm:kvcr_direct_receive_failures"
STORE_OFFERED = "vllm:kvcr_direct_store_offered_keys"
STORE_SKIPPED = "vllm:kvcr_direct_store_skipped_keys"
STORE_UNSETTLED = "vllm:kvcr_direct_store_unsettled_keys"


_COUNTERS = {
    METADATA_QUERIES: "Batched scheduler metadata queries submitted to the worker.",
    METADATA_KEYS: "Keys submitted in batched scheduler metadata queries.",
    STORE_OFFERED: "Logical keys offered by the scheduler for storage.",
    STORE_SKIPPED: "Offered keys suppressed using all-rank Guard READY inventory.",
    STORE_UNSETTLED: "Keys offered with pending stores or inventory updates.",
    RECEIVE_FAILURES: "Request generations quarantined after a KV receive failure.",
}


def metric_definitions(extra_config):
    if not extra_config.get("enable_telemetry", False):
        return {}
    return {
        "vllm:kvcr_duration_seconds": OffloadingHistogramMetadata(
            documentation="KVCR operation and stage duration in seconds.",
            labelnames=("scope", "result"),
        ),
        "vllm:kvcr_transfer_bytes": OffloadingCounterMetadata(
            documentation="Bytes transferred by KVCR operations.",
            labelnames=("operation",),
        ),
        "vllm:kvcr_transfer_blocks": OffloadingCounterMetadata(
            documentation="KV blocks transferred by successful KVCR operations.",
            labelnames=("operation",),
        ),
        "vllm:kvcr_state": OffloadingGaugeMetadata(
            documentation="Current KVCR metadata and operation counts.",
            labelnames=("resource",),
        ),
        "vllm:kvcr_unserved_blocks": OffloadingCounterMetadata(
            documentation="KV blocks a remote KVCR operation could not serve.",
            labelnames=("scope", "reason"),
        ),
        **{
            key: OffloadingCounterMetadata(documentation=doc)
            for key, doc in _COUNTERS.items()
        },
    }


def add_rows(stats: OffloadingConnectorStats, rows) -> None:
    """Reconstruct typed rows; histogram rows may contain a sample or samples."""
    for name, kind, labels, value in rows:
        if not isinstance(name, str) or not isinstance(labels, (list, tuple)):
            raise ValueError("invalid metadata metric row")
        if not all(isinstance(label, str) for label in labels):
            raise ValueError("metric labels must be strings")
        name = name if name.startswith("vllm:") else f"vllm:{name}"
        labelvalues = tuple(labels)
        previous = stats.data["types"].get(name)
        if previous is not None and previous != kind:
            raise ValueError(f"conflicting metric types for {name}")
        values = value if kind == "histogram" and isinstance(value, list) else [value]
        if not all(type(sample) in (int, float) for sample in values):
            raise ValueError("metric values must be numeric")
        if kind == "counter":
            stats.increase_counter(name, value, labelvalues)
        elif kind == "gauge":
            stats.set_gauge(name, value, labelvalues)
        elif kind == "histogram":
            for sample in values:
                stats.observe_histogram(name, sample, labelvalues)
        else:
            raise ValueError(f"unknown metadata metric type: {kind}")
