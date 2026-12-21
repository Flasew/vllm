# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct GPU endpoints with one owner of KVCR's caller API.

The scheduler's existing job fences retain physical GPU pages. This adapter
acks only completed, non-hazardous jobs; misses have explicit invalid IDs.
"""

import ctypes
import hashlib
import json
import os
import queue
import threading
import time
import traceback
import uuid
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import msgspec
import zmq
from vllm.v1.kv_offload.base import OffloadingWorker, get_offload_block_hash

from .fanout import Fanout
from .hint_scope import external_hash
from .jobs import DirectResult, GPUHazards, IOJob
from .layout import GPUVisibility, PackedLayout
from .metadata import MessageID, Request, Response, metadata_endpoint
from .placement import launched_size, owner, rank_devices, stripes

# Failed close cannot let Python free buffers still reachable by native DMA.
_RETAINED_NONQUIESCENT_WORKERS: list["DirectIOActor | DirectGuardWorker"] = []


DIRECT_TRANSPORT = dict(
    UCX_NET_DEVICES=os.getenv("UCX_NET_DEVICES", ""),
    UCX_TLS="rc,cuda_copy",
    UCX_MAX_RMA_RAILS="1",
    NIXL_UCX_SGL_ENABLE="1",
    KVCR_NVTX_LEVEL="off",
)


def direct_transport_environment():
    """Read Python's mapping AND the C environment consumed by native UCX."""
    libc = ctypes.CDLL(None)
    libc.getenv.argtypes = [ctypes.c_char_p]
    libc.getenv.restype = ctypes.c_char_p
    native = {}
    for name in DIRECT_TRANSPORT:
        value = libc.getenv(name.encode())
        native[name] = value.decode() if value is not None else None
    return dict(
        python={name: os.environ.get(name) for name in DIRECT_TRANSPORT}, libc=native
    )


def prepare_direct_transport(rank, agent, *, rank_nics=False):
    """Direct Guard's exclusive NIC contract; no generic framework env policy."""
    prior = direct_transport_environment()
    devices = rank_devices(launched_size())
    if rank not in range(len(devices)):
        raise ValueError(f"Unexpected TP rank {rank}")
    device = devices[rank if rank_nics else 0]
    expected = dict(DIRECT_TRANSPORT, UCX_NET_DEVICES=device)
    os.environ["UCX_NET_DEVICES"] = device
    effective = direct_transport_environment()
    if any(values != expected for values in effective.values()):
        raise RuntimeError(
            "Direct Guard transport flags differ from the single-NIC contract"
        )
    return dict(
        schema_version=1,
        rank=rank,
        pid=os.getpid(),
        agent=agent,
        owner_tid=threading.get_native_id(),
        prior=prior,
        effective=effective,
        configured_monotonic_ns=time.monotonic_ns(),
    )


def _log(event, **fields):
    print(f"{event} {json.dumps(fields)}", flush=True)


class Keys:
    """Match vLLM's integer event hash, excluding the four-byte group ID."""

    @staticmethod
    def encode_to_router(key: bytes) -> int:
        return external_hash(get_offload_block_hash(key))


class DirectIOActor(threading.Thread):
    """Own the KVCR client on one thread. Only TP fanout runs off-thread."""

    MAX_OPERATIONS = 16
    MAX_REPLIES = 1024
    POLL_BATCH = 16

    def __init__(
        self,
        config,
        layout,
        *,
        client_factory=None,
        visibility=None,
        device_setup=None,
        endpoint=None,
    ):
        super().__init__(name="kvcr-direct-io", daemon=True)
        self.config = config
        self.rank = config.parallel.rank
        self.layout = layout
        self.incoming: queue.Queue[IOJob] = queue.Queue(maxsize=256)
        self.completed: queue.Queue[DirectResult] = queue.Queue()
        self.ready = threading.Event()
        self.stop_requested = threading.Event()
        self.wakeup = threading.Event()
        self.error = None
        self.quiescent = False
        self.client: Any = None
        self.control = None
        self.client_factory = client_factory
        self.visibility = visibility
        self.device_setup = device_setup
        self.endpoint = endpoint
        self.jobs = OrderedDict()
        self.single = config.extra_config.get("direct_mla_single", False)
        self.load_order = deque()
        self.executor = None
        self.fanout = None
        self.operation_jobs = {}
        self.inventory = []
        self.pending_stats = None
        self._replies: deque[list[bytes]] = deque()
        self.finished_requests: set[str] = set()
        self.agent = "KVCR-DIRECT-" + uuid.uuid4().hex
        self.hazards = GPUHazards(self.agent, self.layout.labels)
        self.last_stats = 0.0
        self._load_streak = 0
        self.chunk_limit = int(
            config.extra_config.get("direct_keys_per_operation", 256)
        )
        self.stripe_limit = min(self.chunk_limit, 64)
        if not 1 <= self.chunk_limit <= 4096:
            raise ValueError("Invalid direct keys-per-operation bound")

    def _resilience(self, error):
        from kvcr.types import TransferError

        if not isinstance(error, TransferError):
            raise error
        self.hazards.observe(error)
        _log(
            "DIRECT_GPU_HAZARD",
            rank=self.rank,
            op_handle=error.op_handle,
            state=error.state,
            active=len(self.hazards.active),
        )

    def _submit_hint(self, hint, request_id):
        from kvcr.hints.dispatcher import decode_hint_envelope

        envelope = decode_hint_envelope(msgspec.msgpack.encode(hint))
        self.client.submit_hint(envelope, request_id)

    def _create_client(self):
        # Each TP rank owns a separate process. Set its device before KVCR
        # imports NIXL. The separate standby service never changes its env.
        rank = self.rank
        extra = self.config.extra_config
        self.transport_proof = prepare_direct_transport(
            rank, self.agent, rank_nics=extra.get("direct_rank_nics", False)
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
            OffloadingConnectorStats,
        )

        from kvcr import KVCR, KVCRBindings
        from kvcr.config import (
            KVCRBackendConfigs,
            KVCRConfig,
            KVCRGuardConfig,
            RemoteFWDramOptions,
        )
        from kvcr.runtime import control_channels
        from kvcr.types import CacheTier, RegionDescriptor

        # Service registration of large Guard pools can exceed the default
        # control timeout. Each vLLM TP rank owns its worker process.
        control_channels._TIMEOUT_SECONDS = 1200
        ports = extra["control_ports"]
        host = extra.get("control_advertise_host", "127.0.0.1")
        if "direct_private_base" in extra:
            from kvcr import InstanceEndpoint, ShardChannel

            instance = InstanceEndpoint(
                host,
                ports[0],
                extra["direct_private_base"],
                self.layout.tp_size,
                rank_local=extra.get("direct_rank_local", False),
            )
            self.control = ShardChannel(instance, rank)
        else:
            self.control = control_channels.ZmqPeerControlChannel(
                host, ports[rank], host
            )

        def inventory(event):
            if event.tier is not CacheTier.LOCAL_G2:
                raise RuntimeError("Unexpected direct inventory tier")
            self.inventory.append(
                dict(keys=list(event.keys), removed=event.removed, tier=event.tier.name)
            )

        def recovered_local(keys):
            # The scheduler process also restarts. Seed only its private
            # presence filter, in order before all new publications.
            self.inventory.append(
                dict(keys=keys, removed=False, tier="LOCAL_G2", recovered=True)
            )
            print(f"DIRECT_RECOVERED rank={rank} keys={len(keys)}", flush=True)

        arguments = (
            KVCRConfig(
                nixl_agent_name=self.agent,
                pool_layouts=self.layout.pool_layouts,
                enable_telemetry=True,
                operation_timeout_ms=30000,
                abandon_timeout_ms=60000,
                nixl_listen_port=0,
                startup_timeout_seconds=900,
            ),
            KVCRBindings(
                framework_control=self.control,
                key_adapter=Keys(),
                inventory_sink=inventory,
                recovered_local_keys=recovered_local
                if extra.get("direct_persistent")
                else None,
                stats_factory=OffloadingConnectorStats,
                on_resilience_event=self._resilience,
                # KVCR may signal from progress. Only this actor calls poll_completed.
                # Keep the timer for CUDA readiness, deadlines and unreleased pins.
                schedule_poll=self.wakeup.set,
            ),
            KVCRBackendConfigs(
                framework_regions=[RegionDescriptor(**r) for r in self.layout.regions],
                remote_fw_dram=RemoteFWDramOptions(
                    opportunistic_query=False,
                    eager_ctrl_connect=False,
                ),
            ),
            KVCRGuardConfig(
                kvcr_service_socket_path=extra["guard_socket_path"],
                guard_index=rank,
                compatibility_digest=extra["compatibility_digest"],
            ),
        )
        self.transport_proof["kvcr_create_begin_ns"] = time.monotonic_ns()
        return KVCR(*arguments)

    def _attest_transport(self):
        proof = self.transport_proof
        proof["kvcr_create_end_ns"] = time.monotonic_ns()
        progress = self.client._core._progress
        proof.update(
            nixl_initialized=(
                progress._ready.is_set()
                and progress._nixl_agent is not None
                and progress.nixl_agent_metadata is not None
            ),
            nixl_progress_tid=progress._thread.native_id,
            after_create=direct_transport_environment(),
        )
        if not proof["nixl_initialized"] or proof["after_create"] != proof["effective"]:
            raise RuntimeError("Direct Guard NIXL initialization or transport mismatch")

    def _proof(self):
        if not all(
            callable(getattr(self.client, name, None))
            for name in ("query_ready", "query_ready_observations")
        ):
            raise RuntimeError("Direct confirmed READY query APIs are not available")
        core = self.client._core
        rank = self.rank
        remote = core._remote_fw_dram
        if remote._framework_pinning or remote._options.opportunistic_query:
            raise RuntimeError("Direct requires Guard sources and confirmed queries")
        ready = dict(
            rank=rank,
            pid=os.getpid(),
            direct_mla_single=self.single,
            direct_rank_local=self.config.extra_config.get("direct_rank_local", False),
            guard_pool_bytes=sum(
                length for _, length, _ in core._local_dram._pools._regions.values()
            ),
            primary_host_data_bytes=0,
            framework_pinning=remote._framework_pinning,
            visibility=self.visibility.proof(),
        )
        paths = ["GPU->own Guard", "own Guard->GPU"]
        if self.single:
            paths.append(f"GPU->TP peers ({self.fanout_backend.upper()})")
        elif ready["direct_rank_local"]:
            paths.append("same-rank remote Guard->GPU")
        proof = dict(
            **ready,
            agent=self.agent,
            transport=self.transport_proof,
            remote_query_mode="source_confirmed_ready",
            opportunistic_query=False,
            primary_inventory_published=False,
            framework_region_mem_types=["VRAM"],
            direct_gpu_guard=True,
            gpu_regions=self.layout.regions,
            kv_group_tokens=[g.tokens_per_block for g in self.config.groups],
            group_ids=list(self.layout.group_ids),
            tokens_per_hash=self.config.cache.tokens_per_hash,
            router_hint_block_size=self.config.extra_config.get(
                "router_hint_block_size"
            ),
            metadata_endpoint=self.endpoint,
            data_paths=paths,
            adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        layout = dict(
            rank=rank,
            block_size_bytes=self.layout.page_bytes,
            gpu_block_count=self.layout.count,
            group_ids=self.layout.group_ids,
            framework_host_data_bytes=0,
        )
        run = Path(os.environ["DIRECT_RUN_DIR"])
        for name, data in (("option-a", proof), ("layout", layout)):
            (run / f"{name}-rank-{rank}.json").write_text(json.dumps(data) + "\n")
        _log(
            "DIRECT_READY",
            **ready,
            pools=len(self.layout.regions),
            page_bytes=self.layout.page_bytes,
            transport=self.transport_proof["effective"],
            nixl_initialized=self.transport_proof["nixl_initialized"],
        )

    def _stats(self, force=False):
        now = time.monotonic()
        if not force and now - self.last_stats < 1:
            return
        self.last_stats = now
        stats = self.client.get_stats()
        if self.pending_stats is None:
            self.pending_stats = stats
        elif stats is not None:
            self.pending_stats.aggregate(stats)

    def _take_stats(self):
        # Use vLLM's own counter, histogram and gauge aggregation. Rank-local
        # occupancy gauges need distinct labels when the scheduler merges them.
        if self.pending_stats is None:
            return []
        types, data = self.pending_stats.metric_sections()
        self.pending_stats = None
        rows = []
        for name, values in data.items():
            kind = types[name]
            occupancy = kind == "gauge" and name.rsplit(":", 1)[-1] == "kvcr_state"
            for labels, value in values.items():
                if occupancy and labels and labels[0].startswith("local_g2_"):
                    labels = (f"{labels[0]}:rank{self.rank}",)
                rows.append([name, kind, labels, value])
        return rows

    def _finish_request(self, request_id):
        # Never remove a hint while its last GPU transfer is in flight.
        if any(job.request_id == request_id for job in self.jobs.values()):
            self.finished_requests.add(request_id)
        else:
            self.client.discard_hint(request_id)
            self.finished_requests.discard(request_id)

    def _dispatch(self, message: Request, response: Response):
        request, keys = message.request_id, message.keys
        if message.kind == "query":
            try:
                statuses = self.client.query_ready(keys, request, timeout_ms=5000)
            except BufferError:
                # A full READY probe window is an advisory miss.
                response.statuses = [["MISS", None]] * len(keys)
                return
            response.statuses = [
                [s.name, t.name if t is not None else None] for s, t in statuses
            ]
            response.observations = self.client.query_ready_observations(keys, request)
        elif message.kind == "hint":
            self._submit_hint(message.hint, request)
        elif message.kind == "finish":
            try:
                if keys:
                    # KVCR refreshes only still-resident, committed rows.
                    self.client.align_sequence(keys, use_current_time=True)
            finally:
                self._finish_request(request)
        elif message.kind == "touch":
            self.client.align_sequence(keys, use_current_time=True)
        # Poll simply collects inventory and metrics in the same sequence.

    def _flush_replies(self, socket):
        for _ in range(min(self.POLL_BATCH, len(self._replies))):
            try:
                socket.send_multipart(self._replies[0], flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            self._replies.popleft()

    def _metadata(self, socket):
        self._flush_replies(socket)
        for _ in range(min(self.POLL_BATCH, self.MAX_REPLIES - len(self._replies))):
            try:
                frames = socket.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            if len(frames) != 2:
                continue
            identity, payload = frames
            try:
                message = msgspec.msgpack.decode(payload, type=Request)
            except msgspec.ValidationError as error:
                # A bad frame must neither kill the worker nor drain inventory.
                try:
                    sequence = msgspec.msgpack.decode(payload, type=MessageID)
                except msgspec.DecodeError:
                    continue
                reply = Response(sequence.id, error=str(error))
                self._replies.append([identity, msgspec.msgpack.encode(reply)])
                continue
            except msgspec.DecodeError:
                continue
            response = Response(message.id)
            try:
                self._dispatch(message, response)
            except Exception as error:
                response.error = f"{type(error).__name__}: {error}"
            self._stats()
            response.events, self.inventory = self.inventory, []
            response.stats = self._take_stats()
            self._replies.append([identity, msgspec.msgpack.encode(response)])
        self._flush_replies(socket)

    def _ingest(self):
        for _ in range(self.POLL_BATCH):
            try:
                job = self.incoming.get_nowait()
            except queue.Empty:
                break
            if job.job_id in self.jobs:
                raise ValueError("Duplicate live direct GPU job")
            self.jobs[job.job_id] = job
            if job.full_mapping is not None:
                self.load_order.append(job.job_id)
                job.stripes.extend(
                    stripes(job.full_mapping, self.stripe_limit, self.layout.tp_size)
                )

    def _launch(self):
        if not self.jobs or len(self.operation_jobs) >= self.MAX_OPERATIONS:
            return
        from kvcr.types import MemoryRef

        # Four GET admissions then one PUT when both kinds are ready.
        # Within a kind the OrderedDict rotation is round-robin across jobs.
        loads, stores = deque(), deque()
        for job in self.jobs.values():
            if job.unsent:
                (loads if job.kind == "load" else stores).append(job)
        while (loads or stores) and len(self.operation_jobs) < self.MAX_OPERATIONS:
            if stores and (self._load_streak >= 4 or not loads):
                job = stores.popleft()
                self._load_streak = 0
            else:
                job = loads.popleft()
                self._load_streak += 1
            if job.ready_ns is None:
                if not job.ready_event.query():
                    continue
                job.ready_ns = time.monotonic_ns()
                if job.hint is not None:
                    self._submit_hint(job.hint, job.request_id)
            limit = (
                self.stripe_limit if job.full_mapping is not None else self.chunk_limit
            )
            # A local hit can disappear before delivery. Do not let it fall
            # through to an unconfirmed pull under a neighboring key's hint.
            local = job.local_remaining
            keys = job.unsent[: min(limit, local) if local else limit]
            refs = {
                key: [
                    MemoryRef(
                        end_point_name=self.agent,
                        label=label,
                        element_index=job.mapping[key],
                    )
                    for label in self.layout.labels
                ]
                for key in keys
            }
            handle = (
                self.client.deposit(refs, expected_layout=list(self.layout.labels))
                if job.kind == "store"
                else self.client.deliver(refs, None if local else job.request_id)
            )
            if local:
                job.local_remaining -= len(keys)
            job.add_operation(handle, keys)
            del job.unsent[: len(keys)]
            self.operation_jobs[handle] = job
            self.jobs.move_to_end(job.job_id)

    def _advance_exchanges(self):
        # Native completions may arrive out of order. One executor per rank
        # redistributes in scheduler order while Guard reads later rows.
        while self.load_order:
            job = self.jobs[self.load_order[0]]
            if not job.ready_event.query():
                return
            while job.stripes:
                stripe = job.stripes[0]
                if not job.pending_keys.isdisjoint(stripe) or self.hazards.blocks(
                    stripe.values()
                ):
                    return
                self.visibility.complete_reads()
                job.stripes.popleft()
                job.exchanges.append(
                    self.executor.submit(
                        self.fanout.exchange,
                        job.job_id,
                        stripe,
                        bool(job.failed),
                        len(job.full_mapping),
                    )
                )
            # Avoid an extra poll interval on short restores.
            job.exchanges[-1].add_done_callback(lambda _: self.wakeup.set())
            self.load_order.popleft()

    def _poll(self):
        # KVCR delivers uncertain/quiesced callbacks before returning entries.
        for handle, entries in self.client.poll_completed():
            job = self.operation_jobs.get(handle)
            if job is None:
                raise RuntimeError("Unowned KVCR API completion")
            job.complete(handle, entries)
            if handle not in job.batches:
                del self.operation_jobs[handle]
        self._advance_exchanges()
        for job_id, job in list(self.jobs.items()):
            result = job.try_result(self.hazards, self.visibility)
            if result is None:
                continue
            _log(
                "DIRECT_JOB",
                rank=self.rank,
                kind=job.kind,
                job_id=job_id,
                requested=len(job.mapping),
                successful=job.successful,
                failed=len(job.failed),
                exchange_failed=job.exchange_failed,
                bytes=result.transfer_size,
                seconds=result.transfer_time,
                submit_ns=job.submitted_ns,
                cuda_ready_ns=job.ready_ns,
                first_api_ns=job.first_api_ns,
                last_api_ns=job.last_api_ns,
                cleanup_complete_ns=time.monotonic_ns(),
                peer_bytes=getattr(self.fanout, "nbytes", 0),
                peer_calls=getattr(self.fanout, "calls", 0),
            )
            self.completed.put(result)
            del self.jobs[job_id]
            if job.request_id in self.finished_requests:
                self._finish_request(job.request_id)

    def run(self):
        context = socket = None
        try:
            if self.device_setup is not None:
                self.device_setup()
            else:
                import torch

                torch.accelerator.set_device_index(self.layout.device_index)
            if self.visibility is None:
                self.visibility = GPUVisibility.for_device(self.layout.device_index)
            if self.client_factory is None:
                self.client = self._create_client()
                self._attest_transport()
            else:
                self.client = self.client_factory(self)
            if self.single:
                backend = os.getenv("DIRECT_MLA_FANOUT", "nccl")
                self.fanout_backend = backend
                if backend == "nixl":
                    from .nixl_peer import NixlFanout

                    self.fanout = NixlFanout(self.rank, self.layout)
                elif backend == "nccl":
                    self.fanout = Fanout(self.rank, self.layout)
                else:
                    raise ValueError("Unknown MLA redistribution backend")
                self.executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="mla"
                )
            if self.endpoint is None:
                self.endpoint = metadata_endpoint(self.config, self.rank)
            context = zmq.Context()
            socket = context.socket(zmq.ROUTER)
            socket.linger = 0
            socket.setsockopt(zmq.SNDHWM, 256)
            socket.setsockopt(zmq.RCVHWM, 256)
            socket.bind(self.endpoint)
            if self.client_factory is None:
                self._proof()
            self.ready.set()
            while not (
                self.stop_requested.is_set() and self.incoming.empty() and not self.jobs
            ):
                self._metadata(socket)
                self._ingest()
                self._poll()
                self._launch()
                self._stats()
                self.wakeup.wait(0.0005 if self.jobs else 0.002)
                self.wakeup.clear()
            self._stats(force=True)
        except BaseException:
            self.error = traceback.format_exc()
            self.ready.set()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True, cancel_futures=True)
            if self.client is not None:
                try:
                    if self.fanout is not None:
                        self.fanout.close()
                    self.client.close()
                    self.quiescent = True
                except BaseException:
                    # A failed startup can outlive the worker constructor.
                    # Hold registered GPU pages even if shutdown is never called.
                    _RETAINED_NONQUIESCENT_WORKERS.append(self)
                    self.error = (
                        (self.error or "") + "\nClose failed: " + traceback.format_exc()
                    )
            if self.control is not None and self.quiescent:
                self.control.close()
            if socket is not None:
                socket.close()
            if context is not None:
                context.term()


class DirectGuardWorker(OffloadingWorker):
    def __init__(self, config, kv_caches):
        self.config = config
        self.layout = PackedLayout(config, kv_caches)
        self.layout.wait_for_guard(config)
        self.rank = config.parallel.rank
        self.actor = DirectIOActor(config, self.layout)
        self._active = set()
        self._finished: dict[int, DirectResult] = {}
        self.actor.start()
        if not self.actor.ready.wait(950):
            self.actor.stop_requested.set()
            self.actor.wakeup.set()
            raise RuntimeError("Direct Guard initialization did not finish")
        self._check()

        self.overlap_nixl = (
            self.actor.single
            and self.actor.fanout_backend == "nixl"
            and os.getenv("DIRECT_ASYNC_NIXL") == "1"
        )
        self._load_deadlines = {}
        self._async_submitted = 0
        self._async_polled = 0
        self._async_across_polls = 0
        if self.overlap_nixl:
            self._report_async("start")

    def _report_async(self, phase):
        _log(
            "DIRECT_ASYNC_NIXL",
            rank=self.rank,
            phase=phase,
            submitted=self._async_submitted,
            outstanding=len(self._load_deadlines),
            polls_pending=self._async_polled,
            across_polls=self._async_across_polls,
        )

    def _check(self):
        if self.actor.error:
            raise RuntimeError("Direct Guard I/O actor failed:\n" + self.actor.error)
        if not self.actor.is_alive() and not self.actor.stop_requested.is_set():
            raise RuntimeError("Direct Guard I/O actor stopped unexpectedly")

    def _submit(self, job_id, kind, spec, gpu_spec):
        import torch

        self._check()
        if job_id in self._active or job_id in self._finished:
            raise ValueError("Duplicate direct GPU job ID")
        mapping = self.layout.map_indices(spec.keys, gpu_spec)
        if kind == "load" and len(set(mapping.values())) != len(mapping):
            raise ValueError("Duplicate GPU destination in Direct load")
        full_mapping = None
        if self.actor.single:
            if kind == "load":
                full_mapping = mapping
            mapping = {
                k: row
                for k, row in mapping.items()
                if owner(k, self.layout.tp_size) == self.rank
            }
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.layout.device_index))
        job = IOJob(
            job_id,
            kind,
            spec.request_id,
            mapping,
            ready,
            getattr(spec, "hint", None),
            self.layout.page_bytes,
            full_mapping=full_mapping,
        )
        if kind == "load" and getattr(spec, "local_only", ()):
            local = {spec.keys[i] for i in spec.local_only}
            job.unsent.sort(key=lambda key: key not in local)
            job.local_remaining = len(local.intersection(mapping))
        self.actor.incoming.put(job, timeout=5)
        self._active.add(job_id)
        self.actor.wakeup.set()
        return True

    def submit_store(self, job_id, src_spec, dst_spec):
        return self._submit(job_id, "store", dst_spec, src_spec)

    def submit_load(self, job_id, src_spec, dst_spec, expedited=False):
        accepted = self._submit(job_id, "load", src_spec, dst_spec)
        if self.overlap_nixl and not expedited:
            self._load_deadlines[job_id] = (time.monotonic() + 600, self._async_polled)
            self._async_submitted += 1
            if self._async_submitted == 1 or self._async_submitted % 128 == 0:
                self._report_async("submit")
        return accepted

    def _accept_result(self, result):
        self._active.remove(result.job_id)
        self._finished[result.job_id] = result
        pending = self._load_deadlines.pop(result.job_id, None)
        if pending is not None and self._async_polled > pending[1]:
            self._async_across_polls += 1

    def get_finished(self):
        self._check()
        while True:
            try:
                result = self.actor.completed.get_nowait()
            except queue.Empty:
                break
            self._accept_result(result)
        # Preserve the blocking path's watchdog. Never turn a timeout
        # into a completion or release pages with outstanding writes.
        if self._load_deadlines:
            self._async_polled += 1
            if time.monotonic() > next(iter(self._load_deadlines.values()))[0]:
                raise TimeoutError("NIXL restore did not complete within 600s")

        results = list(self._finished.values())
        self._finished.clear()
        return results

    def wait(self, job_ids):
        deadline = time.monotonic() + 600
        while self._active & job_ids:
            self._check()
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "GPU reuse fence still waits for direct KVCR completion/quiescence"
                )
            # The actor puts all completions on this queue. Wake on the
            # result itself, with a bounded wait to recheck thread failures.
            try:
                result = self.actor.completed.get(timeout=0.1)
            except queue.Empty:
                continue
            self._accept_result(result)

    def shutdown(self):
        if self.overlap_nixl:
            self._report_async("stop")
        self.actor.stop_requested.set()
        self.actor.wakeup.set()
        self.actor.join(120)
        if self.actor.is_alive() or not self.actor.quiescent:
            if self.actor not in _RETAINED_NONQUIESCENT_WORKERS:
                _RETAINED_NONQUIESCENT_WORKERS.append(self)
            raise RuntimeError(
                "Direct Guard shutdown retains GPU buffers until native quiescence"
            )
        self._check()
