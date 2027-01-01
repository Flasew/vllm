# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One thread owns the KVCR client. vLLM retains pages until jobs complete."""

import os
import queue
import threading
import time
import traceback
import uuid
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor

import msgspec
import zmq

from vllm.v1.kv_offload.base import (
    DevicePointers,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)

from . import placement
from .jobs import GPUHazards, IOJob
from .layout import GPUVisibility, PackedLayout
from .metadata import (
    LOCAL,
    MISS,
    PENDING,
    REMOTE,
    MessageID,
    Request,
    Response,
    metadata_endpoint,
)
from .placement import DIRECT_TRANSPORT, owner, rank_devices, router_hash, stripes

# Never release GPU registrations while native DMA could still reach them.
_RETAINED_NONQUIESCENT_WORKERS = set()


def encode_rows(rows, candidates=None):
    """Validate native status/tier pairs before putting them on the wire."""
    from kvcr.types import CacheTier, QueryStatus

    if not rows:
        return []
    hit, miss = QueryStatus.HIT, QueryStatus.MISS
    local = CacheTier.LOCAL_G2
    # KVCR reuses immutable pairs. Compare with the first row by identity when possible.
    first = rows[0]
    if first == (hit, local) and rows.count(first) == len(rows):
        return [LOCAL] * len(rows)
    if first == (miss, None) and rows.count(first) == len(rows):
        return [MISS] * len(rows)

    result = []
    for status, tier in rows:
        if status is hit and tier is local:
            result.append(LOCAL)
        elif status is miss and tier is None:
            result.append(MISS)
        elif status is QueryStatus.FETCHING and tier is local:
            result.append(PENDING)
        elif (
            candidates is not None
            and status is QueryStatus.FETCHABLE
            and tier is CacheTier.REMOTE_G2
        ):
            candidates.append(len(result))
            result.append(PENDING)
        else:
            raise ValueError("Invalid Guard query status or tier")
    return result


class Keys:
    encode_to_router = staticmethod(router_hash)


def _recovery_policy():
    # Import only after binding this worker's NIC. Guard replays admissions
    # synchronously during construction, before normal inventory events.
    from kvcr.policy import LRUPolicy
    from kvcr.types import CacheTier

    class RecoveryLRU(LRUPolicy):
        def __init__(self):
            self.recovered = []

        def on_ingest(self, meta, source):
            if self.recovered is not None and source is CacheTier.LOCAL_G2:
                try:
                    self.recovered.append(meta.block_key)
                except Exception:
                    # KVCR logs policy errors and continues with the pool.
                    self.recovered = None
                    raise

    return RecoveryLRU()


class DirectIOActor(threading.Thread):
    """Serialize metadata, inventory updates, and transfer submissions."""

    MAX_OPERATIONS = 16
    POLL_BATCH = 16

    def __init__(self, config, layout, *, visibility=None):
        super().__init__(name="kvcr-direct-io", daemon=True)
        self.rank = config.parallel.rank
        self.config, self.layout = config, layout
        extra = config.extra_config
        self.single = (
            extra.get("direct_mla_single", False) and config.parallel.tp_size > 1
        )
        self.chunk_limit = int(extra.get("direct_keys_per_operation", 256))
        if not 1 <= self.chunk_limit <= 4096:
            raise ValueError("Invalid direct keys-per-operation bound")
        self.stripe_limit = min(self.chunk_limit, 64)
        self.labels = list(layout.labels)
        self.agent = "KVCR-DIRECT-" + uuid.uuid4().hex
        self.hazards = GPUHazards(self.agent, layout.labels)
        self.visibility = visibility
        self.ready = threading.Event()
        self.stop_requested = threading.Event()
        self.wakeup = threading.Event()
        # The model thread must not wait for the actor. MAX_OPERATIONS
        # limits active transfers, not submissions in a scheduler step.
        self.incoming = queue.SimpleQueue()
        self.completed = queue.SimpleQueue()
        self.error = None
        self.quiescent = False
        self.control = self.client = self.executor = self.fanout = None
        self.inventory = []
        self._reply = None
        self.finished_requests = set()
        self.jobs = OrderedDict()
        self.operation_jobs = {}
        self.probes = {}
        self.peer_reads = {}
        self.peer_ttl = extra.get("metadata_status_ttl_ms", 5000) / 1000
        self.load_order = deque()
        self._load_streak = 0

    def _create_client(self):
        # The TP worker owns its process. Bind its NIC before importing NIXL.
        extra, rank = self.config.extra_config, self.rank
        devices = rank_devices(self.layout.tp_size)
        os.environ["UCX_NET_DEVICES"] = devices[
            rank if extra.get("direct_rank_nics") else 0
        ]
        if any(os.getenv(k) != v for k, v in DIRECT_TRANSPORT.items()):
            raise RuntimeError("Direct Guard requires single-rail UCX transport")

        import kvcr
        from kvcr import config as kc
        from kvcr.runtime import control_channels
        from kvcr.types import CacheTier, RegionDescriptor

        # Registering large Guard pools can exceed the socket default.
        control_channels._TIMEOUT_SECONDS = 1200
        ports = extra["control_ports"]
        host = extra.get("control_advertise_host", "127.0.0.1")
        if placement.rank_ports(extra):
            self.control = kvcr.ZmqPeerControlChannel(
                host, ports[0], host, rank=rank, group_size=self.layout.tp_size
            )
        else:
            self.control = kvcr.ZmqPeerControlChannel(host, ports[rank], host)

        def inventory(event):
            if event.tier is not CacheTier.LOCAL_G2:
                raise RuntimeError("Unexpected direct inventory tier")
            self.inventory.append(
                dict(keys=list(event.keys), removed=event.removed, tier=event.tier.name)
            )

        policy = _recovery_policy() if extra.get("direct_persistent") else None
        client = kvcr.KVCR(
            kc.KVCRConfig(
                self.agent,
                self.layout.pool_layouts,
                operation_timeout_ms=30000,
                abandon_timeout_ms=60000,
                nixl_listen_port=0,
                startup_timeout_seconds=900,
            ),
            kvcr.KVCRBindings(
                framework_control=self.control,
                key_adapter=Keys(),
                inventory_sink=inventory,
                policy=policy,
                on_resilience_event=self.hazards.observe,
                schedule_poll=self.wakeup.set,
            ),
            kc.KVCRBackendConfigs(
                framework_regions=[RegionDescriptor(**r) for r in self.layout.regions],
                remote_fw_dram=kc.RemoteFWDramOptions(
                    opportunistic_query=False, eager_ctrl_connect=False
                ),
            ),
            kc.KVCRGuardConfig(
                extra["guard_socket_path"], rank, extra["compatibility_digest"]
            ),
        )
        if policy is not None:
            keys, policy.recovered = policy.recovered, None
            if keys is None or keys:
                self.inventory.insert(
                    0, dict(keys=keys, removed=False, tier="LOCAL_G2", recovered=True)
                )
        return client

    def _query(self, request, keys, reply, peer=None):
        if not peer:
            reply.statuses = encode_rows(self.client.query(keys, None))
            return
        # FETCHABLE only reflects a hint. Probe the actual rank and layout
        # asynchronously, so a silent peer cannot stall other scheduler IPC.
        candidates = []
        rows = self.client.query(keys, request)
        statuses = reply.statuses = encode_rows(rows, candidates)
        if reads := self.peer_reads.get(request):
            # A prefetch can make a previously probed page local between retries.
            for key, status in zip(keys, statuses, strict=True):
                if status == LOCAL:
                    reads.pop(key, None)
        if peer == "only":
            statuses[:] = [MISS] * len(statuses)
        if not candidates:
            return
        reads = self.peer_reads.setdefault(request, {})
        now = time.monotonic()
        deadline = now + self.peer_ttl
        pending = []
        for i in candidates:
            key = keys[i]
            status, expires = reads.get(key, (None, deadline))
            if now >= expires and status != REMOTE:
                statuses[i] = MISS
            elif status is not None and now < expires:
                statuses[i] = status
                if status == REMOTE:
                    reply.peer_expiry = min(reply.peer_expiry or expires, expires)
            elif len(self.probes) >= self.MAX_OPERATIONS:
                # Retry short bursts of backpressure without extending the wait.
                reads[key] = None, expires if status is None else deadline
                statuses[i] = PENDING
            else:
                pending.append(key)
                statuses[i] = PENDING
                reads[key] = PENDING, deadline
        if pending:
            handle = self.client.probe(pending, request, expected_layout=self.labels)
            self.probes[handle] = request, pending, deadline

    def _dispatch(self, message: Request, response: Response):
        request, keys = message.request_id, message.keys
        if message.kind == "query":
            self._query(request, keys, response, message.peer)
        elif message.kind == "hint":
            from kvcr.hints.dispatcher import decode_hint_envelope

            hint = decode_hint_envelope(msgspec.msgpack.encode(message.hint))
            self.client.submit_hint(hint, request)
        elif message.kind in ("touch", "finish"):
            try:
                if keys:
                    self.client.align_sequence(keys, use_current_time=True)
            finally:
                if message.kind == "finish":
                    self.finished_requests.add(request)

    def _respond(self, payload):
        try:
            message = msgspec.msgpack.decode(payload, type=Request)
        except msgspec.DecodeError as exc:
            sequence = msgspec.msgpack.decode(payload, type=MessageID)
            return Response(sequence.id, error=str(exc))
        reply = Response(message.id)
        try:
            self._dispatch(message, reply)
        except Exception as exc:
            reply.error = f"{type(exc).__name__}: {exc}"
        reply.events, self.inventory = self.inventory, []
        return reply

    def _metadata(self, socket):
        for _ in range(self.POLL_BATCH):
            try:
                if self._reply is None:
                    frames = socket.recv_multipart(flags=zmq.NOBLOCK)
                    if len(frames) != 2:
                        continue
                    identity, payload = frames
                    try:
                        reply = self._respond(payload)
                    except msgspec.DecodeError:
                        continue  # No usable request ID.
                    self._reply = [identity, msgspec.msgpack.encode(reply)]
                socket.send_multipart(self._reply, flags=zmq.NOBLOCK)
            except zmq.Again:
                break  # Retain the encoded reply for the next pass.
            except zmq.ZMQError as exc:
                # A scheduler can shut down while we service its last poll.
                if exc.errno != zmq.EHOSTUNREACH or self._reply is None:
                    raise
            self._reply = None

    def _ingest(self):
        # Prioritize urgent loads in this snapshot. Later arrivals wait one pass.
        for _ in range(self.incoming.qsize()):
            job = self.incoming.get_nowait()
            if job.kind == "load" and (reads := self.peer_reads.get(job.request_id)):
                # Group sources before chunking to avoid one remote read per
                # chunk when local rows fill all but one slot.
                job.unsent.sort(key=reads.__contains__, reverse=True)
            self.jobs[job.job_id] = job
            if job.full_mapping is not None:
                self.load_order.append(job)
                job.stripes.extend(
                    stripes(job.full_mapping, self.stripe_limit, self.layout.tp_size)
                )

    def _peer_batch(self, job, keys, reads):
        # A request ID enables remote delivery for the whole batch. Keep
        # local rows separate even if an eviction races the load.
        from kvcr.types import CacheTier, QueryStatus

        now = time.monotonic()
        remote = []
        for key in keys:
            entry = reads.get(key)
            if entry is None:
                break
            if entry[0] != REMOTE or now >= entry[1]:
                return [], None
            remote.append(key)
        if not remote:
            return keys, None
        # A failed hint can change KVCR's selected route. Recheck the local
        # metadata before submission, without another round trip to the peer.
        rows = self.client.query(remote, job.request_id)
        if rows.count((QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)) != len(remote):
            return [], None
        return remote, job.request_id

    def _launch(self):
        if not self.jobs or len(self.operation_jobs) >= self.MAX_OPERATIONS:
            return
        from kvcr.types import MemoryRefBatch

        # Four GETs per PUT under load. Rotate jobs within each class.
        urgent, loads, stores = deque(), deque(), deque()
        for job in self.jobs.values():
            if not job.unsent or not job.ready():
                continue
            if job.expedited:
                urgent.append(job)
            else:
                (loads if job.kind == "load" else stores).append(job)
        while (urgent or loads or stores) and len(
            self.operation_jobs
        ) < self.MAX_OPERATIONS:
            if stores and (self._load_streak >= 4 or not (urgent or loads)):
                job = stores.popleft()
                self._load_streak = 0
            else:
                job = (urgent or loads).popleft()
                self._load_streak += 1
            limit = (
                self.stripe_limit if job.full_mapping is not None else self.chunk_limit
            )
            keys = job.unsent[:limit]
            source = None
            if job.kind == "load" and (reads := self.peer_reads.get(job.request_id)):
                keys, source = self._peer_batch(job, keys, reads)
                if not keys:
                    # Earlier submissions still own their destinations.
                    job.failed = True
                    job.pending_keys.difference_update(job.unsent)
                    job.unsent.clear()
                    continue
            refs = MemoryRefBatch(
                end_point_name=self.agent,
                keys=keys,
                labels=self.labels,
                element_indices=[job.mapping[key] for key in keys],
            )
            if job.kind == "store":
                handle = self.client.deposit(refs, expected_layout=self.labels)
            else:
                handle = self.client.deliver(refs, request_id=source)
            del job.unsent[: len(keys)]
            if handle in self.operation_jobs:
                raise RuntimeError("KVCR reused a live operation handle")
            self.operation_jobs[handle] = job, set(keys)
            self.jobs.move_to_end(job.job_id)
            if job.unsent and job.expedited:
                urgent.append(job)
            elif job.unsent and job.kind == "store" and (urgent or loads):
                stores.append(job)

    def _advance_exchanges(self):
        # Redistribute in scheduler order even when native batches finish out of order.
        while self.load_order:
            job = self.load_order[0]
            if not job.ready():
                return
            while job.stripes:
                stripe = job.stripes[0]
                if not job.pending_keys.isdisjoint(stripe) or self.hazards.blocks(
                    stripe.values()
                ):
                    return
                self.visibility.complete_reads()
                future = self.executor.submit(
                    self.fanout.exchange,
                    job.job_id,
                    stripe,
                    job.failed,
                    len(job.full_mapping),
                )
                job.exchanges.append(future)
                job.stripes.popleft()
            job.exchanges[-1].add_done_callback(lambda _: self.wakeup.set())
            self.load_order.popleft()

    def _poll(self):
        for handle, entries in self.client.poll_completed():
            if handle in self.probes:
                request, keys, deadline = self.probes.pop(handle)
                reads = self.peer_reads.get(request)
                if reads is not None:
                    timely = time.monotonic() < deadline
                    for key in keys:
                        if reads.get(key) != (PENDING, deadline):
                            continue
                        ok = timely and key in entries and entries[key].success
                        reads[key] = REMOTE if ok else MISS, deadline
                continue
            job, remaining = self.operation_jobs[handle]
            if not remaining.issuperset(entries):
                raise ValueError("Unknown/duplicate native completion key")
            job.failed |= any(not item.success for item in entries.values())
            remaining.difference_update(entries)
            job.pending_keys.difference_update(entries)
            if not remaining:
                del self.operation_jobs[handle]
        self._advance_exchanges()
        for job_id, job in list(self.jobs.items()):
            result = job.try_result(self.hazards, self.visibility)
            if result is not None:
                self.completed.put(result)
                del self.jobs[job_id]
        # A finish can overtake a GPU job on the other queue.
        if self.finished_requests and self.incoming.empty():
            live = {job.request_id for job in self.jobs.values()}
            for request in self.finished_requests - live:
                self.client.discard_hint(request)
                self.peer_reads.pop(request, None)
            self.finished_requests.intersection_update(live)

    def run(self):
        try:
            import torch

            torch.accelerator.set_device_index(self.layout.device_index)
            if self.visibility is None:
                self.visibility = GPUVisibility.for_device(self.layout.device_index)
            self.client = self._create_client()
            if self.single:
                from .nixl_peer import NixlFanout

                self.fanout = NixlFanout(self.rank, self.layout)
                self.executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="mla"
                )
            with zmq.Context() as context, context.socket(zmq.ROUTER) as socket:
                socket.linger = 0
                # Otherwise ROUTER silently drops a reply when its queue fills.
                socket.router_mandatory = True
                socket.sndhwm = socket.rcvhwm = 256
                socket.bind(metadata_endpoint(self.config, self.rank))
                self.ready.set()
                while (
                    not self.stop_requested.is_set()
                    or not self.incoming.empty()
                    or self.jobs
                ):
                    self._metadata(socket)
                    self._ingest()
                    self._poll()
                    self._launch()
                    self.wakeup.wait(0.0005 if self.jobs else 0.002)
                    self.wakeup.clear()
        except BaseException:
            self.error = traceback.format_exc()
            self.ready.set()
        finally:
            try:
                if self.executor is not None:
                    self.executor.shutdown(wait=True, cancel_futures=True)
                if self.fanout is not None:
                    self.fanout.close()
                if self.client is not None:
                    self.client.close()
                    self.quiescent = True
            except BaseException:
                self.error = (
                    (self.error or "") + "\nClose failed: " + traceback.format_exc()
                )
            if not self.quiescent:
                _RETAINED_NONQUIESCENT_WORKERS.add(self)


class DirectGuardWorker(OffloadingWorker):
    def __init__(self, config, kv_caches):
        self.config = config
        self.rank = config.parallel.rank
        self.layout = PackedLayout(config, kv_caches)
        self.layout.wait_for_guard(config)
        self.actor = DirectIOActor(config, self.layout)
        self._active: dict[int, tuple[bool, float]] = {}  # synchronous, deadline
        self._finished = {}
        self.wait_for_fanout = (
            self.actor.single and os.getenv("DIRECT_ASYNC_NIXL") != "1"
        )
        self.actor.start()
        if not self.actor.ready.wait(950):
            self.actor.stop_requested.set()
            self.actor.wakeup.set()
            raise RuntimeError("Direct Guard initialization did not finish")
        self._check()

    def _check(self):
        if self.actor.error:
            raise RuntimeError("Direct Guard I/O actor failed:\n" + self.actor.error)
        if not self.actor.is_alive() and not self.actor.stop_requested.is_set():
            raise RuntimeError("Direct Guard I/O actor stopped unexpectedly")

    def _submit(self, job_id, kind, spec, gpu_spec, expedited=False):
        import torch

        self._check()
        if job_id in self._active or job_id in self._finished:
            raise ValueError("Duplicate direct GPU job ID")
        # All destinations may already be hashed by the time vLLM allocates
        # them. Acknowledge the empty job on every rank without a fanout.
        if kind == "load" and not spec.keys:
            if (
                gpu_spec.group_block_counts != (0,)
                or gpu_spec.ptrs.size
                or gpu_spec.sizes.size
            ):
                raise ValueError("Empty Direct load has GPU destinations")
            self._finished[job_id] = TransferResult(job_id, True)
            return
        mapping = self.layout.map_indices(spec.keys, gpu_spec)
        if kind == "load" and len(set(mapping.values())) != len(mapping):
            raise ValueError("Duplicate GPU destination in Direct load")
        full_mapping = mapping if self.actor.single and kind == "load" else None
        if self.actor.single:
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
            self.layout.page_bytes,
            full_mapping,
            expedited=expedited,
        )
        self.actor.incoming.put(job)
        self._active[job_id] = (expedited, job.submitted + 600)
        self.actor.wakeup.set()

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        self._submit(job_id, "store", dst_spec, device_ptrs)
        return True

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        self._submit(job_id, "load", src_spec, device_ptrs, expedited)
        return True

    def _collect(self, timeout=0):
        try:
            result = self.actor.completed.get(timeout=timeout)
        except queue.Empty:
            # Drain completions first. A timeout must never release a GPU page.
            if self._active and time.monotonic() > next(iter(self._active.values()))[1]:
                raise TimeoutError(
                    "Guard transfer did not complete within 600s"
                ) from None
            return False
        # A synchronous job runs in this step. Reporting failure in
        # get_finished() would let the model consume an unfilled page.
        expedited, _ = self._active.pop(result.job_id)
        if expedited and not result.success:
            raise RuntimeError(f"Guard synchronous load {result.job_id} failed")
        self._finished[result.job_id] = result
        return True

    def get_finished(self):
        self._check()
        while self._collect():
            pass
        results, self._finished = self._finished, {}
        return list(results.values())

    def wait(self, job_ids: set[int]) -> None:
        while not self._active.keys().isdisjoint(job_ids):
            self._check()
            self._collect(timeout=0.1)

    # Guard reports completion on the host. Fence page reuse before compute.
    make_compute_wait = wait

    def shutdown(self):
        self.actor.stop_requested.set()
        self.actor.wakeup.set()
        self.actor.join(120)
        if self.actor.is_alive() or not self.actor.quiescent:
            _RETAINED_NONQUIESCENT_WORKERS.add(self.actor)
            raise RuntimeError(
                "Direct Guard retains GPU buffers until native quiescence"
            )
        self._check()
