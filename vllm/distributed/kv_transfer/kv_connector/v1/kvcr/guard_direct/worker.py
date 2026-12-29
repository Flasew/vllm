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

from vllm.v1.kv_offload.base import OffloadingWorker, TransferResult

from .jobs import GPUHazards, IOJob
from .layout import GPUVisibility, PackedLayout
from .metadata import MessageID, Request, Response, metadata_endpoint
from .placement import owner, rank_devices, router_hash, stripes

# Never release GPU registrations while native DMA could still reach them.
_RETAINED_NONQUIESCENT_WORKERS = set()
DIRECT_TRANSPORT = dict(
    UCX_TLS="rc,cuda_copy",
    UCX_MAX_RMA_RAILS="1",
    NIXL_UCX_SGL_ENABLE="1",
    KVCR_NVTX_LEVEL="off",
)


class Keys:
    encode_to_router = staticmethod(router_hash)


class DirectIOActor(threading.Thread):
    """Serialize metadata, inventory updates, and transfer submissions."""

    MAX_OPERATIONS = 16
    POLL_BATCH = 16
    MAX_REPLIES = 1024
    MAX_PROBES = 128

    def __init__(self, config, layout, *, visibility=None):
        super().__init__(name="kvcr-direct-io", daemon=True)
        self.rank = config.parallel.rank
        self.config, self.layout = config, layout
        extra = config.extra_config
        self.single = extra.get("direct_mla_single", False)
        self.chunk_limit = int(extra.get("direct_keys_per_operation", 256))
        if not 1 <= self.chunk_limit <= 4096:
            raise ValueError("Invalid direct keys-per-operation bound")
        self.stripe_limit = min(self.chunk_limit, 64)
        self.agent = "KVCR-DIRECT-" + uuid.uuid4().hex
        self.hazards = GPUHazards(self.agent, layout.labels)
        self.visibility = visibility
        self.ready = threading.Event()
        self.stop_requested = threading.Event()
        self.wakeup = threading.Event()
        self.incoming = queue.Queue(maxsize=256)
        self.completed = queue.SimpleQueue()
        self.error = None
        self.quiescent = False
        self.control = self.client = self.executor = self.fanout = None
        self.inventory = []
        self._replies = deque()
        self.finished_requests = set()
        self.jobs = OrderedDict()
        self.operation_jobs = {}
        self._probe_jobs = {}
        # Per hint scope and key, keep (pending handle, expiry, confirmation).
        self._probe_rows = {}
        self._probe_ttl = extra.get("metadata_status_ttl_ms", 5000) / 1000
        self._probe_key_limit = int(extra.get("metadata_max_keys_per_request", 65536))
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
        from kvcr import api
        from kvcr import config as kc
        from kvcr.runtime import control_channels
        from kvcr.types import CacheTier, RegionDescriptor

        # Registering large Guard pools can exceed the socket default.
        control_channels._TIMEOUT_SECONDS = 1200
        ports = extra["control_ports"]
        host = extra.get("control_advertise_host", "127.0.0.1")
        if "direct_private_base" in extra:
            from kvcr.runtime.instance import InstanceEndpoint, ShardChannel

            instance = InstanceEndpoint(
                host,
                ports[0],
                extra["direct_private_base"],
                self.layout.tp_size,
                rank_local=extra.get("direct_rank_local", False),
            )
            self.control = ShardChannel(instance, rank)
        else:
            self.control = kvcr.ZmqPeerControlChannel(host, ports[rank], host)

        def inventory(event):
            if event.tier is not CacheTier.LOCAL_G2:
                raise RuntimeError("Unexpected direct inventory tier")
            self.inventory.append(
                dict(keys=list(event.keys), removed=event.removed, tier=event.tier.name)
            )

        def recovered(keys):
            # Seed the restarted scheduler before any subsequent publications.
            self.inventory.append(
                dict(keys=keys, removed=False, tier="LOCAL_G2", recovered=True)
            )

        # The earlier Guard draft put the recovery callback on KVCRBindings.
        bindings_cls = getattr(api, "GuardBindings", api.KVCRBindings)
        return kvcr.KVCR(
            kc.KVCRConfig(
                self.agent,
                self.layout.pool_layouts,
                operation_timeout_ms=30000,
                abandon_timeout_ms=60000,
                nixl_listen_port=0,
                startup_timeout_seconds=900,
            ),
            bindings_cls(
                framework_control=self.control,
                key_adapter=Keys(),
                inventory_sink=inventory,
                recovered_local_keys=recovered
                if extra.get("direct_persistent")
                else None,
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

    def _query(self, request, keys, reply):
        from kvcr.hints import readiness
        from kvcr.types import QueryStatus

        # A prefetch can import a key with a different set of pieces.
        rows = self._probe_rows.get(request)
        scope = request if rows is not None else None
        layout = list(self.layout.labels)
        if hasattr(readiness, "query_blocks"):
            statuses = readiness.query_blocks(self.client, keys, scope, layout)
        else:
            # Older Direct builds carry layout checks on the client itself.
            statuses = self.client.query(keys, scope, expected_layout=layout)
        # Share common wire rows within this reply. Replace whole rows
        # below so that duplicate keys and mixed batches remain independent.
        local, absent = ["HIT", "LOCAL_G2"], ["MISS", None]
        hit, miss = QueryStatus.HIT, QueryStatus.MISS
        uniform = statuses and statuses.count(statuses[0]) == len(statuses)
        if uniform:
            state, tier = statuses[0]
            reply.statuses = [[state.name, tier.name if tier else None]] * len(statuses)
        else:
            reply.statuses = [
                local if s is hit else absent if s is miss else [s.name, t.name]
                for s, t in statuses
            ]
        remote = ["FETCHABLE", "REMOTE_G2"]
        if rows is None or remote not in reply.statuses:
            return

        reply.observations = [None] * len(keys)
        waiting = ["FETCHING", "REMOTE_G2"]
        if uniform and not rows:
            # First remote prefix. Coalesce in order, without one list per key.
            new = list(dict.fromkeys(keys))
            self._submit_probes(request, rows, new)
            reply.statuses = [waiting if key in rows else absent for key in keys]
            return

        now = time.monotonic()
        needed = {}
        for i, (key, status) in enumerate(zip(keys, reply.statuses, strict=True)):
            if status != remote:
                continue
            reply.statuses[i] = absent
            handle, deadline, proof = rows.get(key, (None, 0, None))
            if handle is not None:
                if now < deadline:
                    reply.statuses[i] = waiting
            elif now >= deadline:
                rows.pop(key, None)
                needed.setdefault(key, []).append(i)
            elif proof:
                reply.observations[i] = proof
                if proof["status"] == "FETCHABLE":
                    reply.statuses[i] = remote
        if needed:
            self._submit_probes(request, rows, list(needed))
            for key, positions in needed.items():
                if key in rows:
                    for i in positions:
                        reply.statuses[i] = waiting

    def _submit_probes(self, request, rows, new):
        from kvcr.hints import readiness

        # Never hold up ordered metadata replies behind a stalled peer.
        for start in range(0, len(new), 256):
            batch = new[start : start + 256]
            if (
                len(self._probe_jobs) >= self.MAX_PROBES
                or len(rows) + len(batch) > self._probe_key_limit
            ):
                break
            deadline = time.monotonic() + 5.0
            try:
                layout = list(self.layout.labels)
                if hasattr(readiness, "probe_blocks"):
                    handle, proofs = readiness.probe_blocks(
                        self.client, batch, request, layout
                    )
                else:
                    handle = self.client.probe(
                        batch, request_id=request, expected_layout=layout, confirm=True
                    )
                    proofs = None
            except BufferError:
                break
            if handle in self._probe_jobs or handle in self.operation_jobs:
                raise RuntimeError("KVCR reused a live operation handle")
            self._probe_jobs[handle] = request, set(batch), proofs
            for key in batch:
                rows[key] = handle, deadline, None

    def _finish_request(self, request_id):
        self._probe_rows.pop(request_id, None)
        # A finish frame can overtake an accepted GPU job on the other queue.
        if self.incoming.empty() and all(
            job.request_id != request_id for job in self.jobs.values()
        ):
            self.client.discard_hint(request_id)
            self.finished_requests.discard(request_id)
        else:
            self.finished_requests.add(request_id)

    def _dispatch(self, message: Request, response: Response):
        request, keys = message.request_id, message.keys
        if message.kind == "query":
            self._query(request, keys, response)
        elif message.kind == "hint":
            from kvcr.hints import readiness
            from kvcr.hints.dispatcher import decode_hint_envelope
            from kvcr.types import OpEntryResult

            hint = decode_hint_envelope(msgspec.msgpack.encode(message.hint))
            self.client.submit_hint(hint, request)
            can_probe = hasattr(readiness, "probe_blocks") or hasattr(
                OpEntryResult, "confirmation"
            )
            if can_probe and len(self._probe_rows) < self.MAX_PROBES:
                self._probe_rows[request] = {}
        elif message.kind in ("touch", "finish"):
            try:
                if keys:
                    self.client.align_sequence(keys, use_current_time=True)
            finally:
                if message.kind == "finish":
                    self._finish_request(request)

    def _metadata(self, socket):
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
            except msgspec.DecodeError as exc:
                # Reject malformed messages without draining inventory.
                try:
                    sequence = msgspec.msgpack.decode(payload, type=MessageID)
                except msgspec.DecodeError:
                    continue
                reply = Response(sequence.id, error=str(exc))
            else:
                reply = Response(message.id)
                try:
                    self._dispatch(message, reply)
                except Exception as exc:
                    reply.error = f"{type(exc).__name__}: {exc}"
                reply.events, self.inventory = self.inventory, []
            self._replies.append([identity, msgspec.msgpack.encode(reply)])
        for _ in range(min(self.POLL_BATCH, len(self._replies))):
            try:
                socket.send_multipart(self._replies[0], flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            self._replies.popleft()

    def _ingest(self):
        for _ in range(self.POLL_BATCH):
            try:
                job = self.incoming.get_nowait()
            except queue.Empty:
                break
            self.jobs[job.job_id] = job
            if job.full_mapping is not None:
                self.load_order.append(job)
                job.stripes.extend(
                    stripes(job.full_mapping, self.stripe_limit, self.layout.tp_size)
                )

    def _launch(self):
        if not self.jobs or len(self.operation_jobs) >= self.MAX_OPERATIONS:
            return
        from kvcr.types import MemoryRef

        # Four GETs per PUT under load. Rotate jobs within each class.
        loads, stores = deque(), deque()
        for job in self.jobs.values():
            if job.unsent and job.ready():
                (loads if job.kind == "load" else stores).append(job)
        while (loads or stores) and len(self.operation_jobs) < self.MAX_OPERATIONS:
            if stores and (self._load_streak >= 4 or not loads):
                job = stores.popleft()
                self._load_streak = 0
            else:
                job = loads.popleft()
                self._load_streak += 1
            limit = (
                self.stripe_limit if job.full_mapping is not None else self.chunk_limit
            )
            # A local hit that disappears must not inherit a remote hint.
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
            if job.kind == "store":
                handle = self.client.deposit(
                    refs, expected_layout=list(self.layout.labels)
                )
            else:
                handle = self.client.deliver(refs, None if local else job.request_id)
            if local:
                job.local_remaining -= len(keys)
            del job.unsent[: len(keys)]
            if handle in self.operation_jobs or handle in self._probe_jobs:
                raise RuntimeError("KVCR reused a live operation handle")
            self.operation_jobs[handle] = job, set(keys)
            self.jobs.move_to_end(job.job_id)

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
            if handle in self._probe_jobs:
                scope, pending, proofs = self._probe_jobs[handle]
                rows = self._probe_rows.get(scope, {})
                now = time.monotonic()
                for key, result in entries.items():
                    pending.remove(key)
                    row = rows.get(key)
                    if row is None or row[0] != handle:
                        continue  # The request finished or was replaced.
                    proof = result.confirmation if proofs is None else proofs.get(key)
                    expected = "FETCHABLE" if result.success else "MISS"
                    if now >= row[1] or not proof or proof.get("status") != expected:
                        rows[key] = None, float("inf"), None
                        continue
                    deadline = min(
                        row[1],
                        proof["valid_until_monotonic"],
                        proof["observed_at_monotonic"] + self._probe_ttl,
                    )
                    rows[key] = None, deadline, proof
                if not pending:
                    del self._probe_jobs[handle]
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
        if self.finished_requests and self.incoming.empty():
            live = {job.request_id for job in self.jobs.values()}
            for request in self.finished_requests - live:
                self.client.discard_hint(request)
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
        self._active = set()
        self._finished = {}
        self._load_deadlines = {}
        self.overlap_nixl = self.actor.single and os.getenv("DIRECT_ASYNC_NIXL") == "1"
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
        if kind == "load" and spec.stale:
            if expedited:
                # Synchronous loads run in this step and cannot recompute.
                raise RuntimeError("Guard grant expired before synchronous load")
            self._finished[job_id] = TransferResult(job_id, False)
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
        )
        if kind == "load" and getattr(spec, "local_only", ()):
            local = {spec.keys[i] for i in spec.local_only}
            job.unsent.sort(key=lambda key: key not in local)
            job.local_remaining = len(local.intersection(mapping))
        self.actor.incoming.put(job, timeout=5)
        self._active.add(job_id)
        self.actor.wakeup.set()
        if kind == "load" and self.overlap_nixl and not expedited:
            self._load_deadlines[job_id] = time.monotonic() + 600

    def submit_store(self, job_id, src_spec, dst_spec):
        self._submit(job_id, "store", dst_spec, src_spec)
        return True

    def submit_load(self, job_id, src_spec, dst_spec, expedited=False):
        self._submit(job_id, "load", src_spec, dst_spec, expedited)
        return True

    def _collect(self, timeout=0):
        try:
            result = self.actor.completed.get(timeout=timeout)
        except queue.Empty:
            return False
        self._active.remove(result.job_id)
        self._finished[result.job_id] = result
        self._load_deadlines.pop(result.job_id, None)
        return True

    def get_finished(self):
        self._check()
        while self._collect():
            pass
        if self._load_deadlines and time.monotonic() > next(
            iter(self._load_deadlines.values())
        ):
            raise TimeoutError("NIXL restore did not complete within 600s")
        results, self._finished = self._finished, {}
        return list(results.values())

    def wait(self, job_ids):
        deadline = time.monotonic() + 600
        while self._active & job_ids:
            self._check()
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "GPU reuse fence still waits for direct KVCR completion"
                )
            self._collect(timeout=0.1)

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
