# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local TP redistribution with a dedicated NIXL agent on each GPU."""

import hashlib
import os
import socket
import time

import msgspec
import numpy as np

from .placement import owner


def _mesh(rank, size):
    # Private directory belongs to a single launch. Bounded control messages
    # contain metadata, page indices and completion acks only, never KV.
    def path(r):
        return os.path.join(os.environ["DIRECT_RUN_DIR"], f"peer-{r}.sock")

    peers = {}
    deadline = time.monotonic() + 30
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as server:
        server.bind(path(rank))
        server.listen(size)
        server.settimeout(30)
        for r in range(rank):
            s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            s.settimeout(30)
            while True:
                try:
                    s.connect(path(r))
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.01)
            s.sendall(bytes([rank]))
            peers[r] = s
        for _ in range(rank + 1, size):
            s, _ = server.accept()
            s.settimeout(30)
            (r,) = s.recv(1)
            if r <= rank or r >= size or r in peers:
                raise RuntimeError("Bad peer identity")
            peers[r] = s
    return peers


def _create_agent(rank, sgl):
    from nixl import nixl_agent, nixl_agent_config

    # The Guard agent has already created its RC context. Keep its NIC and
    # transport settings intact outside this peer-only initialization window.
    options = dict(
        UCX_TLS="tcp,cuda_copy,cuda_ipc", UCX_NET_DEVICES="lo", NIXL_UCX_SGL_ENABLE=sgl
    )
    previous = {k: os.environ[k] for k in options}
    try:
        os.environ.update(options)
        return nixl_agent(f"mla-peer-{rank}", nixl_agent_config(backends=["UCX"]))
    finally:
        os.environ.update(previous)


class NixlFanout:
    """One batched transfer per active peer directly into final page IDs."""

    def __init__(self, rank, layout):
        self.rank = rank
        self.layout = layout
        self.failed = False
        self.active = []
        self.seq = 0
        self.agent = a = _create_agent(rank, os.getenv("DIRECT_PEER_SGL", "1"))
        (reg,) = layout.regions
        addr, size, dev, count = (
            reg[k] for k in ("addr", "size", "device_Id", "count")
        )
        self.reg = a.register_memory([(addr, size * count, dev, "")], mem_type="VRAM")
        self.tp_size = layout.tp_size
        self.sockets = _mesh(rank, self.tp_size)
        self.desc = {}
        self.counts = {}
        metadata = self._gather([a.get_agent_metadata(), addr, size, dev, count])
        for r, (md, base, width, device, rows) in metadata.items():
            if width != size:
                raise ValueError("Inconsistent MLA page size")
            name = "" if rank == r else a.add_remote_agent(md)
            if isinstance(name, bytes):
                name = name.decode()
            if r != rank and name != f"mla-peer-{r}":
                raise ValueError("Unexpected NIXL peer")
            table = np.array([[base, width, device, width, rows]], dtype=np.uint64)
            self.desc[r] = a.prep_xfer_dlist(name, table, mem_type="VRAM")
            self.counts[r] = rows
        self._barrier(b"init")
        # An owner can spend the entire 30 s transport timeout waiting for a
        # missing source before reporting failure. Use the worker's load fence.
        for sock in self.sockets.values():
            sock.settimeout(600)

    def _gather(self, payload):
        buf = msgspec.msgpack.encode(payload)
        for sock in self.sockets.values():
            sock.sendall(buf)
        result = {self.rank: payload}
        for r, sock in self.sockets.items():
            result[r] = msgspec.msgpack.decode(sock.recv(131072))
        return result

    def _barrier(self, token):
        for sock in self.sockets.values():
            sock.sendall(token)
        for sock in self.sockets.values():
            if sock.recv(64) != token:
                raise RuntimeError("Inconsistent MLA completion sequence")

    def exchange(self, job_id, full_mapping, failed, total_keys):
        import torch

        if self.failed:
            raise RuntimeError("NIXL peer group already failed")
        try:
            with torch.accelerator.device_index(self.layout.device_index):
                return self._exchange(job_id, full_mapping, failed, total_keys)
        except BaseException:
            self.failed = True
            for sock in self.sockets.values():
                sock.close()
            raise

    def _exchange(self, job_id, full_mapping, failed, total_keys):
        self.seq += 1
        digest = hashlib.blake2b(digest_size=16)
        take = []
        for i, key in enumerate(full_mapping):
            if owner(key, self.tp_size) == self.rank:
                take.append(i)
            digest.update(len(key).to_bytes(4, "big"))
            digest.update(key)
        header = [self.seq, job_id, total_keys, len(full_mapping), digest.digest()]
        ids = list(full_mapping.values())
        peers = self._gather([header, failed, ids])
        for r, (other, _, pages) in peers.items():
            if (
                header != other
                or len(pages) != len(ids)
                or len(set(pages)) != len(pages)
                or not all(0 < p < self.counts[r] for p in pages)
            ):
                raise RuntimeError("Inconsistent MLA mapping or schedule")
        if any(msg[1] for msg in peers.values()):
            return False

        # Owner pushes its own RDMA-visible rows. Never assume the same
        # physical IDs on different ranks, even for identical logical keys.
        a = self.agent
        deadline = time.monotonic() + 30
        if take:
            local = [ids[i] for i in take]
            for distance in range(1, self.tp_size):
                r = (self.rank + distance) % self.tp_size
                pages = peers[r][2]
                remote = [pages[i] for i in take]
                h = a.make_prepped_xfer(
                    "WRITE", self.desc[self.rank], local, self.desc[r], remote
                )
                self.active.append(h)
                if a.transfer(h) not in ("PROC", "DONE"):
                    raise RuntimeError("Peer submission failed")
        while self.active:
            for h in self.active.copy():
                state = a.check_xfer_state(h)
                if state == "DONE":
                    a.release_xfer_handle(h)
                    self.active.remove(h)
                elif state != "PROC":
                    raise RuntimeError("NIXL peer transfer failed")
            if time.monotonic() > deadline:
                raise TimeoutError("NIXL peer transfer stalled")
            if self.active:
                time.sleep(0)
        # Every writer must have finished before any GPU can reuse a page.
        self._barrier(self.seq.to_bytes(8, "big"))
        return True

    def close(self):
        if self.active or self.failed:
            raise RuntimeError("Retaining registrations after peer failure")
        for sock in self.sockets.values():
            sock.settimeout(30)
        self._barrier(b"closing")
        for desc in self.desc.values():
            self.agent.release_dlist_handle(desc)
        for r in self.sockets:
            self.agent.remove_remote_agent(f"mla-peer-{r}")
        self._barrier(b"released")
        self.agent.deregister_memory(self.reg)
        for sock in self.sockets.values():
            sock.close()
