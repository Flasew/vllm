# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Start vLLM and KVCR Guard, or supervise Guard separately for warm restarts."""

import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import mmap
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from decimal import Decimal
from pathlib import Path

from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct import placement
from vllm.distributed.kv_transfer.kv_connector.v1.kvcr.guard_direct.placement import (
    GIB,
    MAX_HOST_GIB,
    PACKED_BLOCK_TOKENS,
    launched_size,
    rank_devices,
    size,
)

HERE = Path(__file__).resolve().parent


def tp_size(args=()):
    values = set()
    if "DIRECT_TP_SIZE" in os.environ:
        values.add(launched_size())
    for i, arg in enumerate(args):
        name, sep, value = arg.partition("=")
        if name in ("-tp", "--tensor-parallel-size"):
            if not sep:
                if i + 1 >= len(args):
                    raise ValueError(f"Missing value for {name}")
                value = args[i + 1]
            values.add(size(value))
    if len(values) != 1:
        raise ValueError(
            "Provide one consistent --tensor-parallel-size or DIRECT_TP_SIZE"
        )
    return values.pop()


def source_digest():
    """Bind recovery to the installed service, adapter and supervisor."""
    service = importlib.util.find_spec("kvcr")
    if service is None or not service.origin:
        raise RuntimeError("Install KVCR with single-endpoint support before launch")
    digest = hashlib.sha256()
    for name, directory in (
        ("kvcr", Path(service.origin).parent),
        ("connector", Path(placement.__file__).parent),
        ("launcher", HERE),
    ):
        for path in sorted(directory.rglob("*.py")):
            key = Path(name) / path.relative_to(directory)
            digest.update(key.as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def enabled(name, default="1"):
    value = os.environ.get(name, default)
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def pool_budget(*, smoke=False):
    """Equal per-owner share of a host cap, rounded down to whole CPU pages."""
    if "DIRECT_POOL_GIB_PER_RANK" in os.environ:
        raise ValueError("Use DIRECT_POOL_GIB for the whole replica, not per rank")
    if smoke:
        gib = 4
    else:
        raw = os.environ.get("DIRECT_POOL_GIB", "")
        if not (raw.isascii() and raw.isdecimal() and 1 <= int(raw) <= MAX_HOST_GIB):
            raise ValueError(
                f"Set DIRECT_POOL_GIB to a host total in [1, {MAX_HOST_GIB}]"
            )
        gib = int(raw)
    return (gib * GIB // launched_size() // mmap.PAGESIZE) * mmap.PAGESIZE


def rank_local():
    sharded = enabled("DIRECT_RANK_LOCAL", "0")
    if sharded and "DIRECT_INSTANCE_HOST" not in os.environ:
        raise ValueError("DIRECT_RANK_LOCAL requires DIRECT_INSTANCE_HOST")
    # Isolated workers default to replicated pages. Peers must agree explicitly.
    default = "0" if "DIRECT_INSTANCE_HOST" in os.environ else "1"
    if sharded == enabled("DIRECT_MLA_SINGLE", default):
        raise ValueError("Choose one of DIRECT_RANK_LOCAL and DIRECT_MLA_SINGLE")
    return sharded


def block_tokens():
    if not rank_local():
        return PACKED_BLOCK_TOKENS
    value = os.environ.get("DIRECT_BLOCK_TOKENS", "")
    if not value.isascii() or not value.isdecimal() or int(value) <= 0:
        raise ValueError("Set DIRECT_BLOCK_TOKENS to the sharded cache block size")
    return int(value)


def endpoint():
    rank_local()  # Validate the connector layout before starting Guard.
    if "DIRECT_INSTANCE_HOST" not in os.environ:
        if "DIRECT_INSTANCE_PORT" in os.environ:
            raise ValueError("Set DIRECT_INSTANCE_HOST to use one control endpoint")
        return None
    # Only the supervisor imports KVCR here. Worker imports remain lazy so
    # each rank can bind its NIC before NIXL is loaded.
    from kvcr import ZmqPeerControlChannel

    host = os.environ["DIRECT_INSTANCE_HOST"]
    port = int(os.environ.get("DIRECT_INSTANCE_PORT", "17771"))
    return ZmqPeerControlChannel(
        host, port, host, rank=0, world_size=launched_size()
    ).control_bind_address()


def config_for(sock, digest, budget, *, lru_refresh=None):
    binding = endpoint()
    sharded = rank_local()
    tokens = block_tokens()
    # Refresh long prefixes even when a GPU hit skips the host load.
    min_blocks = (65_536 + tokens - 1) // tokens
    if lru_refresh is None:
        min_blocks = int(
            os.getenv("DIRECT_REFRESH_ON_ARRIVAL_MIN_BLOCKS", str(min_blocks))
        )
        finish = enabled("DIRECT_REFRESH_ON_FINISH", "0")
    else:
        if lru_refresh not in ("arrival", "both"):
            min_blocks = 0
        finish = lru_refresh in ("finish", "both")
    if binding:
        host, port = binding
        control = dict(
            control_ports=[port], control_advertise_host=host, direct_rank_ports=True
        )
    else:
        control = dict(
            control_ports=list(range(17771, 17771 + launched_size())),
            control_advertise_host="127.0.0.1",
        )
    return {
        "kv_connector": "KVCRDirectGuardConnector",
        "kv_connector_module_path": f"{placement.__package__}.connector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": {
            "spec_name": "KVCRDirectGuardSpec",
            "spec_module_path": f"{placement.__package__}.spec",
            "cpu_bytes_to_use": 0,
            "guard_pool_bytes": budget,
            "router_hint_block_size": tokens,
            "guard_socket_path": str(sock),
            "compatibility_digest": digest,
            **control,
            "metadata_inventory_gate": True,
            "direct_persistent": "DIRECT_GUARD_DIR" in os.environ,
            "direct_mla_single": not sharded,
            "direct_rank_local": sharded,
            "direct_refresh_on_finish": finish,
            "direct_refresh_on_arrival_min_blocks": min_blocks,
            "direct_rank_nics": enabled("DIRECT_RANK_NICS"),
            "metadata_max_keys_per_request": 524288,
            "metadata_query_batch_keys": 32768,
        },
    }


def pool_sizes(sizes, budget):
    # Round at page granularity, retaining a fixed budget per rank.
    pages, spare = divmod(budget, mmap.PAGESIZE)
    if not sizes or spare or min(sizes) <= 0:
        raise ValueError("Invalid pool size")
    total = sum(sizes)
    share = [divmod(pages * n, total) for n in sizes]
    counts = [base for base, _ in share]
    by_remainder = sorted(range(len(sizes)), key=lambda i: -share[i][1])
    for i in by_remainder[: pages - sum(counts)]:
        counts[i] += 1
    if (
        any(n * mmap.PAGESIZE < size for n, size in zip(counts, sizes))
        or sum(counts) != pages
    ):
        raise ValueError("Cannot fit the registered regions in this budget")
    return ",".join(
        format(Decimal(n * mmap.PAGESIZE) / Decimal(GIB), "f") for n in counts
    )


def start_guard(root, env, sock, digest, budget, plans, *, external=False):
    tp = launched_size()
    if len(plans) != tp or any(plan != plans[0] for plan in plans):
        raise ValueError("Per-rank memory geometry mismatch")
    sizes = [n for _, n in plans[0]]
    pools = pool_sizes(sizes, budget)
    print(
        "DIRECT_POOLS",
        json.dumps(
            {
                "ranks": tp,
                "guard_count": tp,
                "bytes_per_host": budget * tp,
                "bytes_per_rank": budget,
                "regions": plans[0],
                "minimum_blocks": min(
                    int(Decimal(x) * GIB) // n for x, n in zip(pools.split(","), sizes)
                ),
            }
        ),
        flush=True,
    )
    command = [
        sys.executable,
        "-m",
        "kvcr.service.server",
        "--startup-timeout-seconds",
        "900",
        "--socket-path",
        str(sock),
        "--pool-dir",
        str(root / "pools"),
        "--guard-count",
        str(tp),
        "--pool-sizes-gb",
        pools,
        "--compatibility-digest",
        digest,
    ]
    binding = endpoint()
    if binding:
        host, port = binding
        command += [
            "--rank-ports",
            "--instance-host",
            host,
            "--instance-port",
            str(port),
        ]
    numa = ["numactl", "--interleave=all"]
    if shutil.which(numa[0]) and subprocess.run([*numa, "true"]).returncode == 0:
        command = numa + command
        print("DIRECT_NUMA interleave=all", flush=True)
    else:
        print("DIRECT_NUMA default", flush=True)
    env = {**env, "CUDA_VISIBLE_DEVICES": ""}
    if external:
        # The supervisor owns the actual server PID. Hold this lock through
        # exec so a stale socket or digest file cannot confer readiness.
        fd = os.open(
            root / "service.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(fd, "r+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            info = os.fstat(fd)
            if info.st_nlink != 1 or not stat.S_ISREG(info.st_mode):
                raise ValueError("Invalid Guard lock file")
            old = lock.read(65)
            if old and not re.fullmatch(rb"[0-9a-f]{64}", old):
                raise ValueError("Invalid Guard lock file")
            lock.seek(0)
            lock.write(digest.encode("ascii"))
            lock.flush()
            os.set_inheritable(lock.fileno(), True)
            os.execvpe(command[0], command, env)
    return subprocess.Popen(command, env=env, start_new_session=True)


def storage_identity(budget, devices, binding):
    if rank_local():
        return [launched_size(), budget, devices, "rank-local", block_tokens(), binding]
    storage = [launched_size(), budget, devices, "sharded-mla"]
    if binding:
        storage.extend(["router-uint64-mod-tp", binding])
    return storage


def persistent_identity(command, sources, versions, budget, devices, binding):
    revision = os.environ.get("DIRECT_MODEL_REVISION", "").strip()
    page = int(os.environ.get("DIRECT_PAGE_BYTES", "0"))
    if not revision or page <= 0 or page % 8 or page > budget:
        raise ValueError(
            "Set DIRECT_MODEL_REVISION and a valid packed DIRECT_PAGE_BYTES"
        )
    # Keep new model and engine flags in the fence by default. Only these
    # launcher-local values are allowed to vary across worker generations.
    model_args = []
    args = iter(command)
    for arg in args:
        name, sep, _ = arg.partition("=")
        if name in {"--kv-events-config", "--host", "--port", "--log-file"}:
            if not sep and next(args, None) is None:
                raise ValueError(f"Missing value for {name}")
        else:
            model_args.append(arg)
    plan = [["p0", page]]
    storage = storage_identity(budget, devices, binding)
    identity = [sources, versions, revision, model_args, storage, plan]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return digest, [plan] * launched_size()


@contextlib.contextmanager
def guard_directory(root, service):
    if not root.is_absolute() or len(os.fsencode(root / "guard.sock")) >= 108:
        raise ValueError(
            "DIRECT_GUARD_DIR must be an absolute path fitting a Unix socket"
        )
    if service:
        root.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError(
                "DIRECT_GUARD_DIR must be a private directory owned by this user"
            )
        # Serialize service startup and entire worker groups, including a live
        # API server whose launcher died. Native per-rank pidfds still fence
        # actual pool claims. Close-on-exec releases this gate in the service.
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(
            (root / name).is_symlink()
            for name in ("pools", "guard.sock", "service.lock")
        ):
            raise ValueError("Guard files must not be symbolic links")
        if not service and not (root / "service.lock").is_file():
            raise RuntimeError("Start --guard-service before the model worker")
        yield fd
    finally:
        os.close(fd)


def check_service(lock, sock):
    try:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        if sock.is_socket():
            return
    raise RuntimeError("Guard service is unavailable; start --guard-service separately")


def terminate(process):
    if process is None:
        return
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            print(f"DIRECT_TIMEOUT pid={process.pid}", flush=True)
    # Handle a failed API server leaving children in its own process group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(50):
        process.poll()
        time.sleep(0.2)
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=5)


def check_installation():
    from packaging.specifiers import SpecifierSet

    requirements = {
        "vllm": "==0.35.0",
        "nixl": ">=1.5.0,<1.6",
        "msgspec": ">=0.21.0,<1",
        "pyzmq": ">=25,<28",
    }
    versions = {key: importlib.metadata.version(key) for key in requirements}
    sources = source_digest()
    print(
        "DIRECT_VERSIONS",
        json.dumps({**versions, "source_sha256": sources}),
        flush=True,
    )
    for key, value in versions.items():
        if value not in SpecifierSet(requirements[key]):
            raise RuntimeError(f"Unsupported {key} version {value}")
    return versions, sources


def child_environment(devices):
    env = os.environ.copy()
    env.pop("RUN_DIR", None)
    env.pop("KVCR_TELEMETRY_DIR", None)
    env.pop("DIRECT_SMOKE", None)
    env.update(
        **placement.DIRECT_TRANSPORT,
        VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES="1",
        UCX_NET_DEVICES=devices[0],
        DIRECT_RANK_DEVICES=",".join(devices),
        UCX_PROTO_ENABLE="y",
        UCX_MEMTYPE_CACHE="n",
        UCX_RNDV_THRESH="4096",
        UCX_ZCOPY_THRESH="4096",
        UCX_RNDV_SCHEME="get_zcopy",
        UCX_REG_NONBLOCK_MEM_TYPES="",
        UCX_REG_NONBLOCK_FALLBACK="n",
    )
    return env


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--guard-service", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--lru-refresh",
        choices=("off", "arrival", "finish", "both"),
        help="When to refresh Guard recency. Overrides both DIRECT_REFRESH_* settings.",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- vllm serve ...")
    args = parser.parse_args(argv)
    if args.smoke:
        if args.command:
            parser.error("--smoke does not take a server command")
    elif len(args.command) < 2 or args.command[0] != "--":
        parser.error("supply a server command after --")
    return args


def main():
    opts = parse_args(sys.argv[1:])
    service, smoke = opts.guard_service, opts.smoke
    external = "DIRECT_GUARD_DIR" in os.environ
    if (service and not external) or (smoke and external):
        raise ValueError(
            "DIRECT_GUARD_DIR is required for --guard-service "
            "and incompatible with smoke"
        )
    if smoke:
        command = [sys.executable, str(HERE / "smoke.py")]
    else:
        command = opts.command[1:]
        if any(arg.split("=")[0] == "--kv-transfer-config" for arg in command):
            raise SystemExit("run.py provides --kv-transfer-config")
    tp = tp_size(command)
    devices = rank_devices(tp)
    os.environ["DIRECT_TP_SIZE"] = str(tp)
    binding = endpoint()
    if not enabled("DIRECT_RANK_NICS"):
        raise ValueError("Direct Guard requires per-rank NIC mapping")
    if os.environ.get("VLLM_KV_CACHE_LAYOUT") != "BLHNC":
        raise ValueError("Set VLLM_KV_CACHE_LAYOUT=BLHNC for packed KV")
    if not rank_local():
        if os.environ.get("DIRECT_MLA_FANOUT", "nixl") != "nixl":
            raise ValueError("Use DIRECT_MLA_FANOUT=nixl for replicated KV")
        os.environ.update(DIRECT_MLA_SINGLE="1", DIRECT_MLA_FANOUT="nixl")
    budget = pool_budget(smoke=smoke)
    versions, sources = check_installation()
    env = child_environment(devices)
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    with contextlib.ExitStack() as stack:
        inherited = ()
        if external:
            persistent = Path(os.environ["DIRECT_GUARD_DIR"])
            digest, expected = persistent_identity(
                command, sources, versions, budget, devices, binding
            )
            gate = stack.enter_context(guard_directory(persistent, service))
            sock = persistent / "guard.sock"
            if service:
                (persistent / "pools").mkdir(mode=0o700, exist_ok=True)
                return start_guard(
                    persistent, env, sock, digest, budget, expected, external=True
                )
            inherited = (gate,)
            lock = stack.enter_context((persistent / "service.lock").open())
            check_service(lock, sock)
            if lock.read() != digest:
                raise ValueError("Incompatible Guard service configuration")
            # Reject a stale Unix socket before loading the model. Closing
            # without a claim never touches a rank's lease or journal.
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                probe.settimeout(2)
                probe.connect(str(sock))
        else:
            storage = storage_identity(budget, devices, binding)
            digest = hashlib.sha256(
                json.dumps([sources, command, storage]).encode()
            ).hexdigest()
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        directory = stack.enter_context(
            tempfile.TemporaryDirectory(prefix="kvcr-", dir="/dev/shm")
        )
        root = Path(directory)
        (root / "rpc").mkdir()
        if not external:
            (root / "pools").mkdir()
            sock = root / "guard.sock"
        config = json.dumps(
            config_for(sock, digest, budget, lru_refresh=opts.lru_refresh)
        )
        print("DIRECT_CONFIG", config, flush=True)
        command += ["--kv-transfer-config", config]
        env.update(
            DIRECT_RUN_DIR=directory,
            KVCR_DIRECT_META_DIR=str(root / "rpc"),
        )
        if smoke:
            env["DIRECT_SMOKE"] = "1"
        plan_files = [root / f"regions-{rank}.json" for rank in range(tp)]
        guard = worker = None
        ready = root / "guard-ready"
        started = False
        try:
            worker = subprocess.Popen(
                command, env=env, start_new_session=True, pass_fds=inherited
            )
            deadline = time.monotonic() + (600 if smoke else 3600)
            while not stopping:
                if worker.poll() is not None:
                    return worker.returncode
                if external:
                    check_service(lock, sock)
                if plan_files and all(path.exists() for path in plan_files):
                    plans = [json.loads(path.read_bytes()) for path in plan_files]
                    plan_files.clear()
                    if external:
                        if plans != expected:
                            raise ValueError(
                                "Packed layout differs from persistent Guard"
                            )
                    else:
                        guard = start_guard(root, env, sock, digest, budget, plans)
                if guard is not None and guard.poll() is not None:
                    raise RuntimeError(f"Guard exited with {guard.returncode}")
                if not started and not plan_files and sock.is_socket():
                    ready.touch()
                    started = True
                if time.monotonic() > deadline and (smoke or not started):
                    raise TimeoutError("Timed out waiting for sharded Guard")
                time.sleep(0.25 if started else 0.1)
            return 0
        finally:
            terminate(worker)
            terminate(guard)


if __name__ == "__main__":
    raise SystemExit(main())
