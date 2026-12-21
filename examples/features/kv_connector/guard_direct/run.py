# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Supervisor for the guard-direct vLLM 0.35 sharded port.

Set DIRECT_INSTANCE_HOST to advertise one control endpoint. To preserve the
Guard pools across worker restarts, additionally set DIRECT_GUARD_DIR (private
shared tmpfs), DIRECT_PAGE_BYTES and DIRECT_MODEL_REVISION (immutable checkpoint
identifier). Supervise two independent processes with this same environment:

  python run.py --guard-service -- <vLLM command>
  python run.py -- <vLLM command>              # after the service is listening

Restart only the second one on worker failure. Service loss is a cold restart.
Without DIRECT_GUARD_DIR, the worker launcher still owns and stops the service.
"""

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
    rank_devices,
    size,
)

HERE = Path(__file__).resolve().parent
DIRECT_SHA = "239b61aae8ab62114a8543891c769ca6f0d664e0"


def tp_size(args=()):
    values = []
    if "DIRECT_TP_SIZE" in os.environ:
        values.append(size(os.environ["DIRECT_TP_SIZE"]))
    for i, arg in enumerate(args):
        name, sep, value = arg.partition("=")
        if name in ("-tp", "--tensor-parallel-size"):
            if not sep:
                if i + 1 >= len(args):
                    raise ValueError(f"Missing value for {name}")
                value = args[i + 1]
            values.append(size(value))
    if len(set(values)) != 1:
        raise ValueError(
            "Provide one consistent --tensor-parallel-size or DIRECT_TP_SIZE"
        )
    return values[0]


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


def pool_budget(*, smoke=False, bench=False):
    """Equal per-owner share of a host cap, rounded down to whole CPU pages."""
    if "DIRECT_POOL_GIB_PER_RANK" in os.environ:
        raise ValueError("Use DIRECT_POOL_GIB for the whole replica, not per rank")
    if smoke or bench:
        gib = 32 if bench else 4  # Workload budgets, independent of TP.
    else:
        raw = os.environ.get("DIRECT_POOL_GIB", "")
        if not (raw.isascii() and raw.isdecimal() and 1 <= int(raw) <= MAX_HOST_GIB):
            raise ValueError(
                f"Set DIRECT_POOL_GIB to a host total in [1, {MAX_HOST_GIB}]"
            )
        gib = int(raw)
    return (gib * GIB // tp_size() // mmap.PAGESIZE) * mmap.PAGESIZE


def rank_local():
    sharded = enabled("DIRECT_RANK_LOCAL", "0")
    if sharded:
        if enabled("DIRECT_MLA_SINGLE", "0"):
            raise ValueError("Choose one of DIRECT_RANK_LOCAL and DIRECT_MLA_SINGLE")
        if "DIRECT_INSTANCE_HOST" not in os.environ:
            raise ValueError("DIRECT_RANK_LOCAL requires DIRECT_INSTANCE_HOST")
    return sharded


def block_tokens():
    if not rank_local():
        return PACKED_BLOCK_TOKENS
    value = os.environ.get("DIRECT_BLOCK_TOKENS", "")
    if not value.isascii() or not value.isdecimal() or int(value) <= 0:
        raise ValueError("Set DIRECT_BLOCK_TOKENS to the sharded cache block size")
    return int(value)


def endpoint():
    sharded = rank_local()
    if "DIRECT_INSTANCE_HOST" not in os.environ:
        if "DIRECT_INSTANCE_PORT" in os.environ or "DIRECT_PRIVATE_BASE" in os.environ:
            raise ValueError("Set DIRECT_INSTANCE_HOST to use one control endpoint")
        return None
    # Only the supervisor imports KVCR here. Worker imports remain lazy so
    # each rank can bind its NIC before NIXL is loaded.
    from kvcr import InstanceEndpoint

    binding = InstanceEndpoint(
        os.environ["DIRECT_INSTANCE_HOST"],
        int(os.environ.get("DIRECT_INSTANCE_PORT", "17771")),
        int(os.environ.get("DIRECT_PRIVATE_BASE", "27771")),
        tp_size(),
        rank_local=sharded,
    )
    if not sharded and not enabled("DIRECT_MLA_SINGLE", "0"):
        raise ValueError(
            "Single endpoint requires DIRECT_MLA_SINGLE or DIRECT_RANK_LOCAL"
        )
    return binding.host, binding.port, binding.private_base


def config_for(sock, digest, budget):
    binding = endpoint()
    if binding:
        host, port, base = binding
        control = dict(
            control_ports=[port], control_advertise_host=host, direct_private_base=base
        )
    else:
        control = dict(
            control_ports=list(range(17771, 17771 + tp_size())),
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
            "router_hint_block_size": block_tokens(),
            "opportunistic_query": False,
            "guard_socket_path": str(sock),
            "compatibility_digest": digest,
            **control,
            "metadata_inventory_gate": True,
            "direct_persistent": "DIRECT_GUARD_DIR" in os.environ,
            "direct_mla_single": enabled("DIRECT_MLA_SINGLE", "0"),
            "direct_rank_local": rank_local(),
            "direct_skip_ready": enabled("DIRECT_SKIP_READY"),
            "direct_refresh_on_finish": enabled("DIRECT_REFRESH_ON_FINISH", "0"),
            "direct_refresh_on_arrival_min_blocks": int(
                os.getenv("DIRECT_REFRESH_ON_ARRIVAL_MIN_BLOCKS", "0")
            ),
            "direct_rank_nics": enabled("DIRECT_RANK_NICS"),
            "metadata_max_keys_per_request": 524288,
            "metadata_query_batch_keys": 32768,
            "enable_telemetry": True,
        },
    }


def pool_sizes(sizes, budget):
    # Round at page granularity, retaining a fixed budget per rank.
    pages, spare = divmod(budget, mmap.PAGESIZE)
    if not sizes or spare or min(sizes) <= 0:
        raise ValueError("Invalid pool size")
    share = [divmod(pages * n, sum(sizes)) for n in sizes]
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
    if len(plans) != tp_size() or any(plan != plans[0] for plan in plans):
        raise ValueError("Per-rank memory geometry mismatch")
    sizes = [n for label, n in plans[0]]
    pools = pool_sizes(sizes, budget)
    print(
        "DIRECT_POOLS",
        json.dumps(
            {
                "ranks": tp_size(),
                "guard_count": tp_size(),
                "bytes_per_host": budget * tp_size(),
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
        str(tp_size()),
        "--pool-sizes-gb",
        pools,
        "--compatibility-digest",
        digest,
    ]
    binding = endpoint()
    if binding:
        host, port, base = binding
        command += [
            "--instance-host",
            host,
            "--instance-port",
            str(port),
            "--private-base",
            str(base),
        ]
        if rank_local():
            command.append("--rank-local")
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
        return [tp_size(), budget, devices, "rank-local", block_tokens(), binding]
    storage = [tp_size(), budget, devices, "sharded-mla"]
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
    identity = [sources, DIRECT_SHA, versions, revision, model_args, storage, plan]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return digest, [plan] * tp_size()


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


def main():
    service = sys.argv[1:2] == ["--guard-service"]
    args = sys.argv[2:] if service else sys.argv[1:]
    external = "DIRECT_GUARD_DIR" in os.environ
    bench = args == ["--bench"]
    peer_test = args == ["--smoke-source"] or (
        len(args) == 2 and args[0] == "--smoke-from"
    )
    smoke = bench or peer_test or args == ["--smoke"]
    if (service and not external) or (smoke and external):
        raise ValueError(
            "DIRECT_GUARD_DIR is required for --guard-service "
            "and incompatible with smoke/bench"
        )
    if smoke:
        command = [sys.executable, str(HERE / "smoke.py")]
        if peer_test:
            if not endpoint():
                raise ValueError("Peer smoke needs DIRECT_INSTANCE_HOST")
            command.extend(args)
    elif len(args) > 1 and args[0] == "--":
        command = args[1:]
        if any(arg.split("=")[0] == "--kv-transfer-config" for arg in command):
            raise SystemExit("run.py provides --kv-transfer-config")
    else:
        raise SystemExit(
            "usage: run.py --smoke | --smoke-source | --smoke-from tcp://HOST:PORT "
            "| --bench | [--guard-service] -- python -m "
            "vllm.entrypoints.openai.api_server --model ..."
        )
    tp = tp_size(command)
    devices = rank_devices(tp)
    os.environ["DIRECT_TP_SIZE"] = str(tp)
    binding = endpoint()
    if not enabled("DIRECT_RANK_NICS"):
        raise ValueError("Direct Guard requires per-rank NIC mapping")
    if os.environ.get("VLLM_KV_CACHE_LAYOUT") != "BLHNC":
        raise ValueError("Set VLLM_KV_CACHE_LAYOUT=BLHNC for packed KV")
    if rank_local():
        block_tokens()
        if enabled("DIRECT_MLA_PREFETCH", "0"):
            raise ValueError("MLA prediction cannot be used with rank-local KV")
    else:
        if not enabled("DIRECT_MLA_SINGLE"):
            raise ValueError("Choose single-copy MLA or rank-local KV")
        if os.environ.get("DIRECT_MLA_FANOUT", "nixl") != "nixl":
            raise ValueError("Use DIRECT_MLA_FANOUT=nixl for replicated KV")
        os.environ.update(DIRECT_MLA_SINGLE="1", DIRECT_MLA_FANOUT="nixl")
    budget = pool_budget(smoke=smoke, bench=bench)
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
        json.dumps(
            {**versions, "source_sha256": sources, "guard_direct_base": DIRECT_SHA}
        ),
        flush=True,
    )
    for key, value in versions.items():
        if value not in SpecifierSet(requirements[key]):
            raise RuntimeError(f"Unsupported {key} version {value}")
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
            if not service:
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
                json.dumps([sources, DIRECT_SHA, command, storage]).encode()
            ).hexdigest()
        env = os.environ.copy()
        env.pop("RUN_DIR", None)
        env.pop("KVCR_TELEMETRY_DIR", None)
        env.update(
            KVCR_NVTX_LEVEL="off",
            VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES="1",
            NIXL_UCX_SGL_ENABLE="1",
            UCX_NET_DEVICES=devices[0],
            DIRECT_RANK_DEVICES=",".join(devices),
            UCX_TLS="rc,cuda_copy",
            UCX_MAX_RMA_RAILS="1",
            UCX_PROTO_ENABLE="y",
            UCX_MEMTYPE_CACHE="n",
            UCX_RNDV_THRESH="4096",
            UCX_ZCOPY_THRESH="4096",
            UCX_RNDV_SCHEME="get_zcopy",
            UCX_REG_NONBLOCK_MEM_TYPES="",
            KVCR_UCX_HOST_REGISTRATION="",
            UCX_REG_NONBLOCK_FALLBACK="n",
        )
        if service:
            (persistent / "pools").mkdir(mode=0o700, exist_ok=True)
            return start_guard(
                persistent, env, sock, digest, budget, expected, external=True
            )
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        directory = stack.enter_context(
            tempfile.TemporaryDirectory(prefix="ix-gd-", dir="/dev/shm")
        )
        root = Path(directory)
        (root / "rpc").mkdir()
        if not external:
            (root / "pools").mkdir()
            sock = root / "guard.sock"
        config = config_for(sock, digest, budget)
        print("DIRECT_CONFIG", json.dumps(config), flush=True)
        command += ["--kv-transfer-config", json.dumps(config)]
        env.update(
            DIRECT_RUN_DIR=directory,
            DIRECT_BENCH="1" if bench else "0",
            KVCR_DIRECT_META_DIR=str(root / "rpc"),
        )
        if smoke:
            env["DIRECT_SMOKE"] = "1"
        else:
            env.pop("DIRECT_SMOKE", None)
        plan_files = [root / f"regions-{rank}.json" for rank in range(tp)]
        guard = worker = None
        ready = root / "guard-ready"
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
                if (
                    guard is None
                    and not ready.exists()
                    and all(path.exists() for path in plan_files)
                ):
                    plans = [json.loads(path.read_bytes()) for path in plan_files]
                    if external:
                        if plans != expected:
                            raise ValueError(
                                "Packed layout differs from persistent Guard"
                            )
                        ready.touch()
                    else:
                        guard = start_guard(root, env, sock, digest, budget, plans)
                if guard is not None:
                    if guard.poll() is not None:
                        raise RuntimeError(f"Guard exited with {guard.returncode}")
                    if sock.is_socket() and not ready.exists():
                        ready.touch()
                if time.monotonic() > deadline and (smoke or not ready.exists()):
                    raise TimeoutError("Timed out waiting for sharded Guard")
                time.sleep(0.25 if ready.exists() else 0.1)
            return 0
        finally:
            terminate(worker)
            terminate(guard)


if __name__ == "__main__":
    raise SystemExit(main())
