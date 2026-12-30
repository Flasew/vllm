# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Install unchanged NVIDIA MiniMax M3 NVFP4 kernel sources for the v0.35 port.

Pass --target with the checkout root containing the four adapted modules.
Pass --recipe with a local copy of vllm-project/vllm at the pinned recipe
revision to make the install entirely offline. Without --recipe, fetch the
public Python sources directly from that revision. Use --check for read-only
verification without fetching anything.
"""

import argparse
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

REVISION = "ddd43a54d91bd686a46e3cf42e3e50a9dbf09917"
NVIDIA = Path("vllm/models/minimax_m3/nvidia")
PACKAGE = NVIDIA / "nvfp4_decode"
SOURCE = NVIDIA / "specialized_decode"
# SHA-256 values from docker/m3p1-gb300/vllm-files.sha256 at REVISION.
# __init__.py and runtime/{decode,front}.py are adapted in this checkout.
FILES = {
    "attention/__init__.py": (
        "9598de4ad6cde6b5f6aea8407a4166d3a3131d062a82e2722b81820dbf9346af"
    ),
    "attention/indexer_cute.py": (
        "94311269c7869f253d3a61afb864b0651eed6088f0af57c7b5ca7e29620c8f22"
    ),
    "attention/o_proj.py": (
        "16426e9fd5153b364603d8ab346cfa82f77b3e6646635f9d4d6a9f56598861e1"
    ),
    "attention/ptx.py": (
        "225d7777593c8e516457d59d36727ed47264ad26a354fb994f5b004c93c5e6cb"
    ),
    "attention/sparse_cluster_cute.py": (
        "2461c021b986c866032aee7c185208e8dd8dc51d7f6986d4a2d1c8c742724835"
    ),
    "attention/sparse_cute.py": (
        "d006efad205e1367955bd7b244719850ee871b054effd049cabc189f16131cb8"
    ),
    "kernels/__init__.py": (
        "d0ceb50ef8d8c9285a9f1a0a40864302e95d9875c8edd853aa0eff21d6b83d10"
    ),
    "kernels/_arch.py": (
        "6cd4d58128069f0890e7a0d6f9786c5c36dcf59e8ff01af8f34f3d47793d6a6f"
    ),
    "kernels/_comm.py": (
        "01f6904d6fa03f2d4d6bb7b4cef87f5f3991a0e14cd99412bd01b8b1aa4e9ac0"
    ),
    "kernels/_dtypes.py": (
        "9cbebc6e84ec612adf000b45d6ef3e3524cf73c5b6b72cd0362597f03fd36661"
    ),
    "kernels/_exchange.py": (
        "fb1e228207f4271fb8a3da7c775446e370bff31ef87fd402235ef189353ef56e"
    ),
    "kernels/_mxfp8.py": (
        "f7606ba283b29294ca96d87f126ca5a85243620f1e106db0bb87319b6c694b54"
    ),
    "kernels/front.py": (
        "af074cb7669da273b434d7564db5a07f6639f4d9ddb012fcab60191cc33d3b16"
    ),
    "kernels/front_kernel.py": (
        "499f1eff288ba95ddfe2296b150d9319ef2aa21c7384fbe65013de697a9245dd"
    ),
    "moe/__init__.py": (
        "da5928336227a9c39307ce7a14d45e65aea9cfa792e3ca13fe1703979fba6c21"
    ),
    "moe/front_cute.py": (
        "abaed35044ae3fb6e37c05ff0715f6beda118d48b192581938b4238f2c75154d"
    ),
    "moe/gemm_cute.py": (
        "dad08aaa4b46007a15a270ceabd8002f3030afc79b720fb628d16c402e941b20"
    ),
    "moe/shared_cute.py": (
        "e8376ffa46ce07f63f1b08152d5d5d49bec418bc0e109b3ff70081980c99170c"
    ),
    "runtime/__init__.py": (
        "e3c55cbb0d7a8bd47df6f3378835644645f5d3bc89b45793b5d5a02d013e5c58"
    ),
}


def _verify(data: bytes, relative: str) -> None:
    if hashlib.sha256(data).hexdigest() != FILES[relative]:
        raise ValueError(f"Unexpected content in {relative}")
    compile(data, relative, "exec")


def _read(relative: str, recipe: Path | None) -> bytes:
    filename = SOURCE / relative
    if recipe is None:
        url = (
            f"https://raw.githubusercontent.com/vllm-project/vllm/{REVISION}/"
            + filename.as_posix()
        )
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read(1024 * 1024)
    else:
        data = (recipe / filename).read_bytes()
    _verify(data, relative)
    return data


def install(target: Path, recipe: Path | None, check: bool = False) -> None:
    """Validate all inputs before adding files. Never overwrite local edits."""
    package = target.resolve(strict=True) / PACKAGE
    model = package.parent / "model.py"
    if not model.is_file() or "latency_specialized_nvfp4" not in model.read_text():
        raise ValueError(f"Missing adapted v0.35 model dispatch in {model}")
    for name in ("__init__.py", "runtime/decode.py", "runtime/front.py"):
        if not (package / name).is_file():
            raise ValueError(f"Missing adapted decoder file: {package / name}")

    pending = {}
    for relative in FILES:
        path = package / relative
        if not path.resolve().is_relative_to(package):
            raise ValueError(f"Path escapes decoder package: {path}")
        if path.exists():
            _verify(path.read_bytes(), relative)
        elif check:
            raise FileNotFoundError(path)
        else:
            pending[path] = _read(relative, recipe)

    for path, data in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Link a fully written file into place without replacing a racing edit.
        with tempfile.NamedTemporaryFile(dir=path.parent) as stage:
            stage.write(data)
            stage.flush()
            os.chmod(stage.name, 0o644)
            os.link(stage.name, path)
    print(f"Verified {len(FILES)} NVFP4 sources, installed {len(pending)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    install(args.target, args.recipe, args.check)


if __name__ == "__main__":
    main()
