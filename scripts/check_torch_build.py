"""Verify the host PyTorch build and pin it for subsequent pip installs."""

from __future__ import annotations

import argparse
import sys
from importlib import metadata
from pathlib import Path
from typing import Dict

PROTECTED_PACKAGES = ("torch", "torchaudio", "torchvision")
ROCM_HINT = "https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/install-pytorch.html"
PYTORCH_HINT = "https://pytorch.org/get-started/locally/"


def emit(message: str, error: bool = False) -> None:
    print(message, file=sys.stderr if error else sys.stdout)


def _is_installed(name: str) -> bool:
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def installed_versions() -> Dict[str, str]:
    return {name: metadata.version(name) for name in PROTECTED_PACKAGES if _is_installed(name)}


def _accelerator(torch_module) -> str:
    version = getattr(torch_module, "version", None)
    if getattr(version, "hip", None):
        return "rocm"
    if getattr(version, "cuda", None):
        return "cuda"
    backends = getattr(torch_module, "backends", None)
    mps = getattr(backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def build_report() -> Dict[str, str]:
    import torch

    return {
        "version": str(getattr(torch, "__version__", "unknown")),
        "accelerator": _accelerator(torch),
    }


def write_constraints(path: Path, versions: Dict[str, str]) -> None:
    lines = [f"{name}=={version}" for name, version in sorted(versions.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_constraints(path: Path) -> Dict[str, str]:
    """Parse the ``name==version`` pins produced by :func:`write_constraints`."""
    pins: Dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, version = line.partition("==")
        if not separator or not name.strip() or not version.strip():
            raise ValueError(f"unsupported constraint line: {raw_line!r}")
        pins[name.strip()] = version.strip()
    return pins


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify host PyTorch build and emit pip constraints")
    parser.add_argument("--constraints", type=Path, default=None)
    parser.add_argument(
        "--expect",
        type=Path,
        default=None,
        help="fail if the installed builds no longer match this constraints file",
    )
    parser.add_argument("--require-accelerator", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    versions = installed_versions()
    if "torch" not in versions:
        emit(f"[torch] torch is missing; install the host build first: {ROCM_HINT} or {PYTORCH_HINT}", True)
        return 1
    try:
        report = build_report()
    except Exception as error:  # noqa: BLE001 - surface a readable diagnostic instead of a traceback
        emit(f"[torch] torch is installed but cannot be imported: {error}", True)
        emit(f"[torch] reinstall the host build: {ROCM_HINT} or {PYTORCH_HINT}", True)
        return 1
    if args.require_accelerator and report["accelerator"] == "cpu":
        emit("[torch] CPU build detected but an accelerator build is required", True)
        return 1
    emit(f"[torch] {report['version']} ({report['accelerator']}) installed: {versions}")
    if args.expect is not None:
        try:
            expected = read_constraints(args.expect)
        except (OSError, ValueError) as error:
            emit(f"[torch] cannot read constraints {args.expect}: {error}", True)
            return 1
        changed = [
            (name, wanted, versions.get(name))
            for name, wanted in sorted(expected.items())
            if versions.get(name) != wanted
        ]
        if changed:
            for name, wanted, found in changed:
                emit(f"[torch] {name} mismatch: expected {wanted}, found {found or 'missing'}", True)
            emit(f"[torch] reinstall the host build: {ROCM_HINT} or {PYTORCH_HINT}", True)
            return 1
        emit(f"[torch] installed builds match {args.expect}")
    if args.constraints:
        write_constraints(args.constraints, versions)
        emit(f"[torch] constraints written to {args.constraints}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
