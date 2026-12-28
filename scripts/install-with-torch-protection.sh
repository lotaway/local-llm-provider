#!/usr/bin/env bash
# Install project dependencies while preserving the host-specific PyTorch build.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON:-python}"
EXTRAS="${1:-${EXTRAS:-}}"
REQUIRE_ACCELERATOR="${REQUIRE_ACCELERATOR:-0}"
CONSTRAINTS_FILE="$(mktemp "${TMPDIR:-/tmp}/llp-torch-constraints.XXXXXX")"
trap 'rm -f "$CONSTRAINTS_FILE"' EXIT

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    printf '[torch-protection] Python interpreter not found: %s\n' "$PYTHON" >&2
    exit 1
fi

VERIFY_ARGS=()
if [[ "$REQUIRE_ACCELERATOR" == "1" ]]; then
    VERIFY_ARGS+=("--require-accelerator")
fi
"$PYTHON" scripts/check_torch_build.py --constraints "$CONSTRAINTS_FILE" ${VERIFY_ARGS[@]+"${VERIFY_ARGS[@]}"}

if [[ -n "$EXTRAS" ]]; then
    INSTALL_TARGET=(-e ".[$EXTRAS]")
else
    INSTALL_TARGET=(-e ".")
fi

if ! "$PYTHON" -m pip install \
    --constraint "$CONSTRAINTS_FILE" \
    "${INSTALL_TARGET[@]}"; then
    printf '[torch-protection] pip failed.\n' >&2
    printf '[torch-protection] If the error mentions torch/torchaudio version conflicts, a dependency\n' >&2
    printf '[torch-protection] requires a newer build than the pinned host one. Upgrade the host PyTorch\n' >&2
    printf '[torch-protection] build instead of letting pip replace it:\n' >&2
    printf '[torch-protection]   https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/install-pytorch.html\n' >&2
    printf '[torch-protection]   https://pytorch.org/get-started/locally/\n' >&2
    exit 1
fi

# Fail if pip resolved a different build than the one pinned before installing.
"$PYTHON" scripts/check_torch_build.py --expect "$CONSTRAINTS_FILE" ${VERIFY_ARGS[@]+"${VERIFY_ARGS[@]}"}
