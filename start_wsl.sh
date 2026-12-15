#!/bin/bash
# Current WSL runtime uses the py313 conda env with torch ROCm builds.
cd "$(dirname "$0")"
source .env

# Stale BNB overrides make bitsandbytes 0.50.0.dev0 look for a rocm1 library.
unset BNB_ROCM_VERSION BNB_ROCM_ARCH

PYTHON_BIN="${PYTHON_BIN:-/home/wayluk/miniforge3/envs/py313/bin/python}"
exec "$PYTHON_BIN" main.py
