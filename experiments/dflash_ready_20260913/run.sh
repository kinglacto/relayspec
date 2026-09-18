#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
cd "$script_dir/../.."
: "${PYTHON_BIN:?Set the platform-specific Python interpreter}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
runner="$1"; shift
case "$runner" in dflash|eagle) exec "$PYTHON_BIN" "$script_dir/${runner}_benchmark.py" "$@";; *) echo 'Choose dflash or eagle' >&2; exit 2;; esac
