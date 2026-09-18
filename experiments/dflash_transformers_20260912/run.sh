#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
unset PYTHONPATH SD_VERIFIER_AUDIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HOME=$PWD/experiments/dflash_transformers_20260912/cache/hf
export TMPDIR=$PWD/ipc
mkdir -p "$HF_HOME" "$TMPDIR"
exec python experiments/dflash_transformers_20260912/benchmark.py "$@"
