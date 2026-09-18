#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
unset PYTHONPATH SD_VERIFIER_AUDIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HOME=$PWD/experiments/dflash_transformers_20260912/cache/hf
export TMPDIR=$PWD/ipc
R=diagnostics/vllm_native_mapper_20260914
IFS=',' read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
for domain in math kicad nanocoder; do
 for profile in optimized fixed_graph invariant_compiled; do
  CUDA_VISIBLE_DEVICES=${devices[0]} python "$R/benchmark.py" --domain "$domain" --profile "$profile" --side native > "$R/${domain}_${profile}_native.log" 2>&1 &
  left=$!
  CUDA_VISIBLE_DEVICES=${devices[1]} python "$R/benchmark.py" --domain "$domain" --profile "$profile" --side mapped > "$R/${domain}_${profile}_mapped.log" 2>&1 &
  right=$!
  wait "$left" || echo "FAILED $domain $profile native"
  wait "$right" || echo "FAILED $domain $profile mapped"
 done
done
