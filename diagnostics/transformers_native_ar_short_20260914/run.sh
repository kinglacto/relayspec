#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
nvidia-smi --query-gpu=name,uuid --format=csv
sha256sum experiments/dflash_transformers_20260912/benchmark.py
bash experiments/dflash_transformers_20260912/run.sh --domain math --phase gate --suite fresh_native_ar_short_20260914 --dtype bfloat16 --methods ar native --max-tokens 256
cp experiments/dflash_transformers_20260912/measurements/math_bfloat16_gate_fresh_native_ar_short_20260914_part0.json diagnostics/transformers_native_ar_short_20260914/raw.json
