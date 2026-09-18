#!/usr/bin/env bash
set -euo pipefail

base=/tmp/yashas.kotre/spec_decode
export PYTHONPATH="$base/sources/dflash-0.1.0"
export HF_HOME="$base/datasets/hf_cache"

exec "$base/sources/dflash-0.1.0/bin/dflash" benchmark transformers \
  --model "$base/model_staging/dflash_qwen3_4b/target" \
  --draft "$base/model_staging/dflash_qwen3_4b/draft" \
  --dataset gsm8k \
  --max-samples 128 \
  --max-new-tokens 256 \
  --temperature 0 \
  --reasoning off
