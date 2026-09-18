#!/bin/bash
set -euo pipefail

worker="$1"
exec bash /tmp/yashas.kotre/spec_decode/experiments/dflash_transformers_20260912/run.sh \
  --domain kicad \
  --suite fp32_full128_8k \
  --phase full \
  --dtype float32 \
  --attention sdpa \
  --worker "$worker" \
  --workers 8 \
  --methods ar native maps_full \
  --max-tokens 8192
