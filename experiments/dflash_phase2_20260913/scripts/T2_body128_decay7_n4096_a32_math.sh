#!/bin/bash
set -euo pipefail
cd "${SPEC_DECODE_ROOT:?set project root}"
python3 experiments/dflash_phase2_20260913/run.py --job T2_body128_decay7_n4096_a32_math
