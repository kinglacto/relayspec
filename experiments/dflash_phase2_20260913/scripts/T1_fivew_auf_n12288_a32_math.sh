#!/bin/bash
set -euo pipefail
cd "${SPEC_DECODE_ROOT:?set project root}"
python3 experiments/dflash_phase2_20260913/run.py --job T1_fivew_auf_n12288_a32_math
