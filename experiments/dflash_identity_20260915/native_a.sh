#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_20260913
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for TASK in math code; do
 /home/yashas.kotre/opsd/.venv/bin/python -c 'import evaluate; from pathlib import Path; evaluate.R=Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_identity_20260915/native_controls"); evaluate.main()' --config configs/T1.json --method native --task "$TASK"
done
