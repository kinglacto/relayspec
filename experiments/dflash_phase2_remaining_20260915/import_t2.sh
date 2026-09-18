#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_remaining_20260915
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/home/yashas.kotre/opsd/.venv/bin/python reuse.py --pair T2 --input ../dflash_phase2_final_20260915/artifacts/T2/reuse_candidates.json
