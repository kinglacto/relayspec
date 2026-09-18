#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_fivew_probes_20260912/probes.py export --native model_staging/dflash_qwen3_4b/draft --checkpoint experiments/dflash_auf32_20260912/modules/nanocoder_maps_full/maps_full/final.pt --kind delta_rank --training-seconds 165.36662476230413 --out experiments/dflash_ready_20260913/exports/nanocoder_extended_delta_rank_1024 --rank 1024
/home/yashas.kotre/opsd/.venv/bin/python experiments/dflash_fivew_probes_20260912/probes.py export --native model_staging/dflash_qwen3_4b/draft --checkpoint experiments/dflash_auf32_20260912/modules/nanocoder_maps_full/maps_full/final.pt --kind delta_rank --training-seconds 165.36662476230413 --out experiments/dflash_ready_20260913/exports/nanocoder_extended_delta_rank_2048 --rank 2048
