#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${SD_DOMAIN:?}" "${PYTHON_BIN:?}"
ROOT=$(cd ../.. && pwd)
CHECKPOINT="$ROOT/experiments/dflash_auf32_20260912/modules/${SD_DOMAIN}_maps_full/maps_full/final.pt"
NATIVE="$ROOT/model_staging/dflash_qwen3_4b/draft"
SUMMARY="$(dirname "$CHECKPOINT")/summary.json"
FIT=$($PYTHON_BIN -c 'import json,sys;print(json.load(open(sys.argv[1]))["training_seconds"])' "$SUMMARY")
mkdir -p validation setup results
$PYTHON_BIN -m unittest discover -s . -p test_math.py > validation/cpu_math.txt 2>&1
for kind in full reparameterized whole_rank delta_rank; do
 ranks=2
 [[ "$kind" == whole_rank || "$kind" == delta_rank ]] && ranks="1 2"
 for rank in $ranks; do
  tag="${kind}_r${rank}";exportdir="exports/${SD_DOMAIN}_${tag}"
  $PYTHON_BIN probes.py export --native "$NATIVE" --checkpoint "$CHECKPOINT" --kind "$kind" --rank "$rank" --training-seconds "$FIT" --out "$exportdir"
  $PYTHON_BIN validate_export.py --export "$exportdir"
  bash run_eval.sh --export "$exportdir" --tag "$tag"
 done
done
$PYTHON_BIN -c 'from pathlib import Path;import os;Path("results/"+os.environ["SD_DOMAIN"]+"_STAGE1_GATE_COMPLETE").write_text("Rank1/2, full and reparameterization gates finished; full evaluations require audit/release; geometry and later stages remain.\n")'
