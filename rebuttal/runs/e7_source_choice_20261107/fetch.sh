#!/bin/bash
# Amendment A1: read-only copy of E7 node outputs for one gate into dist/node_copy/<gate>/ (a NEW folder per gate; nothing is
# overwritten locally; dist/ is excluded from bundles). Large tensors stay on node08 scratch.
#   fetch.sh <gate> [--rollouts] [--preflight-features] [--exports]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
GATE=$1; shift
DEST="$HERE/dist/node_copy/$GATE"
if [ -e "$DEST" ]; then echo "$DEST exists; choose a new gate name"; exit 1; fi
mkdir -p "$DEST"
N=/scratch/${NODE:-node08}/yashas.kotre/spec_decode/rebuttal/runs/e7_source_choice_20261107   # A2: NODE=node09 for evaluation outputs
EX=(--exclude 'features/' --exclude 'alignment_cache/' --exclude 'runtime_cache/' --exclude 'resume.pt' --exclude 'resume.tmp'
    --exclude 'proxy_snapshots/*/step*.pt' --exclude 'stream_*.pt' --exclude 'interface.pt' --exclude '*.tar' --exclude '__pycache__/'
    --exclude 'data/frozen/')
ROLL=(--exclude 'rollouts/')
EXP=(--exclude '*.safetensors')
for a in "$@"; do
  case $a in
    --rollouts) ROLL=();;
    --exports) EXP=();;
    --preflight-features) EX=(--include 'preflight_pair_collection/**/features/***' "${EX[@]}");;
  esac
done
rsync -a "${EX[@]}" "${ROLL[@]}" "${EXP[@]}" yashas.kotre@turing.iiit.ac.in:"$N/" "$DEST/"
echo "FETCHED $DEST $(du -sh "$DEST" | cut -f1)"
