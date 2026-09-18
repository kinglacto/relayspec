#!/bin/bash
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
E=experiments/dflash_small_scaling_20260916
PY=/home/yashas.kotre/opsd/.venv/bin/python
stage=$1; domain=$2; n=$3
export SD_DOMAIN=$domain SD_EXAMPLES=$n SD_ANCHORS=32 SD_OBJECTIVE=auf
IFS=',' read -ra DEV <<< "$CUDA_VISIBLE_DEVICES"
if [ "$stage" = gate ] && [ "$domain" != T1 ]; then "$PY" "$E/prepare.py" "$(hostname)" "$domain"; fi
if [ "$stage" != gate ] && [ "$stage" != audit ]; then test -f "$E/validation/${domain}_approved.json"; fi
if [ "$stage" != eval ] && [ "$stage" != audit ] && [ "$stage" != evaltask ]; then
 if [ "$domain" = T1 ]; then
 "$PY" -m torch.distributed.run --standalone --nproc_per_node=2 "$E/p2_train.py" --config experiments/dflash_phase2_20260913/configs/T1.json --cell "T1_small_mse25_n${n}_e3" --loss mse --segment prompt_response
 else
 "$PY" -m torch.distributed.run --standalone --nproc_per_node=2 "$E/p1/train.py" --kind maps_full --tag "$domain" --output-tag "${domain}_n${n}_a32" --epochs 1 --max-steps "$((n/8))"
 fi
fi
if [ "$stage" = fit ]; then exit 0;fi
if [ "$stage" = evaltask ]; then
 "$PY" "$E/p2_eval.py" --config experiments/dflash_phase2_20260913/configs/T1.json --method mapped --cell "T1_small_mse25_n${n}_e3" --task "$4"
 exit 0
fi
if [ "$domain" = T1 ]; then
 for w in 0 1; do (
 export CUDA_VISIBLE_DEVICES=${DEV[$w]}
 if [ "$w" = 0 ]; then tasks='math gsm'; else tasks='code chat'; fi
 for t in $tasks; do
  args=();if [ "$stage" = gate ] || [ "$stage" = audit ]; then args+=(--preflight);fi
  "$PY" "$E/p2_eval.py" --config experiments/dflash_phase2_20260913/configs/T1.json --method mapped --cell "T1_small_mse25_n${n}_e3" --task "$t" "${args[@]}"
 done
 ) & done
else
 for w in 0 1; do (
 export CUDA_VISIBLE_DEVICES=${DEV[$w]}
 phase=full;args=();if [ "$stage" = gate ]; then phase=gate;args+=(--max-tokens 64);fi
 "$PY" "$E/p1_eval.py" --domain "$domain" --suite "small_n${n}" --phase "$phase" --methods "small_n${n}" --worker "$w" --workers 2 "${args[@]}"
 ) & done
fi
status=0;for pid in $(jobs -p);do wait "$pid" || status=1;done;exit "$status"
