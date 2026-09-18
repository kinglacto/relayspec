#!/bin/bash
# PREPARED ONLY. Each stage requires an explicit full_authorization.json receipt.
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
py=/home/yashas.kotre/opsd/.venv/bin/python
r=experiments/dflash_phase2_20260913/t4
case "${1:?capture, auf, decay, mse_eval, auf_eval or decay_eval}" in
 capture) "$py" "$r/capture.py" --full;;
 mse|auf|decay) "$py" "$r/train.py" --full --loss "$1";;
 body_auf) "$py" "$r/body_control.py" --full --loss auf;;
 body_decay) "$py" "$r/body_control.py" --full --loss decay;;
 body_auf_eval) "$py" "$r/evaluate.py" --full --method native --loss auf --native-export "$r/body_fits/auf";;
 body_decay_eval) "$py" "$r/evaluate.py" --full --method native --loss decay --native-export "$r/body_fits/decay";;
 ar_eval) "$py" "$r/evaluate.py" --full --method ar;;
 native_eval) "$py" "$r/evaluate.py" --full --method native;;
 mse_eval) "$py" "$r/evaluate.py" --full --loss mse;;
 unfitted_eval) "$py" "$r/evaluate.py" --full --loss unfitted;;
 auf_eval) "$py" "$r/evaluate.py" --full --loss auf;;
 decay_eval) "$py" "$r/evaluate.py" --full --loss decay;;
 *) exit 2;;
esac
