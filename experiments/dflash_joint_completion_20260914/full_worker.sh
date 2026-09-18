#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4
export HF_HOME=$PWD/.cache/huggingface
export XDG_CACHE_HOME=$PWD/.cache
export TRITON_CACHE_DIR=$PWD/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=$PWD/.cache/torchinductor
export VLLM_CONFIG_ROOT=$PWD/.cache/vllm-config
R=experiments/dflash_joint_completion_20260914
PY=/home/yashas.kotre/opsd/.venv/bin/python
case "$1" in
 ar|native|mapped) "$PY" "$R/serving.py" --method "$1";;
 diagnostic) "$PY" "$R/capture.py"; "$PY" "$R/diagnose.py";;
 intervention) for variant in auf_half_mse decay_half_mse; do for task in math code; do "$PY" "$R/intervention_eval.py" --variant "$variant" --task "$task"; done; done;;
 *) exit 2;;
esac

"$PY" "$R/report.py"
if [[ "$1" == ar || "$1" == native || "$1" == mapped ]]; then "$PY" "$R/audit_serving.py"; fi
