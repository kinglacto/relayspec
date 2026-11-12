#!/bin/bash
# A8 session runner (README section 3): a8_session.sh <campaign> <session> <cell> [<cell> ...]
# Runs every cell sequentially on this job's single GPU; logs the GPU UUID before each evaluation; a failed evaluation
# is recorded (rc) and the session continues; exits non-zero if any evaluation failed.
set -uo pipefail
CAMPAIGN=$1; SESSION=$2; shift 2
ARM=${SESSION%_*}; DOM=${SESSION#*_}
A8=/home/yashas.kotre/spec_decode/rebuttal/a8
NODE=/tmp/yashas.kotre/spec_decode
PY=/home/yashas.kotre/.venv/bin/python
case $DOM in kicad) TMO=2400;; *) TMO=720;; esac
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd $NODE
gpu() { echo "GPU[$1] $(date -Is) CVD=${CUDA_VISIBLE_DEVICES:-} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-}"; nvidia-smi --query-gpu=index,uuid,name,clocks.max.sm --format=csv,noheader; }
$PY $A8/a8_check.py || exit 3
RUN=$($PY -c "import sys;sys.path.insert(0,'$A8');import common_a8 as C;print(C.RUNS[('$ARM','$DOM')])")
gpu start
FAIL=0
for CELL in "$@"; do
  case $CELL in
    native_p0) ARGS="--method native --timing-pass 0";;
    native_p1) ARGS="--method native --timing-pass 1";;
    full) ARGS="--method mapped --checkpoint $NODE/rebuttal/runs/l1_lora_sweep_20261107/fits/$RUN/export/model.safetensors --timing-pass 0";;
    k*) ARGS="--method mapped --checkpoint $NODE/rebuttal/runs/a8_lowrank_truncation_20261111/exports/${RUN}_${CELL}/model.safetensors --timing-pass 0";;
    *) echo "bad cell $CELL"; exit 4;;
  esac
  gpu "$CELL"
  T0=$(date +%s)
  timeout --signal=TERM $TMO $PY $A8/a8_eval.py --session $SESSION --cell $CELL --campaign $CAMPAIGN --domain $DOM $ARGS --temperature 0 --workers 2 --worker 0 > >(grep -v '^EVAL ' ) 2>&1
  RC=$?
  echo "A8_CELL_RC session=$SESSION cell=$CELL rc=$RC seconds=$(( $(date +%s) - T0 ))"
  [ $RC -ne 0 ] && FAIL=1
done
gpu end
exit $FAIL
