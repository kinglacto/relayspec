#!/bin/bash
# usage: launch.sh <cohort> <task> <method> <pass> <timeout_s>   (run from the repo root; detached Modal L40S run)
set -euo pipefail
cohort=$1 task=$2 method=$3 pass=$4 tmo=$5
name=e3b_${cohort}_${method}_p${pass}_$(date +%Y%m%d_%H%M%S)
E=rebuttal/runs/e3b_t2_mixed_20261107
CK=$E/fits/T2_subsetmixed_20261107_fivew/export/overrides.safetensors
ckarg=""; [ "$method" = mapped ] && ckarg="--checkpoint $CK"
cmd="set -euo pipefail; sha256sum --quiet -c $E/required_files.sha256 && echo PINS_OK; \
mkdir -p \$(dirname $CK) && ln -s /work/data/e3b/overrides.safetensors $CK && sha256sum $CK; \
export SLURM_JOB_ID=modal-\$MODAL_TASK_ID E3B_MODAL_OUT=/work/results/$name/e3b OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1; \
echo SLURM_JOB_ID=\$SLURM_JOB_ID; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; \
timeout --signal=TERM $tmo python modal_setup/e3b_modal_eval.py --cohort $cohort --pair T2 --task $task --method $method --temperature 0 --timing-pass $pass $ckarg"
echo "$name"
RELAYSPEC_PACKAGES=$E RELAYSPEC_EXTRA=modal_setup/e3b_reference \
  modal run --detach modal_setup/relayspec_modal.py::run --gpu L40S --name "$name" --cmd "$cmd"
