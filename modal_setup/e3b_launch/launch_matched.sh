#!/bin/bash
# usage: launch_matched.sh <pass> <timeout_s_per_run> <method1> [<method2> ...]
# One detached Modal L40S container runs the listed arms of the original-CodeAlpaca matched cell for one timing pass,
# back to back (same host). Run from the repo root.
set -euo pipefail
pass=$1 tmo=$2; shift 2
methods="$*"
name=e3b_codealpaca_matched_p${pass}_$(echo $methods | tr ' ' '-')_$(date +%Y%m%d_%H%M%S)
E=rebuttal/runs/e3b_t2_mixed_20261107
CK=$E/fits/T2_subsetmixed_20261107_fivew/export/overrides.safetensors
runs=""
for m in $methods; do
  runs="$runs echo RUN_START $m \$(date +%s); timeout --signal=TERM $tmo python modal_setup/e3b_modal_eval_matched.py --method $m --timing-pass $pass; echo RUN_END $m \$(date +%s);"
done
cmd="set -euo pipefail; sha256sum --quiet -c $E/required_files.sha256 && echo PINS_OK; \
mkdir -p \$(dirname $CK) && ln -s /work/data/e3b/overrides.safetensors $CK && sha256sum $CK; \
sha256sum experiments/dflash_matched_domain_20260922/data/frozen/codealpaca_confirmation.json experiments/dflash_matched_domain_20260922/data/frozen/codealpaca_warmup.json experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py; \
export SLURM_JOB_ID=modal-\$MODAL_TASK_ID E3B_MODAL_OUT=/work/results/$name/e3b OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1; \
echo SLURM_JOB_ID=\$SLURM_JOB_ID; nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm --format=csv; \
grep -m1 'model name' /proc/cpuinfo; nproc; $runs"
echo "$name"
RELAYSPEC_PACKAGES=$E RELAYSPEC_EXTRA=modal_setup/e3b_reference,experiments/dflash_matched_domain_20260922/data/frozen/codealpaca_confirmation.json,experiments/dflash_matched_domain_20260922/data/frozen/codealpaca_warmup.json \
  modal run --detach modal_setup/relayspec_modal.py::run --gpu L40S --name "$name" --cmd "$cmd"
