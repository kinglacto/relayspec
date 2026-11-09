#!/bin/bash
#SBATCH --job-name=e2a3-T4_code_p1
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=76
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_e2a3/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_e2a3/%x-%j.err
set -uo pipefail
cd /tmp/yashas.kotre/spec_decode || exit 1
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e2a3_code_bundle.tar -C /tmp/yashas.kotre/spec_decode || exit 1
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json || exit 1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
/home/yashas.kotre/.venv/bin/python -B -c 'import sys; sys.path.insert(0, "rebuttal/runs/e2a_fresh_transfer_20261106"); import e2a3_plan; e2a3_plan.guard()' || exit 1
gpulog() { echo "GPU[$1] $(date -Is) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-}"; nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader | sed "s/^/GPU[$1] /"; }
fail=0
gpulog start
gpulog T4_code_mapped_20260922_mapped_p1
timeout --signal=TERM 1332 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval.py --cohort code --pair T4 --task code --method mapped --temperature 0 --timing-pass 1 --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_t2_t4_20260923/fits/T4_subsetmatched_codealpaca_20260922_fivew/export/overrides.safetensors; rc=$?
echo "E2A3 RUN T4_code_mapped_20260922_mapped_p1 rc=$rc $(date -Is)"; [ $rc -eq 0 ] || fail=1
gpulog T4_code_mapped_20260923_mapped_p1
timeout --signal=TERM 1332 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval.py --cohort code --pair T4 --task code --method mapped --temperature 0 --timing-pass 1 --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_codealpaca_20260923_fivew/export/overrides.safetensors; rc=$?
echo "E2A3 RUN T4_code_mapped_20260923_mapped_p1 rc=$rc $(date -Is)"; [ $rc -eq 0 ] || fail=1
gpulog T4_code_mapped_20260924_mapped_p1
timeout --signal=TERM 1332 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval.py --cohort code --pair T4 --task code --method mapped --temperature 0 --timing-pass 1 --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_codealpaca_20260924_fivew/export/overrides.safetensors; rc=$?
echo "E2A3 RUN T4_code_mapped_20260924_mapped_p1 rc=$rc $(date -Is)"; [ $rc -eq 0 ] || fail=1
gpulog T4_code_native_native_ref_p1
timeout --signal=TERM 1332 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e2a_fresh_transfer_20261106/e2a3_eval_ref.py --root rep/p1 --cohort code --pair T4 --task code --method native --temperature 0 --timing-pass 1; rc=$?
echo "E2A3 RUN T4_code_native_native_ref_p1 rc=$rc $(date -Is)"; [ $rc -eq 0 ] || fail=1
gpulog end
exit $fail
