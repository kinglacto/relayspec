#!/bin/bash
#SBATCH --job-name=e2a3-T4_codealpaca_p2
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=63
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
gpulog T4_codealpaca_native_native_ref_p2
timeout --signal=TERM 972 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e2a_fresh_transfer_20261106/e2a3_eval_matched.py --root rep/p2 --harness t2t4 --pair T4 --domain codealpaca --method native --timing-pass 2; rc=$?
echo "E2A3 RUN T4_codealpaca_native_native_ref_p2 rc=$rc $(date -Is)"; [ $rc -eq 0 ] || fail=1
gpulog T4_codealpaca_mapped_20260922_mapped_p2
timeout --signal=TERM 1152 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval_matched.py --harness t2t4 --pair T4 --domain codealpaca --method mapped --timing-pass 2; rc=$?
echo "E2A3 RUN T4_codealpaca_mapped_20260922_mapped_p2 rc=$rc $(date -Is)"; [ $rc -eq 0 ] || fail=1
gpulog T4_codealpaca_mapped_20260923_mapped_p2
timeout --signal=TERM 1152 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval_matched.py --harness seedext --pair T4 --domain codealpaca --method mapped --selection-seed 20260923 --timing-pass 2; rc=$?
echo "E2A3 RUN T4_codealpaca_mapped_20260923_mapped_p2 rc=$rc $(date -Is)"; [ $rc -eq 0 ] || fail=1
gpulog T4_codealpaca_mapped_20260924_mapped_p2
timeout --signal=TERM 1152 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e2a_fresh_transfer_20261106/e2a_eval_matched.py --harness seedext --pair T4 --domain codealpaca --method mapped --selection-seed 20260924 --timing-pass 2; rc=$?
echo "E2A3 RUN T4_codealpaca_mapped_20260924_mapped_p2 rc=$rc $(date -Is)"; [ $rc -eq 0 ] || fail=1
gpulog end
exit $fail
