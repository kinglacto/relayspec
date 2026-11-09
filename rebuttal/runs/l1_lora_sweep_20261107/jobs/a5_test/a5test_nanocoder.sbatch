#!/bin/bash
#SBATCH --job-name=l1-a5test_nanocoder
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=90
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_l1/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_l1/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l1_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/l1_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
GPULOG=rebuttal/runs/l1_lora_sweep_20261107/a5_gpu/a5test_nanocoder_${SLURM_JOB_ID}.log
mkdir -p "$(dirname "$GPULOG")"
FAILED=0
gpu() {  # same-GPU record: environment + nvidia-smi (all visible GPUs and the CUDA_VISIBLE_DEVICES one)
  { echo "### $1 $(date -Is) job=${SLURM_JOB_ID} host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset} SLURM_STEP_GPUS=${SLURM_STEP_GPUS:-unset} GPU_DEVICE_ORDINAL=${GPU_DEVICE_ORDINAL:-unset}"
    nvidia-smi --query-gpu=index,uuid,name,clocks.max.sm --format=csv || echo "nvidia-smi failed"
    echo "# -i ${CUDA_VISIBLE_DEVICES:-0}"; nvidia-smi --query-gpu=index,uuid,name,clocks.max.sm --format=csv -i "${CUDA_VISIBLE_DEVICES:-0}" || echo "nvidia-smi -i failed"
  } 2>&1 | tee -a "$GPULOG"
}
tgpu() {  # the UUID torch sees as device 0
  { echo "### torch $1 $(date -Is)"; /home/yashas.kotre/.venv/bin/python -B -c 'import torch; p = torch.cuda.get_device_properties(0); print("TORCH_DEVICE", torch.cuda.device_count(), p.name, "uuid", p.uuid, flush=True)' || echo "torch uuid query failed"; } 2>&1 | tee -a "$GPULOG"
}
run() {  # run TAG TIMEOUT_S ARGS...; a failed evaluation is recorded and the job continues
  local t=$1 lim=$2; shift 2; gpu "before $t"; local rc=0
  timeout --signal=TERM "$lim" /home/yashas.kotre/.venv/bin/python "$@" || rc=$?
  echo "### done $t $(date -Is) rc=$rc" | tee -a "$GPULOG"; [ "$rc" -eq 0 ] || FAILED=1
}
gpu start
tgpu start
run p0_native 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method native --temperature 0 --timing-pass 0 --campaign a5
run p0_maps_full_s43 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method mapped --temperature 0 --timing-pass 0 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset43_maps_full_lr1e-4/export/model.safetensors --campaign a5
run p0_maps_full_s44 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method mapped --temperature 0 --timing-pass 0 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset44_maps_full_lr1e-4/export/model.safetensors --campaign a5
run p0_fusion_delta_s43 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method mapped --temperature 0 --timing-pass 0 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset43_fusion_delta_lr3e-4/export/model.safetensors --campaign a5
run p0_fusion_delta_s44 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method mapped --temperature 0 --timing-pass 0 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset44_fusion_delta_lr3e-4/export/model.safetensors --campaign a5
run p1_native 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method native --temperature 0 --timing-pass 1 --campaign a5
run p1_maps_full_s43 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method mapped --temperature 0 --timing-pass 1 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset43_maps_full_lr1e-4/export/model.safetensors --campaign a5
run p1_maps_full_s44 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method mapped --temperature 0 --timing-pass 1 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset44_maps_full_lr1e-4/export/model.safetensors --campaign a5
run p1_fusion_delta_s43 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method mapped --temperature 0 --timing-pass 1 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset43_fusion_delta_lr3e-4/export/model.safetensors --campaign a5
run p1_fusion_delta_s44 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method mapped --temperature 0 --timing-pass 1 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset44_fusion_delta_lr3e-4/export/model.safetensors --campaign a5
run p2_native 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method native --temperature 0 --timing-pass 2 --campaign a5
run p2_maps_full_s43 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method mapped --temperature 0 --timing-pass 2 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset43_maps_full_lr1e-4/export/model.safetensors --campaign a5
run p2_maps_full_s44 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method mapped --temperature 0 --timing-pass 2 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset44_maps_full_lr1e-4/export/model.safetensors --campaign a5
run p2_fusion_delta_s43 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method mapped --temperature 0 --timing-pass 2 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset43_fusion_delta_lr3e-4/export/model.safetensors --campaign a5
run p2_fusion_delta_s44 600 rebuttal/runs/l1_lora_sweep_20261107/l1_eval.py --split test --domain nanocoder --method mapped --temperature 0 --timing-pass 2 --checkpoint rebuttal/runs/l1_lora_sweep_20261107/fits/4b_nanocoder_subset44_fusion_delta_lr3e-4/export/model.safetensors --campaign a5
gpu end
tgpu end
echo "### A5 job finished FAILED=$FAILED" | tee -a "$GPULOG"
exit "$FAILED"
