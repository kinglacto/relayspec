set -eu
mkdir -p /scratch/node09/yashas.kotre/spec_decode/model_staging/dflash_qwen3_8b/
rsync -a --exclude=cache --exclude=measurements --exclude=validation --exclude=__pycache__ --exclude="*.log" /scratch/node08/yashas.kotre/spec_decode/model_staging/dflash_qwen3_8b/ /scratch/node09/yashas.kotre/spec_decode/model_staging/dflash_qwen3_8b/
mkdir -p /scratch/node09/yashas.kotre/spec_decode/model_staging/eagle3_qwen3_8b/
rsync -a --exclude=cache --exclude=measurements --exclude=validation --exclude=__pycache__ --exclude="*.log" /scratch/node08/yashas.kotre/spec_decode/model_staging/eagle3_qwen3_8b/ /scratch/node09/yashas.kotre/spec_decode/model_staging/eagle3_qwen3_8b/
mkdir -p /scratch/node09/yashas.kotre/spec_decode/model_staging/qwen3_8b_loras/gsm8k_sumit_seed0/
rsync -a --exclude=cache --exclude=measurements --exclude=validation --exclude=__pycache__ --exclude="*.log" /scratch/node08/yashas.kotre/spec_decode/model_staging/qwen3_8b_loras/gsm8k_sumit_seed0/ /scratch/node09/yashas.kotre/spec_decode/model_staging/qwen3_8b_loras/gsm8k_sumit_seed0/
mkdir -p /scratch/node09/yashas.kotre/spec_decode/model_staging/qwen3_8b_loras/codealpaca/
rsync -a --exclude=cache --exclude=measurements --exclude=validation --exclude=__pycache__ --exclude="*.log" /scratch/node08/yashas.kotre/spec_decode/model_staging/qwen3_8b_loras/codealpaca/ /scratch/node09/yashas.kotre/spec_decode/model_staging/qwen3_8b_loras/codealpaca/
mkdir -p /scratch/node09/yashas.kotre/spec_decode/experiments/dflash_qwen8b_20260913/router/serving/
rsync -a --exclude=cache --exclude=measurements --exclude=validation --exclude=__pycache__ --exclude="*.log" /scratch/node08/yashas.kotre/spec_decode/experiments/dflash_qwen8b_20260913/router/serving/ /scratch/node09/yashas.kotre/spec_decode/experiments/dflash_qwen8b_20260913/router/serving/
mkdir -p /scratch/node09/yashas.kotre/spec_decode/experiments/dflash_portable_deployment_20260913/
rsync -a --exclude=cache --exclude=measurements --exclude=validation --exclude=__pycache__ --exclude="*.log" /scratch/node08/yashas.kotre/spec_decode/experiments/dflash_portable_deployment_20260913/ /scratch/node09/yashas.kotre/spec_decode/experiments/dflash_portable_deployment_20260913/
mkdir -p /scratch/node09/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime/
rsync -a --exclude=cache --exclude=measurements --exclude=validation --exclude=__pycache__ --exclude="*.log" /scratch/node08/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime/ /scratch/node09/yashas.kotre/spec_decode/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime/
echo TRANSFER_COMPLETE
