#!/bin/bash
#SBATCH --job-name=l9-pooled_maps_gate_c1_kicad
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=20
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_l9/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_l9/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l9_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export L9_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/l9_code_bundle.tar | cut -c1-64)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
unset SD_WARMUP_ALL_PREFILLS SD_STOP_ON_COLD SD_VERIFIER_AUDIT SD_POOLED_EXPORT SD_BODY_BANK
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/l9_serving_lora_20261107/node_check.py --role serve --bankset main
exec timeout --signal=TERM 1110 /home/yashas.kotre/.venv/bin/python rebuttal/runs/l9_serving_lora_20261107/l9_serve.py --arm pooled_maps --tag gate --clients 1 --bankset main --requests kicad_gate
