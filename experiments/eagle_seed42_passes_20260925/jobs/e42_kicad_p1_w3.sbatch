#!/bin/bash
#SBATCH --job-name=e42_kicad_p1_w3
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=60
#SBATCH --output=/home/yashas.kotre/spec_decode/eagle_seed42_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/eagle_seed42_logs/%x-%j.err
set -euo pipefail
mkdir -p /tmp/yashas.kotre/spec_decode
cd /tmp/yashas.kotre/spec_decode
tar --skip-old-files -xf /home/yashas.kotre/spec_decode/eagle_seed42_passes_20260925.tar -C /tmp/yashas.kotre/spec_decode
sha256sum --quiet -c experiments/eagle_seed42_passes_20260925/package_sha256.txt
# Same environment as the pass-0 worker (phase1_eagle_auf_20260916/worker.sh).
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec timeout --signal=TERM 3540 experiments/dflash_ready_20260913/.venv-eagle/bin/python experiments/eagle_seed42_passes_20260925/evaluate_seed42_pass.py --timing-pass 1 --domain kicad --kind eagle --worker 3 --workers 4
