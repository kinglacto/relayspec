#!/bin/bash
#SBATCH --job-name=er-stage_node08
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/eagle_repeats_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/eagle_repeats_logs/%x-%j.err
set -euo pipefail
mkdir -p /tmp/yashas.kotre/spec_decode
cd /tmp/yashas.kotre/spec_decode
# Never overwrite anything already on the node; then refuse stale or modified package files.
flock /tmp/yashas.kotre/spec_decode/.eagle-repeats-extract.lock tar --skip-old-files -xf /home/yashas.kotre/spec_decode/eagle_repeats_20260925.tar -C /tmp/yashas.kotre/spec_decode
sha256sum --quiet -c experiments/eagle_repeats_20260925/package_sha256.txt
exec timeout --signal=TERM 1740 bash -c 'bash experiments/eagle_repeats_20260925/worker.sh stage math 43 && bash experiments/eagle_repeats_20260925/worker.sh stage math 44 && bash experiments/eagle_repeats_20260925/worker.sh stage nanocoder 43 && bash experiments/eagle_repeats_20260925/worker.sh stage nanocoder 44'
