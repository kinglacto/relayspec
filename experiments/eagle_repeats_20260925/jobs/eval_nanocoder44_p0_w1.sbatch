#!/bin/bash
#SBATCH --job-name=er-eval_nanocoder44_p0_w1
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/eagle_repeats_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/eagle_repeats_logs/%x-%j.err
set -euo pipefail
mkdir -p /tmp/yashas.kotre/spec_decode
cd /tmp/yashas.kotre/spec_decode
# Never overwrite anything already on the node; then refuse stale or modified package files.
flock /tmp/yashas.kotre/spec_decode/.eagle-repeats-extract.lock tar --skip-old-files -xf /home/yashas.kotre/spec_decode/eagle_repeats_20260925.tar -C /tmp/yashas.kotre/spec_decode
sha256sum --quiet -c experiments/eagle_repeats_20260925/package_sha256.txt
flock /tmp/yashas.kotre/spec_decode/.eagle-repeats-extract.lock tar --skip-old-files -xf /home/yashas.kotre/spec_decode/eagle_repeats_20260925_releases.tar -C /tmp/yashas.kotre/spec_decode
exec timeout --signal=TERM 1740 bash experiments/eagle_repeats_20260925/worker.sh eval nanocoder 44 0 1 2
