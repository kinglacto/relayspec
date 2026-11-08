#!/bin/bash
#SBATCH --job-name=e4-evalpf_omnidraft_auf_nanocoder
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=20
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs_e4/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs_e4/%x-%j.err
set -euo pipefail
mkdir -p /tmp/yashas.kotre/spec_decode
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e4_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
for i in 1 2 3 4 5; do   # hash check under the extraction lock, with retries (concurrent re-extraction briefly removes files)
  if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/e4_baselines_auf_20261107/package_sha256.txt; then break; fi
  [ "$i" = 5 ] && { echo "E4: package hash check failed"; exit 4; }; sleep $((5 * i))
done
export E4_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/e4_code_bundle.tar | cut -d' ' -f1)
echo "E4 bundle $E4_BUNDLE_SHA256 node $(hostname) /tmp free $(df -BG --output=avail /tmp | tail -1)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec /home/yashas.kotre/.venv/bin/python /tmp/yashas.kotre/spec_decode/rebuttal/runs/e4_baselines_auf_20261107/e4_run.py --stage eval --arm omnidraft_auf --task nanocoder --key 42 --timeout-s 1110 --preflight
