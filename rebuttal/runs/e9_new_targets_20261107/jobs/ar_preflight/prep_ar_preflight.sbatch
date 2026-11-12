#!/bin/bash
#SBATCH --job-name=e9ar-prep_ar_preflight
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=15
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
echo "15d06a4929dc6a38348d39906f7227990091dd9f19fe249bbb6357765f07a589  /home/yashas.kotre/spec_decode/rebuttal/e9_code_bundle.tar" | sha256sum --strict -c -
echo "12dede8c1741d3e0b0c618e241e49fed9b84de85811716a2dbef16bfcf5fa8c5  /home/yashas.kotre/spec_decode/rebuttal/e9_ar/e9_ar_overlay_ar_preflight.tar" | sha256sum --strict -c -
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sh -c 'tar -xf /home/yashas.kotre/spec_decode/rebuttal/e9_code_bundle.tar -C /tmp/yashas.kotre/spec_decode && tar -xf /home/yashas.kotre/spec_decode/rebuttal/e9_ar/e9_ar_overlay_ar_preflight.tar -C /tmp/yashas.kotre/spec_decode'
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/e9_stage_receipt.json
sha256sum --strict -c - <<'SUMS'
0e0ec01d6abc91bd3ee36b5d1e2c5e9adb9347ce781fe7d4caf4cd12e8b56966  rebuttal/runs/e9_new_targets_20261107/e9_ar_eval.py
0b4700044150526d451407eeb4430ceb267984ec2585b031d96a3e5683016436  rebuttal/runs/e9_new_targets_20261107/execution_policy.json
SUMS
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd /tmp/yashas.kotre/spec_decode/rebuttal/runs/e9_new_targets_20261107 && /home/yashas.kotre/.venv/bin/python -c "import pinned; print(len(pinned.verify('eval')), 'pinned files verified')"
echo E9_AR_PREP_OK
