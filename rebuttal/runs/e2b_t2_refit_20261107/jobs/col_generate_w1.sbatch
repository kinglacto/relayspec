#!/bin/bash
#SBATCH --job-name=e2b-col_generate_w1
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=240
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e2b/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e2b/e2b_supplement.tar -C /tmp/yashas.kotre/spec_decode
# verify under the extraction lock (other jobs re-extract the same files concurrently); retry briefly
ok=""; for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/e2b_t2_refit_20261107/required_files.sha256; then ok=1; break; fi; sleep 20; done; [ -n "$ok" ]
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export E2B_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/e2b/code_bundle.tar | cut -d' ' -f1) E2B_SUPPLEMENT_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/e2b/e2b_supplement.tar | cut -d' ' -f1)
echo "E2B bundle $E2B_BUNDLE_SHA256 supplement $E2B_SUPPLEMENT_SHA256 node $(hostname) /tmp free $(df -BG --output=avail /tmp | tail -1)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
avail=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
if ! ls -d /tmp/yashas.kotre/spec_decode/rebuttal/runs/e2b_t2_refit_20261107/pair_collection/T2/codealpaca/*/rollouts >/dev/null 2>&1 && [ "$avail" -lt 130 ]; then echo "E2B_DISK_GUARD: ${avail}G free on /tmp, need 130G (features ~96G)"; exit 3; fi
exec timeout --signal=TERM 14340 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e2b_t2_refit_20261107/e2b_collect.py --stage generate
