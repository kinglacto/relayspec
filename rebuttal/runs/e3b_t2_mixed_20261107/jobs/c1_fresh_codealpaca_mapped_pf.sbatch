#!/bin/bash
#SBATCH --job-name=e3b-c1-fresh-codealpaca-mapped-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/e3b/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/e3b/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3b
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e3b_code_bundle.tar -C /tmp/yashas.kotre/spec_decode
# verify every pinned file under the extraction lock (other jobs re-extract concurrently); retry briefly
ok=""; for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/e3b_t2_mixed_20261107/required_files.sha256; then ok=1; break; fi; sleep 20; done; [ -n "$ok" ]
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
echo "E3B bundle $(sha256sum /home/yashas.kotre/spec_decode/rebuttal/e3b_code_bundle.tar | cut -d" " -f1) node $(hostname) free $(df -BG --output=avail /tmp/yashas.kotre/spec_decode | tail -1)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
exec timeout --signal=TERM 1740 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e3b_t2_mixed_20261107/e3b_eval.py --cohort fresh_codealpaca --pair T2 --task code --method mapped --temperature 0 --timing-pass 0 --checkpoint rebuttal/runs/e3b_t2_mixed_20261107/fits/T2_subsetmixed_20261107_fivew/export/overrides.safetensors --preflight
