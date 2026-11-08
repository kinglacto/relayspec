#!/bin/bash
#SBATCH --job-name=e2b-col_fetch_pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=30
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e2b/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/e2b/e2b_supplement.tar -C /tmp/yashas.kotre/spec_decode
# verify under the extraction lock (other jobs re-extract the same files concurrently); retry briefly
ok=""; for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/e2b_t2_refit_20261107/required_files.sha256; then ok=1; break; fi; sleep 20; done; [ -n "$ok" ]
export E2B_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/e2b/code_bundle.tar | cut -d' ' -f1) E2B_SUPPLEMENT_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/e2b/e2b_supplement.tar | cut -d' ' -f1)
echo "E2B bundle $E2B_BUNDLE_SHA256 supplement $E2B_SUPPLEMENT_SHA256 node $(hostname) /tmp free $(df -BG --output=avail /tmp | tail -1)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM 1740 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e2b_t2_refit_20261107/e2b_fetch.py --stage collection_pf --dest /home/yashas.kotre/spec_decode/rebuttal/e2b/fetch
