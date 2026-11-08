#!/bin/bash
#SBATCH --job-name=e3sb-mapped_chat_s20260924-p0
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=130
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/e3_specbench/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/e3_specbench/%x-%j.err
set -euo pipefail
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/e3_specbench /tmp/yashas.kotre/spec_decode
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
echo "e3-specbench $SLURM_JOB_ID host $(hostname) bundle $(sha256sum /home/yashas.kotre/spec_decode/rebuttal/code_bundle.tar | cut -c1-64)"
for i in 1 2 3 4 5; do   # node check under the shared extraction lock, with retries
  if flock -s /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock /home/yashas.kotre/.venv/bin/python rebuttal/runs/e3_t4_mixed_20261107/specbench/node_check.py --arm mapped_chat_s20260924 --stage full; then break; fi
  [ "$i" = 5 ] && { echo "E3-SB: node check failed" >&2; exit 4; }; sleep $((10 * i))
done
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e3_t4_mixed_20261107/specbench/specbench_eval.py --shard 0 --pair T4 --task chat --method mapped --temperature 0 --timing-pass 0 --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260924_fivew/export/overrides.safetensors
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e3_t4_mixed_20261107/specbench/specbench_eval.py --shard 1 --pair T4 --task chat --method mapped --temperature 0 --timing-pass 0 --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260924_fivew/export/overrides.safetensors
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e3_t4_mixed_20261107/specbench/specbench_eval.py --shard 2 --pair T4 --task chat --method mapped --temperature 0 --timing-pass 0 --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260924_fivew/export/overrides.safetensors
timeout --signal=TERM 1800 /home/yashas.kotre/.venv/bin/python rebuttal/runs/e3_t4_mixed_20261107/specbench/specbench_eval.py --shard 3 --pair T4 --task chat --method mapped --temperature 0 --timing-pass 0 --checkpoint /home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits/T4_subsetmatched_chat_20260924_fivew/export/overrides.safetensors
