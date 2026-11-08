#!/bin/bash
#SBATCH --job-name=t1o-b1-fit-pf
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=90
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/t1o/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/t1o/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs/t1o
df -h /tmp/yashas.kotre/spec_decode | tail -1
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/t1o/code_bundle.tar -C /tmp/yashas.kotre/spec_decode
for i in 1 2 3 4 5 6; do if flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sha256sum --quiet -c rebuttal/runs/t1_objectives_20261107/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
export T1O_BUNDLE_SHA256=$(sha256sum /home/yashas.kotre/spec_decode/rebuttal/t1o/code_bundle.tar | cut -c1-64)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py --arm e6_both --preflight
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py --arm e6_perstream --preflight
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py --arm e6_fused --preflight
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py --arm e10_mse25_lr1e-3 --preflight
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py --arm e10_mse25_lr1e-4 --preflight
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py --arm e10_mse32_lr1e-3 --preflight
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py --arm e10_auf_lr1e-4 --preflight
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py --arm e10_auf_lr1e-3 --preflight
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py --arm e10_decay_lr1e-4 --preflight
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py --arm e10_decay_lr1e-3 --preflight
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py --arm e5_hybrid_l0.1 --preflight
timeout --signal=TERM 840 /home/yashas.kotre/.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 rebuttal/runs/t1_objectives_20261107/fit_phase2.py --arm e5_hybrid_l1 --preflight
