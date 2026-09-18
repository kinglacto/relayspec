#!/bin/bash
set -euo pipefail
export PATH=/home/yashas.kotre/opsd/.venv/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
unset PYTHONPATH VLLM_BATCH_INVARIANT
cd /tmp/yashas.kotre/spec_decode
shared=/home/yashas.kotre/spec_decode/phase2_shared_audit
if [ ! -f "$shared/T2_generated/approval.json" ]; then
 srun --nodes=1 --ntasks=1 --nodelist=node08 --gpus-per-task=1 --cpus-per-task=4 python "$shared/generate_t2.py" --preflight
fi
while [ ! -f "$shared/T2_generated/approval.json" ]; do sleep 5; done
srun --nodes=2 --ntasks=8 --ntasks-per-node=4 --gpus-per-task=1 --cpus-per-task=4 python "$shared/generate_t2.py" --workers 8
