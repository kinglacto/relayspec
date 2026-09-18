#!/bin/bash
set -euo pipefail
umask 077
base=/tmp/yashas.kotre/spec_decode
run=$base/experiments/dflash_transfer_cost_pilot_20260905
cd "$run"
export HF_HOME="$base/datasets/hf_cache"
export XDG_CACHE_HOME="$run/setup/cache"
export VLLM_CACHE_ROOT="$run/setup/cache/vllm"
export TORCHINDUCTOR_CACHE_DIR="$run/setup/cache/inductor"
export TRITON_CACHE_DIR="$run/setup/cache/triton"
export TMPDIR="$base/ipc"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8
export VLLM_USE_V2_MODEL_RUNNER=0
mkdir -p "$TMPDIR"
export SD_TRANSFER_MODE=mapped
export SD_VERIFIER_AUDIT="$run/validation/verifier_mapped.jsonl"
export PYTHONPATH="$run/common/audit_extension:$run/common/runtime_v3:$run/common"
timeout 600 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/mapped_gate.py" > "$run/validation/mapped_contract.log" 2>&1
timeout 900 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" mapped --count 32 --tag mapped_audit > "$run/validation/mapped_audit.log" 2>&1
export PYTHONPATH="$run/common"
unset SD_TRANSFER_MODE SD_VERIFIER_AUDIT
timeout 900 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/interface_cost.py" > "$run/validation/interface_cost.log" 2>&1
export PYTHONPATH="$run/common/runtime_v3:$run/common"
export SD_TRANSFER_MODE=mapped
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,uuid,name,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv -l 5 > "$run/setup/telemetry-$SLURM_JOB_ID.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
timeout 18000 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" mapped --split eval --count 1024 --repeat 0 --tag final > "$run/setup/final_mapped_r0.log" 2>&1
timeout 18000 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" mapped --split eval --count 128 --repeat 1 --tag final > "$run/setup/final_mapped_r1.log" 2>&1
timeout 18000 /home/yashas.kotre/opsd/.venv/bin/python "$run/common/benchmark_final.py" mapped --split eval --count 128 --repeat 2 --tag final > "$run/setup/final_mapped_r2.log" 2>&1
