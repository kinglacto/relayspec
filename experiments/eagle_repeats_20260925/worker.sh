#!/bin/bash
# Stage dispatcher for EAGLE repeat fits. Runs from /tmp/yashas.kotre/spec_decode inside Slurm.
# Interpreters are the historical ones: opsd venv for capture/staging (phase1_extensions worker.sh),
# the pinned EAGLE venv for training/evaluation (phase1_eagle_auf worker.sh).
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
[ -n "${SLURM_JOB_ID:-}" ] || { echo 'GPU/staging work requires a Slurm allocation' >&2; exit 2; }
E=experiments/eagle_repeats_20260925
OPSD=/home/yashas.kotre/opsd/.venv/bin/python
EAGLE=experiments/dflash_ready_20260913/.venv-eagle/bin/python
stage="$1"; domain="$2"; seed="$3"; shift 3
export EAGLE_REPEAT_SEED="$seed"
case "$stage" in
 stage)   "$OPSD" "$E/build_sources.py" --domain "$domain" --seed "$seed" ;;
 capgate) "$OPSD" "$E/capture.py" --domain "$domain" --gate ;;
 capture) "$OPSD" "$E/capture.py" --domain "$domain" ;;
 fitgate) "$EAGLE" "$E/train_fit.py" --domain "$domain" --gate
          "$EAGLE" "$E/evaluate_pass.py" --domain "$domain" --kind eagle --preflight ;;
 fit)     "$EAGLE" -m torch.distributed.run --standalone --nproc_per_node=2 "$E/train_fit.py" --domain "$domain" ;;
 eval)    pass="$1"; worker="$2"; workers="$3"
          "$EAGLE" "$E/evaluate_pass.py" --timing-pass "$pass" --domain "$domain" --kind eagle --worker "$worker" --workers "$workers" ;;
 *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
