#!/bin/bash
set -euo pipefail
r=/tmp/yashas.kotre/spec_decode/experiments/dflash_scaling_decay_20260913
for a in 8 24 64 128; do bash "$r/job.sh" "$1" 4096 "$a" "$2" check; done
bash "$r/job.sh" "$1" 16384 32 "$2" check
