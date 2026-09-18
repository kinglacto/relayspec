#!/bin/bash
set -euo pipefail
# Prepared only: no serving job has been submitted. Requires budget reservation and AR preflight audit.
cd /tmp/yashas.kotre/spec_decode/experiments/dflash_phase2_optimized_20260915
test -f artifacts/T3/validation/ar_release.json || { echo "AR-specific preflight review required"; exit 1; }
exec bash full.sh T3 ar
