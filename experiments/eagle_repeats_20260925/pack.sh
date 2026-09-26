#!/bin/bash
# Local, CPU only: build the package archive the Slurm jobs unpack, plus a jobs archive.
# Copy both to Turing afterwards (see README "Submission order"). Does not contact Turing.
set -euo pipefail
cd "$(dirname "$0")/../.."          # repo root
E=experiments/eagle_repeats_20260925
FILES="$E/pinned.py $E/capture.py $E/train_fit.py $E/evaluate_pass.py $E/build_sources.py $E/worker.sh $E/plan.json $E/test_wrappers.py
 $E/tokens/math_reused.json.gz $E/tokens/nanocoder_reused.json.gz $E/tokens/kicad_reused.json.gz
 experiments/phase1_eagle_auf_20260916/train.py experiments/phase1_eagle_auf_20260916/evaluate.py
 experiments/phase1_extensions_20260916/capture_eagle.py experiments/phase1_extensions_20260916/evaluate.py
 experiments/phase1_extensions_20260916/modules.py"
python3 "$E/test_wrappers.py" >/dev/null
sha256sum $FILES > "$E/package_sha256.txt"
mkdir -p "$E/release"
tar -cf "$E/release/eagle_repeats_20260925.tar" $FILES "$E/package_sha256.txt"
tar -cf "$E/release/eagle_repeats_jobs.tar" -C "$E/jobs" .
sha256sum "$E/release/eagle_repeats_20260925.tar" "$E/release/eagle_repeats_jobs.tar" | tee "$E/release/archives.sha256"
