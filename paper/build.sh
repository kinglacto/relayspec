#!/usr/bin/env bash
set -euo pipefail
paper_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$paper_dir"
python3 extra_sweep_tables.py
python3 plot_sweep.py
python3 build_history.py
python3 ../scripts/consolidate_agreement.py 1
"${TECTONIC_BIN:-tectonic}" -X compile main.tex --keep-logs --keep-intermediates
python3 verify_sweep.py
python3 verify_history.py
python3 check_submission.py
cp main.pdf steering_the_draft.pdf
# Public Phase 1 artifact; main.tex/main.pdf remain internal compiler names.
mkdir -p ../papers
if [ ! -L ../papers/phase1.pdf ]; then cp main.pdf ../papers/phase1.pdf; fi
python3 package_sweep.py
