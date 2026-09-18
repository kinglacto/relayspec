#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 collect_serving.py
python3 build_assets.py
python3 ../../scripts/consolidate_agreement.py 2
tectonic -X compile main.tex --keep-logs --keep-intermediates > build.log 2>&1
python3 check_paper.py
mkdir -p ../../papers
cp main.pdf ../../papers/phase2.pdf
python3 package_source.py
