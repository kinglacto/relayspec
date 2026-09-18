#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${PYTHON_BIN:?Set pinned environment Python}"
# Optional retraining only. Default is frozen-router reuse via prepare_inputs.py.
"$PYTHON_BIN" prepare_router_data.py
"$PYTHON_BIN" train_router.py
mkdir -p setup/router
cp modules/router.npz modules/vocabulary.json setup/router/
# build_requests requires the original previous_requests.json reference input.
test -f setup/previous_requests.json
"$PYTHON_BIN" build_requests.py
"$PYTHON_BIN" -c 'import json; assert not json.load(open("setup/missing_references.json")), "New router decisions require selected-target references before evaluation"'
