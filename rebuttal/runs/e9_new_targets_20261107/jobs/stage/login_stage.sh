#!/bin/bash
# E9 adapter download on the Turing LOGIN node (no Slurm). Run by hand after setting stage_login_authorized in the
# bundled execution_policy.json; nothing is written outside ~/spec_decode/rebuttal/e9_login and ~/spec_decode/rebuttal/e9_stage.
set -euo pipefail
mkdir -p ~/spec_decode/rebuttal/e9_login
tar -xf /home/yashas.kotre/spec_decode/rebuttal/e9_code_bundle.tar -C ~/spec_decode/rebuttal/e9_login
cd ~/spec_decode/rebuttal/e9_login
/home/yashas.kotre/.venv/bin/python rebuttal/runs/e9_new_targets_20261107/stage_adapters.py --login "$@"
