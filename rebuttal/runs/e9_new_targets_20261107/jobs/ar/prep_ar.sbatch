#!/bin/bash
#SBATCH --job-name=e9ar-prep_ar
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=15
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
echo "15d06a4929dc6a38348d39906f7227990091dd9f19fe249bbb6357765f07a589  /home/yashas.kotre/spec_decode/rebuttal/e9_code_bundle.tar" | sha256sum --strict -c -
echo "4b9271ed98f81fe1a7040544277eded347ebe359e221c650cdd982eb87294573  /home/yashas.kotre/spec_decode/rebuttal/e9_ar/e9_ar_overlay_ar.tar" | sha256sum --strict -c -
flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock sh -c 'tar -xf /home/yashas.kotre/spec_decode/rebuttal/e9_code_bundle.tar -C /tmp/yashas.kotre/spec_decode && tar -xf /home/yashas.kotre/spec_decode/rebuttal/e9_ar/e9_ar_overlay_ar.tar -C /tmp/yashas.kotre/spec_decode'
test -f /tmp/yashas.kotre/spec_decode/model_staging/rebuttal_stage_receipt.json
test -f /tmp/yashas.kotre/spec_decode/model_staging/e9_stage_receipt.json
sha256sum --strict -c - <<'SUMS'
0e0ec01d6abc91bd3ee36b5d1e2c5e9adb9347ce781fe7d4caf4cd12e8b56966  rebuttal/runs/e9_new_targets_20261107/e9_ar_eval.py
0b4700044150526d451407eeb4430ceb267984ec2585b031d96a3e5683016436  rebuttal/runs/e9_new_targets_20261107/execution_policy.json
58caff39c9107eaa9cd5c0d07c0d83b6b60b059c3ac13050ce909d7fb294e6e6  rebuttal/runs/e9_new_targets_20261107/validation/eval_b3ed4b5e835918b79aab1ca9d1ba44ae83c0aca1708256b950a5383222edc07b_release.json
dfb8dca266d1e35c8faed06b4755a35eba542749ac387cfe099ca82cd2c8fd69  rebuttal/runs/e9_new_targets_20261107/validation/eval_dac113955e72c916d0b771086fe88a0942480fe2074bb18db70e9b6ddf7c747e_release.json
ad04a9d972330101b94e7e758a578528d87cf5396ce6e7ff1e61141278de3d23  rebuttal/runs/e9_new_targets_20261107/validation/eval_9a6d1ed48ddb4616f4de6fb833719296432c6f712eb9f12964af7bf6df5f1f3d_release.json
942520d461760cb054ee32fd1d75277d090f4fc60f631bf5a7288c294c5af26b  rebuttal/runs/e9_new_targets_20261107/validation/eval_d2e5729b5906caf1864a071ef06f6d4fb99c091dab370ee2381f99c24f14309e_release.json
4401d897f1b13e2bc0c88bfb63dfa1b19b9557818db18aea680f828fc4172e00  rebuttal/runs/e9_new_targets_20261107/validation/eval_989f001864b73455719b8ceb36c63cef378b42f3231b1af94dc28699142b8f7e_release.json
6e4abe0ca6698cd8418da325525b42e543481595cbb15f0e830a3dd473607a1c  rebuttal/runs/e9_new_targets_20261107/validation/eval_232b8935ea1f4f931d4e48e315df705bbd61f39ed8374e56b998eba01deb170b_release.json
SUMS
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
cd /tmp/yashas.kotre/spec_decode/rebuttal/runs/e9_new_targets_20261107 && /home/yashas.kotre/.venv/bin/python -c "import pinned; print(len(pinned.verify('eval')), 'pinned files verified')"
echo E9_AR_PREP_OK
