#!/bin/bash
#SBATCH --job-name=er-fixvenv08
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=5
#SBATCH --output=/home/yashas.kotre/spec_decode/eagle_repeats_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/eagle_repeats_logs/%x-%j.err
# Restore the four symlinks node08's copy of .venv-eagle lacks (node09's copy has them; all 5,639 regular files match).
# Additive only: each link is created only if the path does not exist.
set -euo pipefail
V=/tmp/yashas.kotre/spec_decode/experiments/dflash_ready_20260913/.venv-eagle
cd "$V"
[ -e lib64 ] || ln -s lib lib64
[ -e bin/python3.12 ] || ln -s /home/yashas.kotre/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12 bin/python3.12
[ -e bin/python ] || ln -s python3.12 bin/python
[ -e bin/python3 ] || ln -s python3.12 bin/python3
bin/python -c "import torch, transformers, sys; print(sys.executable, torch.__version__, transformers.__version__)"
