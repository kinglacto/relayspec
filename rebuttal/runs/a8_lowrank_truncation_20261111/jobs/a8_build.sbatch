#!/bin/bash
#SBATCH --job-name=a8-build
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=150
#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.err
set -uo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd /tmp/yashas.kotre/spec_decode
/home/yashas.kotre/.venv/bin/python /home/yashas.kotre/spec_decode/rebuttal/a8/a8_check.py || exit 3
/home/yashas.kotre/.venv/bin/python /home/yashas.kotre/spec_decode/rebuttal/a8/a8_build.py || exit 4
FAIL=0
run() {
  case $2 in native_p0) A="--method native --timing-pass 0";;
    full) R=$(/home/yashas.kotre/.venv/bin/python -c "import sys;sys.path.insert(0,'/home/yashas.kotre/spec_decode/rebuttal/a8');import common_a8 as C;a,d='$1'.split('_');print(C.original_export(C.RUNS[(a,d)]))"); A="--method mapped --checkpoint $R --timing-pass 0";;
    k8) R=$(/home/yashas.kotre/.venv/bin/python -c "import sys;sys.path.insert(0,'/home/yashas.kotre/spec_decode/rebuttal/a8');import common_a8 as C;a,d='$1'.split('_');print(C.truncated_export(C.RUNS[(a,d)],8))"); A="--method mapped --checkpoint $R --timing-pass 0";;
  esac
  /home/yashas.kotre/.venv/bin/python /home/yashas.kotre/spec_decode/rebuttal/a8/a8_eval.py --dry-gate --session $1 --cell $2 --campaign a8 --domain ${1#*_} $A --temperature 0 --workers 2 --worker 0 || FAIL=1
}
run maps_math native_p0
run maps_math full
run maps_math k8
run maps_kicad native_p0
run maps_kicad full
run maps_kicad k8
run maps_nanocoder native_p0
run maps_nanocoder full
run maps_nanocoder k8
run direct_math native_p0
run direct_math full
run direct_math k8
run direct_kicad native_p0
run direct_kicad full
run direct_kicad k8
run direct_nanocoder native_p0
run direct_nanocoder full
run direct_nanocoder k8
echo A8_DRY_GATES_FAIL=$FAIL
exit $FAIL
