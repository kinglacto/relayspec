#!/usr/bin/env python3
"""Render A8 Slurm scripts into jobs/ (rendering only)."""
from pathlib import Path
import common_a8 as C

HEAD = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
{gres}#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
{nice}#SBATCH --output=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/rebuttal/logs/%x-%j.err
"""
A8 = '/home/yashas.kotre/spec_decode/rebuttal/a8'
PY = '/home/yashas.kotre/.venv/bin/python'
LIMIT = {'math': 60, 'nanocoder': 90, 'kicad': 240}
out = Path(__file__).resolve().parent / 'jobs'
out.mkdir(exist_ok=True)


def gpu_job(name, campaign, session, cells, time):
    return HEAD.format(name=name, gres='#SBATCH --gres=gpu:1\n', cpus=8, mem='64G', time=time,
                       nice='#SBATCH --nice=1000\n') + f'bash {A8}/a8_session.sh {campaign} {session} {" ".join(cells)}\n'


dry = []
for (arm, dom) in C.RUNS:
    for cell in ['native_p0', 'full', 'k8']:
        dry.append(f'run {arm}_{dom} {cell}')
build = HEAD.format(name='a8-build', gres='', cpus=2, mem='32G', time=150, nice='') + f"""set -uo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd /tmp/yashas.kotre/spec_decode
{PY} {A8}/a8_check.py || exit 3
{PY} {A8}/a8_build.py || exit 4
FAIL=0
run() {{
  case $2 in native_p0) A="--method native --timing-pass 0";;
    full) R=$({PY} -c "import sys;sys.path.insert(0,'{A8}');import common_a8 as C;a,d='$1'.split('_');print(C.original_export(C.RUNS[(a,d)]))"); A="--method mapped --checkpoint $R --timing-pass 0";;
    k8) R=$({PY} -c "import sys;sys.path.insert(0,'{A8}');import common_a8 as C;a,d='$1'.split('_');print(C.truncated_export(C.RUNS[(a,d)],8))"); A="--method mapped --checkpoint $R --timing-pass 0";;
  esac
  {PY} {A8}/a8_eval.py --dry-gate --session $1 --cell $2 --campaign a8 --domain ${{1#*_}} $A --temperature 0 --workers 2 --worker 0 || FAIL=1
}}
""" + '\n'.join(dry) + '\necho A8_DRY_GATES_FAIL=$FAIL\nexit $FAIL\n'
(out / 'a8_build.sbatch').write_text(build)
(out / 'a8_preflight.sbatch').write_text(gpu_job('a8-preflight', 'a8pre', 'maps_math', ['native_p0', 'full', 'k8'], 30))
cells = ['native_p0', 'full'] + [f'k{k}' for k in sorted(C.RANKS, reverse=True)] + ['native_p1']
for arm in C.ARMS:
    for dom in C.DOMAINS:
        (out / f'a8_{arm}_{dom}.sbatch').write_text(gpu_job(f'a8-{arm}_{dom}', 'a8', f'{arm}_{dom}', cells, LIMIT[dom]))
print(sorted(p.name for p in out.iterdir()))
