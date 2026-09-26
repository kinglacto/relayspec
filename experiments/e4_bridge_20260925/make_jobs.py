#!/usr/bin/env python3
"""E4 tokenizer-bridge attribution: render Slurm scripts for the 12 canonical E4 cells.

Uses the unchanged E2 evaluator (experiments/paper_expansion_20260919/evaluate.py) with
--profile-bridge, i.e. the timing_E4_eval_104..115 commands prepared in timing_matrix.json,
pinned to node09 (T4 assets) with the E2 timing-job resources and environment.
Full jobs first unpack the audited release archive from shared home. Launches nothing.
"""
import json, shlex
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = 'experiments/paper_expansion_20260919'
m = json.loads((ROOT / EXP / 'timing_matrix.json').read_text())
cells = [e for e in m['evaluations'] if e['stage'] == 'E4']
assert len(cells) == 12
ORIG = 'experiments/dflash_phase2_remaining_20260915/artifacts/T4/fit/export/overrides.safetensors'
ARCHIVE = '/home/yashas.kotre/spec_decode/e4_bridge_releases_20260925.tar'


def command(e, preflight):
    ck = ORIG if 'subset42' in e['fit'] else f"{EXP}/fits/{e['fit']}/export/overrides.safetensors"
    args = [f'{EXP}/evaluate.py', '--method', 'mapped', '--temperature', '0', '--timing-pass', '0',
            '--pair', 'T4', '--task', e['workload'], '--checkpoint', ck, '--profile-bridge']
    return args + (['--preflight'] if preflight else [])


def script(name, args, minutes, release):
    unpack = f'tar -xf {ARCHIVE} -C /tmp/yashas.kotre/spec_decode\n' if release else ''
    return f'''#!/bin/bash
#SBATCH --job-name=e4-{name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node09
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time={minutes}
#SBATCH --output=/home/yashas.kotre/spec_decode/e4_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/e4_logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
{unpack}export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec timeout --signal=TERM {minutes*60-60} /home/yashas.kotre/opsd/.venv/bin/python {shlex.join(args)}
'''


jobs = HERE / 'jobs'; jobs.mkdir(exist_ok=True)
plan = []
for e in cells:
    tag = f"{e['fit'].split('_')[1]}_{e['workload']}"
    (jobs / f'{tag}_preflight.sbatch').write_text(script(tag + '-pf', command(e, True), 30, False))
    (jobs / f'{tag}.sbatch').write_text(script(tag, command(e, False), 60, True))
    plan.append(dict(id=e['id'], fit=e['fit'], workload=e['workload'], tag=tag, command=command(e, False)))
(HERE / 'plan.json').write_text(json.dumps(plan, indent=1) + '\n')
print('\n'.join(p['tag'] for p in plan))
