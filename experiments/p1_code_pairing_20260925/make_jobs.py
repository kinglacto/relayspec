#!/usr/bin/env python3
"""P1: pair the code comparison of the in-domain table. Renders Slurm scripts; launches nothing.

LCB cells   : each CodeAlpaca in-domain fit (T1/T2/T4 x 3 selection seeds) on the Table 1
              LiveCodeBench cohort, via the unchanged E2 evaluator (timing pass is in its contract).
CA cells    : each NuminaMath fit (original, subset43, subset44) on the fixed CodeAlpaca heldout,
              via eval_codealpaca.py (minimal copy of the matched-domain evaluator).
CA native   : the native drafter on the CodeAlpaca heldout with the same evaluator.
Every cell has three timing passes. Two dependency lanes per node keep the total at 4 GPUs.
"""
import json, shlex
from pathlib import Path
HERE = Path(__file__).resolve().parent
EXP = 'experiments/p1_code_pairing_20260925'
C = json.loads((HERE / 'cells.json').read_text())
ARCHIVE = '/home/yashas.kotre/spec_decode/p1_code_pairing_20260925.tar'
PASSES = [0, 1, 2]


def lcb(pair, seed, ck, r, pre=False):
    return ['experiments/paper_expansion_20260919/evaluate.py', '--method', 'mapped', '--temperature', '0', '--timing-pass', str(r),
            '--pair', pair, '--task', 'code', '--checkpoint', ck] + (['--preflight'] if pre else [])


def ca(pair, method, ck, r, pre=False):
    return [f'{EXP}/eval_codealpaca.py', '--pair', pair, '--domain', 'codealpaca', '--method', method, '--timing-pass', str(r)] + \
        (['--checkpoint', ck] if ck else []) + (['--preflight'] if pre else [])


def script(name, node, args, minutes):
    return f'''#!/bin/bash
#SBATCH --job-name=p1-{name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={node}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time={minutes}
#SBATCH --output=/home/yashas.kotre/spec_decode/p1_logs/%x-%j.out
#SBATCH --error=/home/yashas.kotre/spec_decode/p1_logs/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.p1-extract.lock tar -xf {ARCHIVE} -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM {minutes*60-60} /home/yashas.kotre/opsd/.venv/bin/python {shlex.join(args)}
'''


cells = []
for pair, d in C['lcb_indomain_checkpoints'].items():
    for seed, ck in d.items():
        cells.append(dict(kind='lcb', pair=pair, fit=f'codealpaca{seed}', ck=ck, node=C['node'][pair], est=dict(T1=10, T2=9, T4=12)[pair]))
for pair, d in C['codealpaca_numina_checkpoints'].items():
    for fit, ck in d.items():
        cells.append(dict(kind='ca', pair=pair, fit=f'numina_{fit}', ck=ck, node=C['node'][pair], est=dict(T1=6, T2=5, T4=8)[pair]))
    cells.append(dict(kind='ca_native', pair=pair, fit='native', ck=None, node=C['node'][pair], est=dict(T1=6, T2=5, T4=6)[pair]))
jobs = HERE / 'jobs'; jobs.mkdir(exist_ok=True)
plan = []
for c in cells:
    tag = f"{c['kind']}_{c['pair']}_{c['fit']}"
    mk = (lambda r, pre=False: lcb(c['pair'], c['fit'][10:], c['ck'], r, pre)) if c['kind'] == 'lcb' else \
         (lambda r, pre=False: ca(c['pair'], 'native' if c['kind'] == 'ca_native' else 'mapped', c['ck'], r, pre))
    (jobs / f'{tag}_pf.sbatch').write_text(script(tag + '-pf', c['node'], mk(0, True), 30))
    for r in PASSES:
        (jobs / f'{tag}_p{r}.sbatch').write_text(script(f'{tag}-p{r}', c['node'], mk(r), 60))
    plan.append(dict(c, tag=tag, commands={r: mk(r) for r in PASSES}))
(HERE / 'plan.json').write_text(json.dumps(plan, indent=1) + '\n')


def lanes(items, n):
    """Greedy longest-first assignment of (tag, minutes) items to n lanes."""
    out = [[] for _ in range(n)]; load = [0] * n
    for tag, m in sorted(items, key=lambda x: -x[1]):
        i = load.index(min(load)); out[i].append(tag); load[i] += m
    return out, load


schedule = {}
for node in ['node08', 'node09']:
    pf = [(f"{p['tag']}_pf", 2) for p in plan if p['node'] == node]
    full = [(f"{p['tag']}_p{r}", p['est'] + 1) for p in plan if p['node'] == node for r in PASSES]
    schedule[node] = dict(preflight=lanes(pf, 2)[0], full=lanes(full, 2)[0], full_minutes=lanes(full, 2)[1])
(HERE / 'schedule.json').write_text(json.dumps(schedule, indent=1) + '\n')
print(len(plan), 'cells;', sum(len(l) for s in schedule.values() for l in s['full']), 'full runs;',
      {n: s['full_minutes'] for n, s in schedule.items()})
