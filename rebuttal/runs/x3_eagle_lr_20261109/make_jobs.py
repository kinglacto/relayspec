#!/usr/bin/env python3
"""Render X3 Slurm jobs (local; node08 only: L7 features, EAGLE venv and adapters live there).
  make_jobs.py --stage gate   2 jobs (1 GPU): gate fit (2 updates, math) then gatecheck dev evaluation, for maps/direct @1e-3
  make_jobs.py --stage fit    30 fits (2 GPUs), 2 lanes, KiCad first
  make_jobs.py --stage dev    30 dev evaluations (1 GPU), 4 lanes
Estimates (L7 README: paper fits 164/184/1,149 s + 3 min load/export; maps generation per 128 prompts 162/234/4,187 s)."""
import shlex, sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x3_common as X  # noqa: E402
C7 = X.C7
NODE = C7.NODE_ROOT
L7REL = C7.REL
EAGLE_ENV = 'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1'
FIT_MIN = {'math': 6.5, 'nanocoder': 7, 'kicad': 22}
FIT_LIMIT = {'math': 20, 'nanocoder': 25, 'kicad': 60}
EVAL_MIN = {'math': 5, 'nanocoder': 6, 'kicad': 37}
EVAL_LIMIT = {'math': 25, 'nanocoder': 25, 'kicad': 150}


def job(name, gpus, minutes, role, domain, cmds):
    cpus, mem = {1: (8, '64G'), 2: (16, '128G')}[gpus]
    lines = ['#!/bin/bash', f'#SBATCH --job-name={name}', '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22', '#SBATCH --qos=high',
             '#SBATCH --nodelist=node08', f'#SBATCH --gres=gpu:{gpus}', f'#SBATCH --cpus-per-task={cpus}', f'#SBATCH --mem={mem}',
             f'#SBATCH --time={minutes}', f'#SBATCH --output={X.LOGS}/%x-%j.out', f'#SBATCH --error={X.LOGS}/%x-%j.err']
    if gpus == 2:
        lines.append('#SBATCH --signal=B:USR1@120')
    lines += ['set -euo pipefail', f'cd {NODE}', f'flock {C7.LOCK} tar -xf {X.BUNDLE} -C {NODE}',
              f'for i in 1 2 3 4 5 6; do if flock {C7.LOCK} sha256sum --quiet -c {X.REL}/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done',
              f'test -f {NODE}/model_staging/rebuttal_stage_receipt.json', f'test -f {NODE}/model_staging/l1_stage_receipt.json', EAGLE_ENV,
              f'flock {C7.LOCK} {C7.PY} {L7REL}/node_check.py --role {role}' + (f' --domain {domain}' if domain else '')]
    budget = max(60, minutes * 60 - 90)
    for k, args in enumerate(cmds):
        cmd = [C7.EAGLE_PY] + (['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2'] if gpus == 2 else []) + args
        lines.append(('exec ' if k == len(cmds) - 1 else '') + f'timeout --signal=TERM {budget} {shlex.join(cmd)}')
    return '\n'.join(lines) + '\n'


def balance(items, est, n):
    lanes, load = [[] for _ in range(n)], [0.0] * n
    for it in sorted(items, key=est, reverse=True):
        i = load.index(min(load)); lanes[i].append(it); load[i] += est(it)
    return lanes, load


def main():
    stage = sys.argv[sys.argv.index('--stage') + 1]
    if stage == 'gate':
        lanes = [[(f'x3-gate-{a}', 1, 30, 'train', None,
                   [[f'{X.REL}/x3_fit.py', '--arm', a, '--domain', 'math', '--gate'], [f'{X.REL}/x3_eval.py', '--arm', a, '--domain', 'math', '--gatecheck']])]
                 for a in X.GATE_ARMS]
    elif stage == 'fit':
        ls, load = balance([(a, d) for a in X.ARMS for d in X.DOMAINS], lambda x: FIT_MIN[x[1]], 2)
        lanes = [[(f'x3-fit-{a}-{d}', 2, FIT_LIMIT[d], 'train', None, [[f'{X.REL}/x3_fit.py', '--arm', a, '--domain', d]]) for a, d in l] for l in ls]
        print('estimated lane minutes', [round(x) for x in load])
    elif stage == 'dev':
        ls, load = balance([(a, d) for a in X.ARMS for d in X.DOMAINS], lambda x: EVAL_MIN[x[1]], 4)
        lanes = [[(f'x3-dev-{a}-{d}', 1, EVAL_LIMIT[d], 'eval', None, [[f'{X.REL}/x3_eval.py', '--arm', a, '--domain', d]]) for a, d in l] for l in ls]
        print('estimated lane minutes', [round(x) for x in load])
    else:
        raise SystemExit('usage: make_jobs.py --stage {gate,fit,dev}')
    dd = PKG / 'jobs' / stage; dd.mkdir(parents=True, exist_ok=True)
    sub = ['#!/bin/bash', f'# X3 stage {stage}: one dependency chain per lane', 'set -euo pipefail', 'cd "$(dirname "$0")"',
           f'mkdir -p {X.LOGS}', f'OUT=submitted_{stage}.txt; : >> "$OUT"']
    for lane in lanes:
        sub.append('prev=""')
        for name, gpus, minutes, role, domain, cmds in lane:
            (dd / f'{name}.sbatch').write_text(job(name, gpus, minutes, role, domain, cmds))
            sub.append(f'dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep {stage}/{name}.sbatch); echo "{name} $prev" | tee -a "$OUT"')
    (PKG / 'jobs' / f'submit_{stage}.sh').write_text('\n'.join(sub) + '\n')
    print(stage, sum(len(l) for l in lanes), 'jobs in', len(lanes), 'lanes')


if __name__ == '__main__':
    main()
