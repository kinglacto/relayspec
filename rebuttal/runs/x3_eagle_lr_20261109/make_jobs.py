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


def job(name, gpus, minutes, role, domain, cmds, node):
    cpus, mem = {1: (8, '64G'), 2: (16, '128G')}[gpus]
    lines = ['#!/bin/bash', f'#SBATCH --job-name={name}', '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22', '#SBATCH --qos=high',
             f'#SBATCH --nodelist={node}', f'#SBATCH --gres=gpu:{gpus}', f'#SBATCH --cpus-per-task={cpus}', f'#SBATCH --mem={mem}',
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
                   [[f'{X.REL}/x3_fit.py', '--arm', a, '--domain', 'math', '--gate'], [f'{X.REL}/x3_eval.py', '--arm', a, '--domain', 'math', '--gatecheck']], 'node08')]
                 for a in X.GATE_ARMS]
    elif stage == 'fit':
        # math/NanoCoder first (their evaluations can start on node09 while the KiCad fits run), then KiCad
        items = [(a, d) for d in ('math', 'nanocoder', 'kicad') for a in X.ARMS]
        ls, load = [items[0::2], items[1::2]], [sum(FIT_MIN[d] for _, d in items[i::2]) for i in range(2)]
        lanes = [[(f'x3-fit-{a}-{d}', 2, FIT_LIMIT[d], 'train', None, [[f'{X.REL}/x3_fit.py', '--arm', a, '--domain', d]], 'node08') for a, d in l] for l in ls]
        print('estimated lane minutes', [round(x) for x in load])
    elif stage == 'dev':
        # --domains d1,d2 (default all) --n08 lanes on node08 --n09 lanes on node09 (node09 runs x3_rebuild.py first)
        doms = sys.argv[sys.argv.index('--domains') + 1].split(',') if '--domains' in sys.argv else list(X.DOMAINS)
        n08 = int(sys.argv[sys.argv.index('--n08') + 1]) if '--n08' in sys.argv else 4
        n09 = int(sys.argv[sys.argv.index('--n09') + 1]) if '--n09' in sys.argv else 2
        cells = [(a, d) for a in X.ARMS for d in doms]
        if '--released' in sys.argv:   # only cells with an eval release; skip those already submitted (--tag names the batch)
            cells = [(a, d) for a, d in cells if (PKG / 'validation' / f'eval_{a}_{d}_release.json').is_file()]
            done = set()
            for f in (PKG / 'jobs').glob('submitted_dev*.txt'):
                done |= {l.split()[0] for l in f.read_text().splitlines() if l.strip()}
            cells = [(a, d) for a, d in cells if f'x3-dev-{a}-{d}' not in done]
        ls, load = balance(cells, lambda x: EVAL_MIN[x[1]], n08 + n09)
        lanes = []
        for i, l in enumerate(ls):
            node = 'node08' if i < n08 else 'node09'
            lanes.append([(f'x3-dev-{a}-{d}', 1, EVAL_LIMIT[d], 'eval', None,
                           ([[f'{X.REL}/x3_rebuild.py', '--arm', a, '--domain', d]] if node == 'node09' else []) +
                           [[f'{X.REL}/x3_eval.py', '--arm', a, '--domain', d]], node) for a, d in l])
        stage = 'dev_' + (sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else '_'.join(doms))
        print('estimated lane minutes', [round(x) for x in load])
    else:
        raise SystemExit('usage: make_jobs.py --stage {gate,fit,dev}')
    dd = PKG / 'jobs' / stage; dd.mkdir(parents=True, exist_ok=True)
    sub = ['#!/bin/bash', f'# X3 stage {stage}: one dependency chain per lane', 'set -euo pipefail', 'cd "$(dirname "$0")"',
           f'mkdir -p {X.LOGS}', f'OUT=submitted_{stage}.txt; : >> "$OUT"']
    for lane in lanes:
        sub.append('prev=""')
        for name, gpus, minutes, role, domain, cmds, node in lane:
            (dd / f'{name}.sbatch').write_text(job(name, gpus, minutes, role, domain, cmds, node))
            sub.append(f'dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep {stage}/{name}.sbatch); echo "{name} $prev" | tee -a "$OUT"')
    (PKG / 'jobs' / f'submit_{stage}.sh').write_text('\n'.join(sub) + '\n')
    print(stage, sum(len(l) for l in lanes), 'jobs in', len(lanes), 'lanes')


if __name__ == '__main__':
    main()
