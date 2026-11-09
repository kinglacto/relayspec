#!/usr/bin/env python3
"""Render X1 Slurm jobs (local). Stages: preflight (2 fits, node08), fit (8 fits, node08, 2 lanes of 2 GPUs),
dev (32 evaluations, node09, 2 lanes), confirm (8 evaluations: GSM8K on node09, the rest on node08 = where T1o's natives
ran). Writes jobs/<stage>/*.sbatch and jobs/submit_<stage>.sh.   make_jobs.py --stage {preflight,fit,dev,confirm}"""
import json
import sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x1_common as X  # noqa: E402
NODE = '/tmp/yashas.kotre/spec_decode'
HEAD = '''#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={node}
#SBATCH --gres=gpu:{gpus}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={minutes}
#SBATCH --output={logs}/%x-%j.out
#SBATCH --error={logs}/%x-%j.err
set -euo pipefail
cd {root}
mkdir -p {logs}
df -h {root} | tail -1
flock {root}/.rebuttal-extract.lock tar -xf {bundle} -C {root}
for i in 1 2 3 4 5 6; do if flock {root}/.rebuttal-extract.lock sha256sum --quiet -c {rel}/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
test -f {root}/model_staging/rebuttal_stage_receipt.json
export X1_BUNDLE_SHA256=$(sha256sum {bundle} | cut -c1-64)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
'''
PY = '/home/yashas.kotre/.venv/bin/python'


def job(name, node, gpus, minutes, cmd):
    h = HEAD.format(name=name, node=node, gpus=gpus, cpus=16 if gpus == 2 else 8, mem='128G' if gpus == 2 else '64G',
                    minutes=minutes, logs=X.LOGS, root=NODE, bundle=X.BUNDLE, rel=X.REL)
    return h + f'timeout --signal=TERM {minutes * 60 - 60} {cmd}\n'


def fit_cmd(arm, pf):
    return f'{PY} -m torch.distributed.run --standalone --nproc_per_node=2 {X.REL}/x1_fit.py --arm {arm}' + (' --preflight' if pf else '')


def eval_cmd(arm, task, cohort):
    return f'{PY} {X.REL}/x1_eval.py --arm {arm} --task {task} --cohort {cohort}'


def main():
    stage = sys.argv[sys.argv.index('--stage') + 1]
    lanes = []
    if stage == 'preflight':
        lanes = [[(f'x1-pf-{arm}', 'node08', 2, 20, fit_cmd(arm, True))] for arm in ('x1_direct_lr1e-3', 'x1_mapsid_lr1e-3')]
    elif stage == 'fit':
        order = [a for pair in zip(X.FAMILIES['direct'], X.FAMILIES['mapsid']) for a in pair]
        lanes = [[(f'x1-fit-{a}', 'node08', 2, 40, fit_cmd(a, False)) for a in order[i::2]] for i in range(2)]
    elif stage == 'dev':
        # dev tau (the selection metric) is deterministic, so dev runs use both nodes: 4 lanes node08 + 2 lanes node09
        names = [(a, t) for a in X.ARMS for t in X.T.TASKS]
        lanes = [[(f'x1-dev-{a}-{t}', 'node08' if i < 4 else 'node09', 1, 30, eval_cmd(a, t, 'dev')) for a, t in names[i::6]]
                 for i in range(6)]
    elif stage == 'fit_a1':
        lanes = [[(f'x1-fit-{a}', 'node08', 2, 40, fit_cmd(a, False))] for a in X.ARMS if a.split('_lr')[1] in X.A1_LRS]
    elif stage == 'dev_a1':
        names = [(a, t) for a in X.ARMS if a.split('_lr')[1] in X.A1_LRS for t in X.T.TASKS]
        lanes = [[(f'x1-dev-{a}-{t}', 'node08' if i < 4 else 'node09', 1, 30, eval_cmd(a, t, 'dev')) for a, t in names[i::6]]
                 for i in range(6)]
    elif stage == 'confirm_a1':
        old = set(X.read(PKG / 'data/x1_selection.json')['selected'].values())
        new = [a for a in X.read(PKG / 'data/x1_selection_a1.json')['selected'].values() if a not in old]
        n08 = [(f'x1-conf-{a}-{t}', 'node08', 1, 50, eval_cmd(a, t, 'confirmation')) for a in new for t in ('math', 'code', 'chat')]
        n09 = [(f'x1-conf-{a}-gsm', 'node09', 1, 25, eval_cmd(a, 'gsm', 'confirmation')) for a in new]
        lanes = [l for l in (n08[0::3], n08[1::3], n08[2::3], n09) if l]
    elif stage == 'confirm':
        sel = X.read(PKG / 'data/x1_selection.json')['selected']
        n08 = [(f'x1-conf-{a}-{t}', 'node08', 1, 50, eval_cmd(a, t, 'confirmation')) for a in sel.values() for t in ('math', 'code', 'chat')]
        n09 = [(f'x1-conf-{a}-gsm', 'node09', 1, 25, eval_cmd(a, 'gsm', 'confirmation')) for a in sel.values()]
        lanes = [n08[0::3], n08[1::3], n08[2::3], n09]
    else:
        raise SystemExit('unknown stage')
    d = PKG / 'jobs' / stage
    d.mkdir(parents=True, exist_ok=True)
    sub = ['#!/bin/bash', f'# X1 stage {stage}: one dependency chain per lane', 'set -euo pipefail', 'cd "$(dirname "$0")"',
           f'mkdir -p {X.LOGS}', f'OUT=submitted_{stage}.txt; : >> "$OUT"']
    for lane in lanes:
        sub.append('prev=""')
        for name, node, gpus, minutes, cmd in lane:
            (d / f'{name}.sbatch').write_text(job(name, node, gpus, minutes, cmd))
            sub.append(f'dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep {stage}/{name}.sbatch); echo "{name} $prev" | tee -a "$OUT"')
    (PKG / 'jobs' / f'submit_{stage}.sh').write_text('\n'.join(sub) + '\n')
    print(stage, sum(len(l) for l in lanes), 'jobs in', len(lanes), 'lanes')


if __name__ == '__main__':
    main()
