#!/usr/bin/env python3
"""Render X4 Slurm jobs (node09: the E9 features, manifests and adapters live there).
  make_jobs.py --stage preflight   2 bounded fits (nacha maps_full / fusion_delta @1e-3), 1 lane of 2 GPUs
  make_jobs.py --stage fit         20 fits, 1 lane of 2 GPUs (E9 measured 8 min nacha / 4 min medical)
  make_jobs.py --stage dev         20 dev evaluations, 2 lanes of 1 GPU"""
import sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x4_common as X  # noqa: E402
NODE = '/tmp/yashas.kotre/spec_decode'
PY = '/home/yashas.kotre/.venv/bin/python'
FIT = {'nacha': (8, 25), 'medical': (4, 15)}
DEV = {'nacha': (14, 60), 'medical': (4, 20)}


def job(name, gpus, minutes, cmd):
    lines = ['#!/bin/bash', f'#SBATCH --job-name={name}', '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22', '#SBATCH --qos=high',
             '#SBATCH --nodelist=node09', f'#SBATCH --gres=gpu:{gpus}', f"#SBATCH --cpus-per-task={16 if gpus == 2 else 8}",
             f"#SBATCH --mem={'128G' if gpus == 2 else '64G'}", f'#SBATCH --time={minutes}', f'#SBATCH --output={X.LOGS}/%x-%j.out',
             f'#SBATCH --error={X.LOGS}/%x-%j.err'] + (['#SBATCH --signal=B:USR1@120'] if gpus == 2 else []) + [
             'set -euo pipefail', f'cd {NODE}', f'flock {NODE}/.rebuttal-extract.lock tar -xf {X.BUNDLE} -C {NODE}',
             f'for i in 1 2 3 4 5 6; do if flock {NODE}/.rebuttal-extract.lock sha256sum --quiet -c {X.REL}/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done',
             f'test -f {NODE}/model_staging/rebuttal_stage_receipt.json', f'test -f {NODE}/model_staging/e9_stage_receipt.json',
             'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1',
             f'exec timeout --signal=TERM {minutes * 60 - 60} {cmd}']
    return '\n'.join(lines) + '\n'


def fit_cmd(aid, d, pf):
    return f'{PY} -m torch.distributed.run --standalone --nproc_per_node=2 {X.REL}/x4_fit.py --arm {aid} --domain {d}' + (' --preflight' if pf else '')


def main():
    stage = sys.argv[sys.argv.index('--stage') + 1]
    if stage == 'preflight':
        lanes = [[(f'x4-pf-{a}-nacha', 2, 15, fit_cmd(a, 'nacha', True)) for a in ('maps_full_lr1e-3', 'fusion_delta_lr1e-3')]]
    elif stage == 'fit':
        lanes = [[(f'x4-fit-{a}-{d}', 2, FIT[d][1], fit_cmd(a, d, False)) for d in X.DOMAINS for a in X.ARMS]]
    elif stage == 'dev':
        items = sorted([(a, d) for a in X.ARMS for d in X.DOMAINS], key=lambda x: -DEV[x[1]][0])
        lanes = [[(f'x4-dev-{a}-{d}', 1, DEV[d][1], f'{PY} {X.REL}/x4_eval.py --arm {a} --domain {d}') for a, d in items[i::2]] for i in range(2)]
    else:
        raise SystemExit('usage: make_jobs.py --stage {preflight,fit,dev}')
    dd = PKG / 'jobs' / stage; dd.mkdir(parents=True, exist_ok=True)
    sub = ['#!/bin/bash', f'# X4 stage {stage}', 'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {X.LOGS}', f'OUT=submitted_{stage}.txt; : >> "$OUT"']
    for lane in lanes:
        sub.append('prev=""')
        for name, gpus, minutes, cmd in lane:
            (dd / f'{name}.sbatch').write_text(job(name, gpus, minutes, cmd))
            sub.append(f'dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep {stage}/{name}.sbatch); echo "{name} $prev" | tee -a "$OUT"')
    (PKG / 'jobs' / f'submit_{stage}.sh').write_text('\n'.join(sub) + '\n')
    print(stage, sum(len(l) for l in lanes), 'jobs in', len(lanes), 'lanes')


if __name__ == '__main__':
    main()
