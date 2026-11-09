#!/usr/bin/env python3
"""Render X2 Slurm jobs (local). All on node08 (the L1 features, adapters and s=1 fits live only there).
  make_jobs.py --stage preflight   2 bounded fits (math_s8_maps, math_s8_direct_scaled), 2 lanes of 2 GPUs
  make_jobs.py --stage fit         18 fits, 2 lanes of 2 GPUs
  make_jobs.py --stage dev         18 dev evaluations (64 L1 dev prompts, pass 0), 4 lanes of 1 GPU
Writes jobs/<stage>/*.sbatch and jobs/submit_<stage>.sh."""
import sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x2_common as X  # noqa: E402
NODE = '/tmp/yashas.kotre/spec_decode'
PY = '/home/yashas.kotre/.venv/bin/python'
HEAD = '''#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist=node08
#SBATCH --gres=gpu:{gpus}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={minutes}
#SBATCH --output={logs}/%x-%j.out
#SBATCH --error={logs}/%x-%j.err
{signal}set -euo pipefail
cd {root}
flock {root}/.rebuttal-extract.lock tar -xf {bundle} -C {root}
for i in 1 2 3 4 5 6; do if flock {root}/.rebuttal-extract.lock sha256sum --quiet -c {rel}/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done
test -f {root}/model_staging/rebuttal_stage_receipt.json
test -f {root}/model_staging/l1_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
'''
FIT_MIN = {'math': 3.6, 'nanocoder': 3.6, 'kicad': 8.6}          # L1 measured wall minutes (make_jobs.py of L1)
DEV_MIN = {'math': 2.3, 'nanocoder': 3.0, 'kicad': 13.0}


def job(name, gpus, minutes, cmd, signal=False):
    h = HEAD.format(name=name, gpus=gpus, cpus=16 if gpus == 2 else 8, mem='128G' if gpus == 2 else '64G', minutes=minutes,
                    logs=X.LOGS, root=NODE, bundle=X.BUNDLE, rel=X.REL, signal='#SBATCH --signal=B:USR1@120\n' if signal else '')
    return h + f'exec timeout --signal=TERM {minutes * 60 - 60} {cmd}\n'


def fit_cmd(arm, pf):
    return f'{PY} -m torch.distributed.run --standalone --nproc_per_node=2 {X.REL}/x2_fit.py --arm {arm}' + (' --preflight' if pf else '')


def balance(items, est, n):
    lanes, load = [[] for _ in range(n)], [0.0] * n
    for it in sorted(items, key=est, reverse=True):
        i = load.index(min(load)); lanes[i].append(it); load[i] += est(it)
    return lanes, load


def main():
    stage = sys.argv[sys.argv.index('--stage') + 1] if '--stage' in sys.argv else None
    if stage == 'preflight':
        lanes = [[(f'x2-pf-{a}', 2, 20, fit_cmd(a, True), True)] for a in ('math_s8_maps', 'math_s8_direct_scaled')]
    elif stage == 'fit':
        ls, load = balance(list(X.ARMS), lambda a: FIT_MIN[X.ARMS[a]['domain']], 2)
        lanes = [[(f'x2-fit-{a}', 2, 25, fit_cmd(a, False), True) for a in l] for l in ls]
        print('estimated lane minutes', [round(x, 1) for x in load])
    elif stage == 'dev':
        ls, load = balance(list(X.ARMS), lambda a: DEV_MIN[X.ARMS[a]['domain']], 4)
        lanes = [[(f'x2-dev-{a}', 1, 45 if X.ARMS[a]['domain'] == 'kicad' else 20,
                   f'{PY} {X.REL}/x2_eval.py --arm {a}', False) for a in l] for l in ls]
        print('estimated lane minutes', [round(x, 1) for x in load])
    else:
        raise SystemExit('usage: make_jobs.py --stage {preflight,fit,dev}')
    d = PKG / 'jobs' / stage
    d.mkdir(parents=True, exist_ok=True)
    sub = ['#!/bin/bash', f'# X2 stage {stage}: one dependency chain per lane', 'set -euo pipefail', 'cd "$(dirname "$0")"',
           f'mkdir -p {X.LOGS}', f'OUT=submitted_{stage}.txt; : >> "$OUT"']
    for lane in lanes:
        sub.append('prev=""')
        for name, gpus, minutes, cmd, sig in lane:
            (d / f'{name}.sbatch').write_text(job(name, gpus, minutes, cmd, sig))
            sub.append(f'dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep {stage}/{name}.sbatch); echo "{name} $prev" | tee -a "$OUT"')
    (PKG / 'jobs' / f'submit_{stage}.sh').write_text('\n'.join(sub) + '\n')
    print(stage, sum(len(l) for l in lanes), 'jobs in', len(lanes), 'lanes')


if __name__ == '__main__':
    main()
