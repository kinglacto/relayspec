#!/usr/bin/env python3
"""Render Slurm scripts and a submit script for ONE L6d stage (README Amendment A5; a copy of l6c_make_jobs.py with the L6d
module, names and estimates; AFTER=<jobid[:jobid...]> delays the jobs without a dependency (afterany), to keep the account
within its GPU cap; renders only, submits nothing).

  python3 -B l6d_make_jobs.py --stage {l6d_preflight,l6d_fit,l6d_dev,l6d_eval} --overlay <name of the overlay tar in
                              ~/spec_decode/rebuttal/> [--node node08] [--root DIR]

Every job: extract the unchanged L6 bundle (~/spec_decode/rebuttal/l6_code_bundle.tar) and then the L6d overlay tar (new
L6d files, execution_policy_l6d.json, L6d receipts) under the extraction lock; run node_check.py (role fit / l6b_export /
eval) under the lock; then the command. Resources as L6/L6b (make_jobs.J): fits 2 GPUs, 16 CPUs, 128G; evaluations 1 GPU,
8 CPUs, 64G; CPU audits 2 CPUs, 16G. Expected minutes = L6 recorded lsq times (README A3). Writes
jobs/<stage>/*.sbatch (refuses to replace existing files), jobs/submit_<stage>.sh, jobs/schedule_<stage>.json.
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l6 as C  # noqa: E402
import common_l6d as X  # noqa: E402
from make_jobs import J, CPU_EST, CPU_LIMIT, DEV_LIMIT, FIT_LIMIT, B_EVAL_LIMIT, B_FITPF_LIMIT, B_EVPF_LIMIT  # noqa: E402

P = C.REL
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs'
REMOTE = '/home/yashas.kotre/spec_decode/rebuttal'
FIT_EST, FITPF_EST, EVPF_EST = 31, 3, 6.5          # L6 lsq LoRA fits 28:55-31:14
DEV_EST = {'math': 2.7, 'gsm': 1.4, 'code': 3.2, 'chat': 6.9}          # L6 lsq dev times
EVAL_EST = {'math': 7.3, 'gsm': 3.9, 'code': 9.8, 'chat': 19.2}       # L6 lsq confirmation times


def sbatch(j, node, overlay):
    lines = ['#!/bin/bash', f"#SBATCH --job-name=l6d-{j['name']}", '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
             '#SBATCH --qos=high', f'#SBATCH --nodelist={node}']
    if j['gpus']:
        lines.append(f"#SBATCH --gres=gpu:{j['gpus']}")
    lines += [f"#SBATCH --cpus-per-task={j['cpus']}", f"#SBATCH --mem={j['mem']}", f"#SBATCH --time={j['limit']}",
              f'#SBATCH --output={LOGS}/%x-%j.out', f'#SBATCH --error={LOGS}/%x-%j.err']
    if j['gpus'] == 2:
        lines.append('#SBATCH --signal=B:USR1@120')
    check = [C.PY, f'{P}/node_check.py', '--role', j['role']] + (['--checkpoint', j['checkpoint']] if j['checkpoint'] else [])
    ov = f'{REMOTE}/{overlay}'
    lines += ['set -euo pipefail', f'cd {C.NODE_ROOT}', f'flock {C.LOCK} tar -xf {C.BUNDLE} -C {C.NODE_ROOT}',
              f'flock {C.LOCK} tar -xf {ov} -C {C.NODE_ROOT}',
              f'test -f {C.NODE_ROOT}/model_staging/rebuttal_stage_receipt.json',
              f'export L6_BUNDLE_SHA256=$(sha256sum {C.BUNDLE} | cut -c1-64)',
              f'echo "L6D_OVERLAY {ov} $(sha256sum {ov} | cut -c1-64)"',
              'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1',
              f'flock {C.LOCK} {shlex.join(check)}']
    budget = max(60, j['limit'] * 60 - 90)
    for k, args in enumerate(j['cmds']):
        cmd = [C.PY] + (['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2'] if j['gpus'] == 2 else []) + args
        prefix = 'exec ' if k == len(j['cmds']) - 1 else ''
        lines.append(f'{prefix}timeout --signal=TERM {budget} {shlex.join(cmd)}')
    return '\n'.join(lines) + '\n'


def ev(arm, task, cohort='confirmation', preflight=False):
    args = [f'{P}/l6d_eval.py', '--arm', arm, '--task', task, '--timing-pass', '0']
    if cohort == 'dev':
        args += ['--cohort', 'dev']
    if preflight:
        args.append('--preflight')
    ck = X.checkpoint_rel(arm, preflight)
    if cohort == 'dev':
        return J(f'd_dev_{arm}_{task}', [args], DEV_EST[task], DEV_LIMIT[task], 1, 'eval', (), ck)
    return J(f'd_ev_{arm}_{task}', [args], EVAL_EST[task], B_EVAL_LIMIT[task], 1, 'eval', (), ck)


def stage_jobs(stage):
    jobs = []
    if stage == 'l6d_preflight':
        arm = X.PREFLIGHT_ARMS[0]
        jobs.append(J('d_fitpf', [[f'{P}/l6d_fit.py', '--arm', arm, '--preflight']], FITPF_EST, B_FITPF_LIMIT, 2, 'fit'))
        jobs.append(J('d_audit_fitpf', [[f'{P}/l6d_export_audit.py', '--arm', arm, '--preflight']], CPU_EST['fit'],
                      CPU_LIMIT['fit'], 0, 'l6b_export', after=['d_fitpf']))
        jobs.append(J('d_evpf', [ev(arm, t, preflight=True)['cmds'][0] for t in C.TASKS], EVPF_EST, B_EVPF_LIMIT, 1, 'eval',
                      after=['d_audit_fitpf'], checkpoint=X.checkpoint_rel(arm, True)))
    elif stage == 'l6d_fit':
        for arm in X.ARMS:
            jobs.append(J(f'd_fit_{arm}', [[f'{P}/l6d_fit.py', '--arm', arm]], FIT_EST, FIT_LIMIT, 2, 'fit'))
            jobs.append(J(f'd_audit_{arm}', [[f'{P}/l6d_export_audit.py', '--arm', arm]], CPU_EST['fit'], CPU_LIMIT['fit'], 0,
                          'l6b_export', after=[f'd_fit_{arm}']))
    elif stage == 'l6d_dev':
        jobs = [ev(arm, t, cohort='dev') for arm in X.ARMS for t in C.TASKS]
    elif stage == 'l6d_eval':
        if not X.SELECTION.exists():
            raise SystemExit('data/l6d_lr_selection.json missing: run l6d_select_lr.py after l6d_dev')
        sel = C.read(X.SELECTION)['selected']
        jobs = [ev(sel[i], t) for i in X.INTERFACES if sel[i] for t in C.TASKS]
    else:
        raise SystemExit(stage)
    return jobs


def submit_script(stage, jobs):
    """GPU jobs without dependencies are submitted at once (node08 has 4 GPUs; every L6d stage needs <= 4 concurrently,
    except dev/eval where Slurm queues the rest); dependent jobs use afterok."""
    lines = ['#!/bin/bash', f'# Submit L6d stage {stage} from the Turing login node (README Amendment A5).', 'set -euo pipefail',
             'cd "$(dirname "$0")"', f'mkdir -p {LOGS}', f'OUT=submitted_{stage}.txt; : > "$OUT"', 'declare -A ID']
    done, rest = set(), list(jobs)
    while rest:
        for j in list(rest):
            if all(d in done for d in j['after']):
                dep = (' --dependency=afterok:' + ':'.join('${ID[%s]}' % d for d in j['after'])) if j['after'] else \
                    ' ${AFTER:+--dependency=afterany:$AFTER}'
                lines.append(f'id=$(sbatch --parsable{dep} {stage}/{j["name"]}.sbatch); ID[{j["name"]}]=$id; echo "{j["name"]} $id" | tee -a "$OUT"')
                done.add(j['name']); rest.remove(j)
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True); ap.add_argument('--overlay', required=True)
    ap.add_argument('--node', default='node08'); ap.add_argument('--root')
    a = ap.parse_args()
    jobs = stage_jobs(a.stage)
    root = Path(a.root) if a.root else HERE / 'jobs'
    out = root / a.stage
    out.mkdir(parents=True, exist_ok=True)
    for j in jobs:
        f = out / f"{j['name']}.sbatch"
        if f.exists():
            raise SystemExit(f'{f} exists; L6d job files are never replaced')
        f.write_text(sbatch(j, a.node, a.overlay))
    sub = root / f'submit_{a.stage}.sh'
    if sub.exists():
        raise SystemExit(f'{sub} exists')
    sub.write_text(submit_script(a.stage, jobs)); sub.chmod(0o755)
    sched = dict(stage=a.stage, node=a.node, overlay=a.overlay, jobs=len(jobs),
                 estimated_gpu_hours=round(sum(j['est'] * j['gpus'] for j in jobs) / 60, 2),
                 time_limit_envelope_gpu_hours=round(sum(j['limit'] * j['gpus'] for j in jobs) / 60, 2),
                 commands={j['name']: dict(cmds=j['cmds'], gpus=j['gpus'], limit=j['limit'], est=j['est'], after=j['after'])
                           for j in jobs})
    (root / f'schedule_{a.stage}.json').write_text(json.dumps(sched, indent=1) + '\n')
    print(json.dumps({k: v for k, v in sched.items() if k != 'commands'}))


if __name__ == '__main__':
    main()
