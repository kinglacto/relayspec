#!/usr/bin/env python3
"""Render X5 Slurm jobs (node09 only; at most 4 X5 GPUs at once, so X5 + L1 A5 (<= 2 GPUs on node08) <= 6).
  make_jobs.py --required            write required_files.sha256 (run before every bundle build)
  make_jobs.py --stage stage         node09 CPU job: x5_stage.py --node (adapters + 8B model re-hash)
  make_jobs.py --stage s1_preflight  2 x 1 GPU: collector --preflight generate + capture, per target
  make_jobs.py --stage s1            2 x 1 GPU: generate -> capture -> bind (subset 43), per target
  make_jobs.py --stage fit_preflight 1 lane x 2 GPUs: math maps_full / fusion_delta @1e-3, 2 updates
  make_jobs.py --stage fit           1 lane x 2 GPUs: 20 fits (GPU cap update 21:35)
  make_jobs.py --stage dev_<tag> --cells c1,c2 --lane-deps D1 D2   per-cell released dev evaluations, 1 GPU per lane;
                                     lane i starts after D_i (e.g. 'afterany:<A5 job>' so X5 never exceeds its cap)
  make_jobs.py --stage fetch_<what>  node09 CPU job: tar the outputs an audit needs into ~/spec_decode/rebuttal/x5/fetch/
Lanes are chained with --dependency=afterany; a stage is submitted only after the previous stage's audit."""
import sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x5_common as X  # noqa: E402
PY = '/home/yashas.kotre/.venv/bin/python'
FETCH = '/home/yashas.kotre/spec_decode/rebuttal/x5/fetch'
ENV = 'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1'
REQUIRED = [f'{X.REL}/{n}' for n in X.CODE] + [f'{X.REL}/execution_policy.json'] + list(X.DEV.values()) + \
    sorted(f'{X.REL}/{p.relative_to(PKG)}' for p in (PKG / 'data/s1').rglob('*.json')) + \
    sorted(f'{X.REL}/{p.relative_to(PKG)}' for p in (PKG / 'local_meta').rglob('*.json')) + list(X.PINNED)


def job(name, gpus, minutes, body, cpus=None, mem=None, receipt=True):
    cpus = cpus or {0: 2, 1: 6, 2: 8}[gpus]
    mem = mem or {0: '8G', 1: '64G', 2: '96G'}[gpus]
    lines = ['#!/bin/bash', f'#SBATCH --job-name={name}', '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22', '#SBATCH --qos=high',
             '#SBATCH --nodelist=node09'] + ([f'#SBATCH --gres=gpu:{gpus}'] if gpus else []) + [
             f'#SBATCH --cpus-per-task={cpus}', f'#SBATCH --mem={mem}', f'#SBATCH --time={minutes}',
             f'#SBATCH --output={X.LOGS}/%x-%j.out', f'#SBATCH --error={X.LOGS}/%x-%j.err'] + (['#SBATCH --signal=B:USR1@120'] if gpus == 2 else []) + [
             'set -euo pipefail', f'cd {X.NODE}', f'flock {X.NODE}/.rebuttal-extract.lock tar -xf {X.BUNDLE} -C {X.NODE}',
             f'for i in 1 2 3 4 5 6; do if flock {X.NODE}/.rebuttal-extract.lock sha256sum --quiet -c {X.REL}/required_files.sha256; then break; fi; if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done',
             f'test -f {X.NODE}/model_staging/rebuttal_stage_receipt.json'] + ([f'test -f {X.NODE}/model_staging/x5_stage_receipt.json'] if receipt else []) + [
             ENV, 'nvidia-smi --query-gpu=index,name,memory.used --format=csv || true'] + body
    return '\n'.join(lines) + '\n'


def t(minutes):
    return f'timeout --signal=TERM {minutes * 60 - 60}'


def fit_body(aid, d, pf, minutes):
    return [f'exec {t(minutes)} {PY} -m torch.distributed.run --standalone --nproc_per_node=2 {X.REL}/x5_fit.py --arm {aid} --domain {d}' + (' --preflight' if pf else '')]


def fetch_body(what):
    R = X.REL
    paths = dict(s1pf=f'{R}/s1/preflight_collection', s1=f'{R}/s1/collection/*/*/contract.json {R}/s1/collection/*/*/capture_summary.json '
                 f'{R}/s1/collection/*/*/rollouts {R}/s1/bind_root/manifests', fitpf=f'{R}/preflight', fit=f'{R}/fits/*/summary.json {R}/fits/*/progress.json',
                 dev=f'{R}/evaluations')[what]
    pre = [f'mkdir -p {FETCH}', f'cd {X.NODE}']
    if what == 'fit':
        pre.append(f'(cd {X.NODE}/{R} && sha256sum fits/*/export/model.safetensors) > {FETCH}/fit_export_sha256-$SLURM_JOB_ID.txt')
    if what == 's1':
        pre.append(f'du -sh {R}/s1/collection/*/* > {FETCH}/s1_du-$SLURM_JOB_ID.txt; ls {R}/s1/collection/*/*/features | wc -l >> {FETCH}/s1_du-$SLURM_JOB_ID.txt')
    return pre + [f'tar -cf {FETCH}/{what}-$SLURM_JOB_ID.tar.partial {paths}', f'mv {FETCH}/{what}-$SLURM_JOB_ID.tar.partial {FETCH}/{what}-$SLURM_JOB_ID.tar', 'echo FETCH_OK']


def main():
    if '--required' in sys.argv:
        lines = [f'{X.sha(X.ROOT / p)}  {p}' for p in REQUIRED]
        (PKG / 'required_files.sha256').write_text('\n'.join(lines) + '\n'); print(len(lines), 'required files'); return
    stage = sys.argv[sys.argv.index('--stage') + 1]
    if stage == 'stage':
        lanes = [[('x5-stage-node09', 0, 60, [f'exec {t(60)} {PY} {X.REL}/x5_stage.py --node --root {X.NODE}'], False)]]
    elif stage == 's1_preflight':
        lanes = [[(f'x5-s1pf-{d}', 1, 50, [f'{t(25)} {PY} {X.REL}/x5_s1.py --scope {X.SCOPES[d]} --stage generate --preflight',
                                            f'{t(25)} {PY} {X.REL}/x5_s1.py --scope {X.SCOPES[d]} --stage capture --preflight', 'echo S1PF_DONE'], True)] for d in X.DOMAINS]
    elif stage == 's1':
        lanes = [[(f'x5-s1-{d}', 1, 300, [f'{t(170)} {PY} {X.REL}/x5_s1.py --scope {X.SCOPES[d]} --stage generate',
                                           f'{t(110)} {PY} {X.REL}/x5_s1.py --scope {X.SCOPES[d]} --stage capture',
                                           f'{t(15)} {PY} {X.REL}/x5_bind.py --scope {X.SCOPES[d]}', 'echo S1_DONE'], True)] for d in X.DOMAINS]
    elif stage == 'fit_preflight':
        lanes = [[(f'x5-fitpf-{a}-math', 2, 20, fit_body(a, 'math', True, 20), True) for a in ('maps_full_lr1e-3', 'fusion_delta_lr1e-3')]]
    elif stage == 'fit':
        # one 2-GPU lane (lead GPU update 2026-11-09 21:35: X5 cap = 6 - running A5 - 2 reserved for e2a = 2 GPUs)
        items = [(a, d) for d in X.DOMAINS for a in X.ARMS]
        lanes = [[(f'x5-fit-{a}-{d}', 2, 25, fit_body(a, d, False, 25), True) for a, d in items]]
    elif stage.startswith('dev'):
        # make_jobs.py --stage dev_<tag> --cells aid/d,...|native/d,... --lane-deps 'afterany:J1' 'afterany:J2:J3' ...
        # one lane of 1 GPU per --lane-deps entry ('' = none); cells are dealt round-robin to the lanes
        argv = sys.argv
        cells = [c.split('/') for c in argv[argv.index('--cells') + 1].split(',')]
        deps = argv[argv.index('--lane-deps') + 1:]
        def cmd(a, d):
            return [f'exec {t(40)} {PY} {X.REL}/x5_eval.py ' + (f'--arm {a} --domain {d}' if a != 'native' else f'--native --domain {d}')]
        lanes = [[(f'x5-dev-{a}-{d}', 1, 40, cmd(a, d), True) for a, d in cells[i::len(deps)]] for i in range(len(deps))]
        first = {i: dep for i, dep in enumerate(deps)}
    elif stage.startswith('fetch_'):
        w = stage[6:]
        lanes = [[(f'x5-fetch-{w}', 0, 30, fetch_body(w), False)]]
    else:
        raise SystemExit(__doc__)
    dd = PKG / 'jobs' / stage; dd.mkdir(parents=True, exist_ok=True)
    sub = ['#!/bin/bash', f'# X5 stage {stage}', 'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {X.LOGS}', f'OUT=submitted_{stage}.txt; : >> "$OUT"']
    for li, lane in enumerate(lanes):
        sub.append('prev=""' if not stage.startswith('dev') or not first[li] else f'prev="{first[li].split(":", 1)[1]}"')
        for name, gpus, minutes, body, receipt in lane:
            (dd / f'{name}.sbatch').write_text(job(name, gpus, minutes, body, receipt=receipt))
            sub.append(f'dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; prev=$(sbatch --parsable $dep {stage}/{name}.sbatch); echo "{name} $prev" | tee -a "$OUT"')
    (PKG / 'jobs' / f'submit_{stage}.sh').write_text('\n'.join(sub) + '\n')
    print(stage, sum(len(l) for l in lanes), 'jobs in', len(lanes), 'lanes')


if __name__ == '__main__':
    main()
