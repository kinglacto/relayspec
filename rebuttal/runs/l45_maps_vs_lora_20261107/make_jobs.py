#!/usr/bin/env python3
"""Render Slurm scripts, lane schedules and submit scripts for ONE stage (launches nothing).

  python3 make_jobs.py --stage {fit_preflight,eval_preflight,l4_fit,l4_eval,l5_eval} --node node08 [--lanes 4] [--o1]

Stages (README section 6; each is submitted only after the previous gate passed and the user set its policy flag):
  fit_preflight   9 bounded 2-update fits (LR 1e-3): every (target, maps_full/body_r128) at N = 2,048 plus GSM8K
                  maps_full at N = 16/128/512 (--o1: + maps_r128/body_r11 at N = 2,048)          [2-GPU, 2 lanes]
  eval_preflight  18 bounded evaluations (8 length-stratified prompts): L4 on-task native + mapped per target (6),
                  L5 off-task native + mapped per (target, workload) (12); mapped = L1's audited maps_full fit-preflight
                  export of the target                                                              [1-GPU, 4 lanes]
  l4_fit          24 fits: {maps_full, body_r128} x 3 targets x N in {16,128,512,2048} at L1's selected LR
                  (--o1: + 24 maps_r128/body_r11 fits) + 3 CPU export audits                       [2-GPU, 2 lanes]
  l4_eval         every released L4 fit on its target's 128 Table-2 prompts, 1 timing pass, + 1 native drift-check
                  pass per target (validation/l4_eval_plan.json)                                   [1-GPU, 4 lanes]
  l5_eval         6 off-task cells x (unadapted 3 passes + maps_full and body_r128 at subsets 43/44, 1 pass each)
                  (validation/l5_eval_plan.json)                                                   [1-GPU, 4 lanes]
Resources copy L1's jobs: fits 2 GPUs, 16 CPUs (18 allocated), 128G, USR1@120; evaluations 1 GPU, 8 CPUs, 64G;
CPU-only jobs 2 CPUs, <= 16G. Every job extracts the bundle and runs node_check.py under the extraction lock.
Time limits are ~2-3x the expected durations (sacct of L1 and the paper's records); fits and evaluations are
resumable (resume.pt / per-prompt result rows), so a TIMEOUT costs only a resubmission and changes no result.
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l45 import (PKG_REL, L1_REL, NODE_ROOT, DOMAINS, SIZES, PRIMARY, O1, FIT_PREFLIGHTS, O1_FIT_PREFLIGHTS,  # noqa: E402
                        PREFLIGHT_LR, L5_CELLS, l4_run, l1_run, manifest_rel, read)

BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/l45_code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs_l45'
PY = '/home/yashas.kotre/.venv/bin/python'
LOCK = f'{NODE_ROOT}/.rebuttal-extract.lock'
P = PKG_REL

# expected minutes (incl. ~1.2 min model load for evaluations, ~0.4 min start-up for fits).
# Fits: sacct of L1's 4,096-example fits (KiCad body_r128 5:26, preflights 0:21-0:27) and E2 (math/NanoCoder 3.5 min)
FIT_RATE = {'math': 0.00075, 'nanocoder': 0.00075, 'kicad': 0.0013}           # minutes per training example
# Evaluations: generation seconds of the paper's own 128-prompt records (math native 154 s, mapped 112-154 s;
# NanoCoder 167-276 s; KiCad mapped 828-1,292 s, native 1,743 s at cap 2,048) + 1.2 min load
L4_EVAL_MIN = {'math': 3.8, 'nanocoder': 4.4}
L4_KICAD_MIN = {16: 30.0, 128: 27.0, 512: 24.0, 2048: 21.0, 'native': 30.5}  # small-N drafters sit near native speed
# L5 by WORKLOAD. KiCad prompts generate up to the 2,048 cap; under the math/NanoCoder LoRAs the unadapted drafter
# is expected between the KiCad-LoRA native speed (tau 4.8, 1,743 s) and the KiCad-adapted speed (828-1,292 s): 26 min central
L5_EVAL_MIN = {'math': 4.0, 'nanocoder': 4.5, 'kicad': 26.0}
LIMIT = {'fit': 15, 'fitpf': 10, 'evpf': 15, 'eval_short': 20, 'eval_kicad': 60}


def sbatch(name, args, minutes, node, gpus, cpus, mem, role, checkpoint=None, signal=False, module=False):
    lines = ['#!/bin/bash', f'#SBATCH --job-name=l45-{name}', '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
             '#SBATCH --qos=high', f'#SBATCH --nodelist={node}']
    if gpus:
        lines.append(f'#SBATCH --gres=gpu:{gpus}')
    lines += [f'#SBATCH --cpus-per-task={cpus}', f'#SBATCH --mem={mem}', f'#SBATCH --time={minutes}',
              f'#SBATCH --output={LOGS}/%x-%j.out', f'#SBATCH --error={LOGS}/%x-%j.err']
    if signal:
        lines.append('#SBATCH --signal=B:USR1@120')
    check = [PY, f'{P}/node_check.py', '--role', role] + (['--checkpoint', checkpoint] if checkpoint else [])
    lines += ['set -euo pipefail', f'cd {NODE_ROOT}',
              f'flock {LOCK} tar -xf {BUNDLE} -C {NODE_ROOT}',
              f'test -f {NODE_ROOT}/model_staging/rebuttal_stage_receipt.json',
              f'test -f {NODE_ROOT}/model_staging/l1_stage_receipt.json',
              'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1',
              f'flock {LOCK} {shlex.join(check)}']
    cmd = [PY] + (['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2'] if module else []) + args
    lines.append(f'exec timeout --signal=TERM {max(60, minutes * 60 - 60)} {shlex.join(cmd)}')
    return '\n'.join(lines) + '\n'


def J(name, args, est, limit, gpus, cpus, mem, role, **kw):
    return dict(name=name, args=args, est=est, limit=limit, gpus=gpus, cpus=cpus, mem=mem, role=role,
                checkpoint=kw.pop('checkpoint', None), after=kw.pop('after', []), kw=kw)


def fit(d, kind, lr, n, preflight=False):
    args = [f'{P}/l4_fit.py', '--lr', lr, '--manifest', manifest_rel(d, n), '--size', '4b', '--kind', kind]
    if preflight:
        return J(f'fitpf_{d}_{kind}_n{n}', args + ['--preflight'], 0.5, LIMIT['fitpf'], 2, 16, '128G', 'fit', signal=True, module=True)
    est = 0.4 + n * FIT_RATE[d]
    return J('fit_' + l4_run(d, kind, lr, n)[3:], args, round(est, 2), LIMIT['fit'], 2, 16, '128G', 'fit', signal=True, module=True)


def evaluation(name, target, workload, method, est, limit, checkpoint=None, p=0, preflight=False):
    args = [f'{P}/l45_eval.py', '--domain', target, '--workload', workload, '--method', method, '--temperature', '0',
            '--timing-pass', str(p)]
    if checkpoint:
        args += ['--checkpoint', checkpoint]
    if preflight:
        args += ['--preflight']
    return J(name, args, est, limit, 1, 8, '64G', 'eval', checkpoint=checkpoint)


def cpu(name, args, est, limit, role, mem='16G', **kw):
    return J(name, args, est, limit, 0, 2, mem, role, **kw)


def l1_preflight_export(d):
    return f'{L1_REL}/preflight/{l1_run(d, 43, "maps_full", "1e-3")}/export/model.safetensors'


def plan_file(name):
    f = HERE / 'validation' / name
    if not f.exists():
        raise SystemExit(f'validation/{name} missing: run the audit that writes it first (README section 6)')
    return read(f)


def stage_jobs(stage, o1):
    jobs = []
    if stage == 'fit_preflight':
        cells = FIT_PREFLIGHTS + (O1_FIT_PREFLIGHTS if o1 else [])
        jobs = [fit(d, k, PREFLIGHT_LR, n, preflight=True) for d, k, n in cells]
    elif stage == 'eval_preflight':
        for t in DOMAINS:
            for w in [t] + [x for x in DOMAINS if x != t]:
                kicad = w == 'kicad'
                jobs.append(evaluation(f'evpf_{t}_{w}_native', t, w, 'native', 1.5 if kicad else 1.0, LIMIT['evpf'], preflight=True))
                jobs.append(evaluation(f'evpf_{t}_{w}_mapped', t, w, 'mapped', 1.5 if kicad else 1.0, LIMIT['evpf'],
                                       checkpoint=l1_preflight_export(t), preflight=True))
    elif stage == 'l4_fit':
        lr = read(HERE / 'validation/l1_binding.json')['lr']
        kinds = PRIMARY + (O1 if o1 else [])
        jobs = [fit(d, k, lr[k][d], n) for k in kinds for d in DOMAINS for n in SIZES if lr[k][d]]
        jobs += [cpu(f'exportidx_{d}', [f'{P}/l4_export_index.py', '--domain', d], 20, 120, 'export', after=['__ALL_FITS__'])
                 for d in DOMAINS]
    elif stage == 'l4_eval':
        plan = plan_file('l4_eval_plan.json')
        for key, e in sorted(plan['jobs'].items()):
            d = e['domain']
            if e['method'] == 'native':
                est, lim = (L4_KICAD_MIN['native'], LIMIT['eval_kicad']) if d == 'kicad' else (L4_EVAL_MIN[d], LIMIT['eval_short'])
            else:
                if e['kind'] in O1 and not o1:
                    continue
                est, lim = (L4_KICAD_MIN[e['n']], LIMIT['eval_kicad']) if d == 'kicad' else (L4_EVAL_MIN[d], LIMIT['eval_short'])
            jobs.append(evaluation(key, d, d, e['method'], est, lim, checkpoint=e.get('checkpoint'), p=e['timing_pass']))
    elif stage == 'l5_eval':
        plan = plan_file('l5_eval_plan.json')
        limits = plan.get('limits', {})
        for key, e in sorted(plan['jobs'].items()):
            t, w = e['target'], e['workload']
            lim = limits.get(f'{t}->{w}', LIMIT['eval_kicad'] if w == 'kicad' else LIMIT['eval_short'])
            jobs.append(evaluation(key, t, w, e['method'], L5_EVAL_MIN[w], lim, checkpoint=e.get('checkpoint'), p=e['timing_pass']))
    else:
        raise SystemExit(stage)
    return jobs


def schedule(jobs, lanes):
    """Lane plan bounding concurrent GPUs to `lanes`: 2-GPU fits use lanes//2 lanes, 1-GPU jobs `lanes` lanes
    (longest-processing-time first). Jobs with explicit dependencies (CPU export audits) are chained separately."""
    plan = []
    fits = [j for j in jobs if j['gpus'] == 2]
    ones = [j for j in jobs if j['gpus'] == 1 and not j['after']]
    assert not (fits and ones), 'a stage holds either 2-GPU or 1-GPU jobs (keeps the stage within the GPU cap)'
    for group, n in ((fits, max(1, lanes // 2)), (ones, lanes)):
        if not group:
            continue
        out, load = [[] for _ in range(n)], [0.0] * n
        for j in sorted(group, key=lambda x: (-x['est'], x['name'])):
            i = load.index(min(load)); out[i].append(j['name']); load[i] += j['est']
        plan.append(dict(lanes=[l for l in out if l], wall_minutes=max(load), gpus_per_job=group[0]['gpus']))
    return plan


def submit(stage, jobs, plan):
    lines = ['#!/bin/bash', f'# Submit stage {stage} (Turing login node). Renders only; review README gates first.',
             '# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. the last L1 job,',
             '# so that L1 + L4/L5 never hold more than 4 GPUs together. Check `squeue -u yashas.kotre` first.',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {LOGS}', f'OUT=submitted_{stage}.txt; : > "$OUT"',
             'declare -A ID']
    tails = []
    for group in plan:
        for i, lane in enumerate(group['lanes']):
            tails.append(lane[-1])
            lines.append(f'prev=""  # lane {i} ({group["gpus_per_job"]}-GPU jobs)')
            for k, name in enumerate(lane):
                lines.append('dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"' if k == 0 else 'dep="--dependency=afterany:$prev"')
                lines.append(f'prev=$(sbatch --parsable $dep {stage}/{name}.sbatch); ID[{name}]=$prev; echo "{name} $prev" | tee -a "$OUT"')
    for j in [j for j in jobs if j['after']]:
        assert j['after'] == ['__ALL_FITS__']
        dep = ' --dependency=afterany:' + ':'.join('${ID[%s]}' % t for t in tails)   # afterany: a diverged fit must not block the audit
        lines.append(f'id=$(sbatch --parsable{dep} {stage}/{j["name"]}.sbatch); ID[{j["name"]}]=$id; echo "{j["name"]} $id" | tee -a "$OUT"')
    return '\n'.join(lines) + '\n'


def render(stage, node, lanes, o1=False, jobs=None):
    jobs = stage_jobs(stage, o1) if jobs is None else jobs
    names = [j['name'] for j in jobs]; assert len(names) == len(set(names)), 'duplicate job names'
    out = HERE / 'jobs' / stage; out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('*.sbatch'):
        old.unlink()
    for j in jobs:
        assert j['gpus'] or (j['cpus'] <= 2 and j['mem'] == '16G'), 'CPU-only jobs must use <= 2 CPUs and <= 16G'
        (out / f"{j['name']}.sbatch").write_text(sbatch(j['name'], j['args'], j['limit'], node, j['gpus'], j['cpus'], j['mem'],
                                                         j['role'], j['checkpoint'], **j['kw']))
    plan = schedule(jobs, lanes)
    sub = HERE / 'jobs' / f'submit_{stage}.sh'; sub.write_text(submit(stage, jobs, plan)); sub.chmod(0o755)
    gpu_h = sum(j['est'] * j['gpus'] for j in jobs) / 60
    limit_gpu_h = sum(j['limit'] * j['gpus'] for j in jobs) / 60
    sched = dict(stage=stage, node=node, lanes=lanes, o1=o1, jobs=len(jobs), gpu_jobs=sum(1 for j in jobs if j['gpus']),
                 cpu_jobs=sum(1 for j in jobs if not j['gpus']), estimated_gpu_hours=round(gpu_h, 2),
                 time_limit_envelope_gpu_hours=round(limit_gpu_h, 2),
                 estimated_wall_hours=round(sum(g['wall_minutes'] for g in plan) / 60, 2), max_concurrent_gpus=lanes, plan=plan,
                 commands={j['name']: dict(args=j['args'], gpus=j['gpus'], cpus=j['cpus'], mem=j['mem'], limit=j['limit'],
                                           est=j['est'], after=j['after']) for j in jobs})
    (HERE / 'jobs' / f'schedule_{stage}.json').write_text(json.dumps(sched, indent=1) + '\n')
    return sched


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True); ap.add_argument('--node', default='node08')
    ap.add_argument('--lanes', type=int, default=4); ap.add_argument('--o1', action='store_true')
    a = ap.parse_args(); assert 1 <= a.lanes <= 4
    stages = ['fit_preflight', 'eval_preflight'] if a.stage == 'preflights' else [a.stage]
    for s in stages:
        sched = render(s, a.node, a.lanes, a.o1)
        print(json.dumps({k: v for k, v in sched.items() if k not in ('plan', 'commands')}))


if __name__ == '__main__':
    main()
