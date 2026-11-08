#!/usr/bin/env python3
"""Render Slurm scripts, dependency/lane schedules and submit scripts for ONE stage (launches nothing).

  python3 make_jobs.py --stage {stage,s1_preflight,s1,fit_preflight,eval_preflight,sweep,dev,final_fit,test,all} \
                       --node node08 [--lanes 4]

Stages (README section 6 runbook; each stage is submitted only after the previous gate passed and the matching
execution_policy.json flag was set by the user):
  stage           CPU (2 cores): stage_assets.py (adapters @ pinned revisions, setup files, KiCad token shards)
  s1_preflight    2 generation preflights (math, NanoCoder) + 3 capture preflights (paper preflight records)
  s1              generate math/NanoCoder -> capture math/NanoCoder/KiCad -> bind (CPU) -> PCA (DAG, <= 3 GPUs)
  fit_preflight   27 bounded 2-update fits: 9 kinds x 3 targets at LR 1e-3, subset 43 (2-GPU jobs, 2 lanes)
  eval_preflight  6 bounded evaluations on the Table-2 prompts: {native,mapped} x 3 targets (1-GPU jobs)
  sweep           108 fits: 9 kinds x 4 LRs x 3 targets, subset 43 (2 lanes) + 3 CPU export-audit jobs
  dev             108 mapped + 3 native dev evaluations (64 prompts, 1 pass; 4 lanes)
  final_fit       27 subset-44 fits at the selected LR (needs selection.json) + 3 CPU export-audit jobs
  test            selected configurations x 2 subsets on the 128 Table-2 prompts (maps_full 3 passes, others 1;
                  paper convention) + native 3 passes (needs selection.json)
Resources copy the historical jobs of the reused scripts (sacct): collection/capture 1 GPU, 8 CPUs (10 allocated),
64G; fits 2 GPUs, 16 CPUs (18 allocated), 128G, 60 min, USR1@120; canonical evaluations 1 GPU, 8 CPUs, 64G, 90 min;
CPU-only jobs 2 CPUs (jobs above 2 cores are billed a GPU). OMP/MKL threads 2.
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import (PKG_REL, DOMAINS, LRS, ARMS, SWEEP_SUBSET, FINAL_SUBSET, TEST_PASSES, NATIVE_TEST_PASSES,  # noqa: E402
                       NODE_ROOT, run_id, read)

BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/l1_code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs_l1'
PY = '/home/yashas.kotre/.venv/bin/python'   # relocated from opsd/.venv on 2026-10-06 (ENVIRONMENT.md)
P = PKG_REL
KINDS = [a['kind'] for a in ARMS]
# minutes per job, from sacct of the historical jobs (README section 5)
FIT_MIN = {'math': 3.6, 'nanocoder': 3.6, 'kicad': 8.6}
HEAVY = {'body_r256': 1.25, 'mapsfull_body_r128': 1.25}
DEV_MIN = {('math', 'mapped'): 2.3, ('nanocoder', 'mapped'): 3.0, ('kicad', 'mapped'): 13.0,
           ('math', 'native'): 2.6, ('nanocoder', 'native'): 3.0, ('kicad', 'native'): 16.0}
TEST_MIN = {('math', 'mapped'): 3.4, ('nanocoder', 'mapped'): 4.3, ('kicad', 'mapped'): 18.0,
            ('math', 'native'): 3.8, ('nanocoder', 'native'): 4.3, ('kicad', 'native'): 30.5}


def sbatch(name, args, minutes, node, gpus, cpus, mem, signal=False, receipt=True, offline=True, module=False):
    lines = ['#!/bin/bash', f'#SBATCH --job-name=l1-{name}', '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
             '#SBATCH --qos=high', f'#SBATCH --nodelist={node}']
    if gpus:
        lines.append(f'#SBATCH --gres=gpu:{gpus}')
    lines += [f'#SBATCH --cpus-per-task={cpus}', f'#SBATCH --mem={mem}', f'#SBATCH --time={minutes}',
              f'#SBATCH --output={LOGS}/%x-%j.out', f'#SBATCH --error={LOGS}/%x-%j.err']
    if signal:
        lines.append('#SBATCH --signal=B:USR1@120')
    lines += ['set -euo pipefail', f'cd {NODE_ROOT}',
              f'flock {NODE_ROOT}/.rebuttal-extract.lock tar -xf {BUNDLE} -C {NODE_ROOT}',
              f'test -f {NODE_ROOT}/model_staging/rebuttal_stage_receipt.json']
    if receipt:
        lines.append(f'test -f {NODE_ROOT}/model_staging/l1_stage_receipt.json')
    env = 'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1'
    lines.append(env + (' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1' if offline else ''))
    cmd = [PY] + (['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2'] if module else []) + args
    lines.append(f'exec timeout --signal=TERM {max(60, minutes * 60 - 60)} {shlex.join(cmd)}')
    return '\n'.join(lines) + '\n'


def J(name, args, est, limit, gpus, cpus, mem, **kw):
    return dict(name=name, args=args, est=est, limit=limit, gpus=gpus, cpus=cpus, mem=mem, kw=kw, after=kw.pop('after', []))


def gpu1(name, args, est, limit, **kw):
    return J(name, args, est, limit, 1, 8, '64G', **kw)


def fit(d, kind, lr, subset, preflight=False):
    est = 2.0 if preflight else FIT_MIN[d] * HEAVY.get(kind, 1.0)
    args = [f'{P}/l1_fit.py', '--lr', lr, '--manifest', f'{P}/manifests/4b_{d}_subset{subset}.json', '--size', '4b', '--kind', kind]
    name = ('fitpf_' if preflight else 'fit_') + run_id(d, subset, kind, lr)[3:]
    return J(name, args + (['--preflight'] if preflight else []), est, 20 if preflight else 60, 2, 16, '128G', signal=True, module=True)


def cpu(name, args, est, limit, mem='16G', **kw):
    return J(name, args, est, limit, 0, 2, mem, **kw)


def evaluation(split, d, method, checkpoint=None, run=None, p=0, preflight=False):
    args = [f'{P}/l1_eval.py', '--split', split, '--domain', d, '--method', method, '--temperature', '0', '--timing-pass', str(p)]
    if checkpoint:
        args += ['--checkpoint', checkpoint]
    if split == 'dev':
        args += ['--workers', '2', '--worker', '0']
    if preflight:
        args += ['--preflight']
        return gpu1(f'evpf_{split}_{d}_{method}', args, 1.5, 30)
    est = (DEV_MIN if split == 'dev' else TEST_MIN)[(d, method)]
    tag = run[3:] if run else f'{d}_native'
    return gpu1(f'{split}_{tag}_p{p}', args, est, 60 if split == 'dev' else 90)


def ckpt(run, folder='fits'):
    return f'{P}/{folder}/{run}/export/model.safetensors'


def selection():
    f = HERE / 'selection.json'
    if not f.exists():
        raise SystemExit('selection.json missing: run select_lr.py on the dev results first (README gate G6)')
    return read(f)['chosen']


def stage_jobs(stage):
    jobs = []
    if stage == 'stage':
        jobs.append(J('stage_assets', [f'{P}/stage_assets.py', '--root', NODE_ROOT], 15, 120, 0, 2, '8G', receipt=False, offline=False))
    elif stage == 's1_preflight':
        for d in ('math', 'nanocoder'):
            jobs.append(gpu1(f'genpf_{d}', [f'{P}/s1_generate.py', '--scope', f'4b_{d}', '--stage', 'generate', '--preflight'], 4, 20))
        for d in DOMAINS:
            jobs.append(gpu1(f'cappf_{d}', [f'{P}/s1_capture.py', '--domain', d, '--preflight'], 4, 20))
    elif stage == 's1':
        gen = {d: gpu1(f'gen_{d}', [f'{P}/s1_generate.py', '--scope', f'4b_{d}', '--stage', 'generate'], e, lim)
               for d, e, lim in (('math', 6, 120), ('nanocoder', 35, 180))}
        cap = {d: gpu1(f'cap_{d}', [f'{P}/s1_capture.py', '--domain', d], e, lim, after=[f'gen_{d}'] if d in gen else [])
               for d, e, lim in (('math', 7, 120), ('nanocoder', 9, 120), ('kicad', 65, 240))}
        bind = {d: cpu(f'bind_{d}', [f'{P}/s1_bind.py', '--domain', d], 30, 120, after=[f'cap_{d}']) for d in DOMAINS}
        pca = gpu1('pca', [f'{P}/s1_pca.py'], 10, 60, after=[f'bind_{d}' for d in DOMAINS])
        jobs = list(gen.values()) + list(cap.values()) + list(bind.values()) + [pca]
    elif stage == 'fit_preflight':
        jobs = [fit(d, k, '1e-3', SWEEP_SUBSET, preflight=True) for d in DOMAINS for k in KINDS]
    elif stage == 'eval_preflight':
        for d in DOMAINS:
            pf = ckpt(run_id(d, SWEEP_SUBSET, 'maps_full', '1e-3'), 'preflight')
            jobs.append(evaluation('test', d, 'native', preflight=True))   # no dev preflight: see l1_eval.py
            jobs.append(evaluation('test', d, 'mapped', checkpoint=pf, preflight=True))
    elif stage == 'sweep':
        jobs = [fit(d, k, lr, SWEEP_SUBSET) for k in KINDS for lr in LRS for d in DOMAINS]
        jobs += [cpu(f'exportidx_s{SWEEP_SUBSET}_{d}', [f'{P}/export_index.py', '--subset', str(SWEEP_SUBSET), '--domain', d], 75, 300,
                     after=['__ALL_FITS__']) for d in DOMAINS]
    elif stage == 'dev':
        for d in DOMAINS:
            jobs.append(evaluation('dev', d, 'native'))
            for k in KINDS:
                for lr in LRS:
                    r = run_id(d, SWEEP_SUBSET, k, lr)
                    jobs.append(evaluation('dev', d, 'mapped', checkpoint=ckpt(r), run=r))
    elif stage == 'final_fit':
        chosen = selection()
        jobs = [fit(d, k, chosen[k][d], FINAL_SUBSET) for k in KINDS for d in DOMAINS if chosen[k][d]]
        jobs += [cpu(f'exportidx_s{FINAL_SUBSET}_{d}', [f'{P}/export_index.py', '--subset', str(FINAL_SUBSET), '--domain', d], 25, 120,
                     after=['__ALL_FITS__']) for d in DOMAINS]
    elif stage == 'test':
        chosen = selection()
        for d in DOMAINS:
            for p in NATIVE_TEST_PASSES:
                jobs.append(evaluation('test', d, 'native', p=p))
            for k in KINDS:
                if not chosen[k][d]:
                    continue
                for s in (SWEEP_SUBSET, FINAL_SUBSET):
                    r = run_id(d, s, k, chosen[k][d])
                    for p in TEST_PASSES[k]:
                        jobs.append(evaluation('test', d, 'mapped', checkpoint=ckpt(r), run=r, p=p))
    else:
        raise SystemExit(stage)
    return jobs


def schedule(jobs, lanes):
    """Lane plan bounding concurrent GPUs to `lanes`: 2-GPU fits use lanes//2 lanes; 1-GPU jobs use `lanes` lanes;
    jobs with explicit 'after' dependencies (S1 DAG, CPU audits) are chained by afterok and counted separately."""
    plan = []
    fits = [j for j in jobs if j['gpus'] == 2]
    ones = [j for j in jobs if j['gpus'] == 1 and not j['after']]
    for group, n in ((fits, max(1, lanes // 2)), (ones, lanes)):
        out, load = [[] for _ in range(n)], [0.0] * n
        for j in sorted(group, key=lambda x: (-x['est'], x['name'])):
            i = load.index(min(load)); out[i].append(j['name']); load[i] += j['est']
        plan.append(dict(lanes=[l for l in out if l], wall_minutes=max(load) if group else 0.0, gpus_per_job=group[0]['gpus'] if group else 0))
    return plan


def submit(stage, jobs, plan):
    lines = ['#!/bin/bash', f'# Submit stage {stage} (Turing login node). Renders only; review README gates first.',
             '# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {LOGS}', f'OUT=submitted_{stage}.txt; : > "$OUT"',
             'declare -A ID']
    tails = []
    for group in plan:
        for i, lane in enumerate(group['lanes']):
            if group['gpus_per_job'] == 2:
                tails.append(lane[-1])
            lines.append(f'prev=""  # lane {i} ({group["gpus_per_job"]}-GPU jobs)')
            for k, name in enumerate(lane):
                lines.append('dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"' if k == 0 else 'dep="--dependency=afterany:$prev"')
                lines.append(f'prev=$(sbatch --parsable $dep {stage}/{name}.sbatch); ID[{name}]=$prev; echo "{name} $prev" | tee -a "$OUT"')
    dag = [j for j in jobs if j['after'] or (j['gpus'] == 0)]
    done = set(n for g in plan for l in g['lanes'] for n in l)
    while dag:
        progressed = False
        for j in list(dag):
            deps, kind = j['after'], 'afterok'
            if deps == ['__ALL_FITS__']:   # lanes are afterany chains: their tails end after every fit of the stage;
                deps, kind = tails, 'afterany'   # afterany so that a diverged fit does not block the export audit
            if all(dd in done for dd in deps):
                dep = (f' --dependency={kind}:' + ':'.join('${ID[%s]}' % dd for dd in deps)) if deps else ''
                lines.append(f'id=$(sbatch --parsable{dep} {stage}/{j["name"]}.sbatch); ID[{j["name"]}]=$id; echo "{j["name"]} $id" | tee -a "$OUT"')
                done.add(j['name']); dag.remove(j); progressed = True
        assert progressed, f'unresolvable dependencies {[j["name"] for j in dag]}'
    return '\n'.join(lines) + '\n'


def render(stage, node, lanes):
    jobs = stage_jobs(stage)
    names = [j['name'] for j in jobs]; assert len(names) == len(set(names)), 'duplicate job names'
    out = HERE / 'jobs' / stage; out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('*.sbatch'):
        old.unlink()
    for j in jobs:
        assert j['gpus'] or j['cpus'] <= 2, 'CPU-only jobs must use <= 2 CPUs'
        (out / f"{j['name']}.sbatch").write_text(sbatch(j['name'], j['args'], j['limit'], node, j['gpus'], j['cpus'], j['mem'], **j['kw']))
    plan = schedule(jobs, lanes)
    if stage == 's1':   # explicit DAG: gen_math, gen_nanocoder, cap_kicad start together (3 GPUs), then chains
        plan = [dict(lanes=[['gen_math'], ['gen_nanocoder'], ['cap_kicad']], wall_minutes=65, gpus_per_job=1)]
        for j in jobs:
            if j['name'] == 'cap_kicad':
                j['after'] = []
        jobs_dag = [j for j in jobs if j['name'] not in ('gen_math', 'gen_nanocoder', 'cap_kicad')]
        script = submit(stage, jobs_dag, plan)
    else:
        script = submit(stage, [j for j in jobs if j['after'] or j['gpus'] == 0 or (j['gpus'] == 1 and j['after'])], plan) \
            if any(j['after'] or j['gpus'] == 0 for j in jobs) else submit(stage, [], plan)
    sub = HERE / 'jobs' / f'submit_{stage}.sh'; sub.write_text(script); sub.chmod(0o755)
    gpu_h = sum(j['est'] * j['gpus'] for j in jobs) / 60
    limit_gpu_h = sum(j['limit'] * j['gpus'] for j in jobs) / 60
    wall = sum(g['wall_minutes'] for g in plan) / 60
    sched = dict(stage=stage, node=node, lanes=lanes, jobs=len(jobs), gpu_jobs=sum(1 for j in jobs if j['gpus']),
                 cpu_jobs=sum(1 for j in jobs if not j['gpus']), estimated_gpu_hours=round(gpu_h, 2),
                 time_limit_envelope_gpu_hours=round(limit_gpu_h, 2), estimated_wall_hours=round(wall, 2),
                 max_concurrent_gpus=lanes, plan=plan,
                 commands={j['name']: dict(args=j['args'], gpus=j['gpus'], cpus=j['cpus'], mem=j['mem'], limit=j['limit'],
                                           est=j['est'], after=j['after']) for j in jobs})
    (HERE / 'jobs' / f'schedule_{stage}.json').write_text(json.dumps(sched, indent=1) + '\n')
    return sched


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True); ap.add_argument('--node', default='node08')
    ap.add_argument('--lanes', type=int, default=4)
    a = ap.parse_args(); assert 1 <= a.lanes <= 4
    stages = ['stage', 's1_preflight', 's1', 'fit_preflight', 'eval_preflight', 'sweep', 'dev'] if a.stage == 'all' else [a.stage]
    for s in stages:
        sched = render(s, a.node, a.lanes)
        print(json.dumps({k: v for k, v in sched.items() if k not in ('plan', 'commands')}))


if __name__ == '__main__':
    main()
