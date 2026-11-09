#!/usr/bin/env python3
"""Render Slurm scripts, dependency/lane schedules and submit scripts for ONE stage (launches nothing).

  python3 make_jobs.py --stage {stage,s1_preflight,s1,fit_preflight,eval_preflight,sweep,dev,final_fit,test,all} \
                       --node node08 [--lanes 4]
  python3 make_jobs.py --stage {a3_fit_preflight,a3_eval_preflight,a3_sweep,a3_dev,a3_final_fit,a3_test} --node node08
  python3 make_jobs.py --stage a4_test --node node08                            (Amendment A4)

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

Amendment A3 (2026-11-08, README), same constructors and resources; job names start with 'a3':
  a3_fit_preflight   18 bounded fits (the canonical 2-update preflight): 6 A3 kinds x 3 targets at LR 3e-3, subset 43
  a3_eval_preflight  6 bounded test-split evaluations with --campaign a3 ({native, mapped} x 3 targets; mapped uses the
                     maps_full 3e-3 preflight export)
  a3_sweep           18 subset-43 fits at 3e-3 (2 lanes) + 3 CPU export audits of exactly those runs
  a3_dev             per (A3 arm, target): the incumbent's existing subset-43 export (re-measured) and the 3e-3 export,
                     consecutive in one lane, + 3 native dev passes; all --campaign a3, 64 dev prompts, pass 0 (4 lanes)
  a3_final_fit       subset-44 fits at 3e-3 for the changed cells (needs selection_a3.json) + CPU export audits
  a3_test            changed cells x subsets 43/44 (maps_full 3 passes, others 1) + same-campaign native 3 passes for
                     each affected target (needs selection_a3.json)
Slurm limits are the lowered limits of the operational amendments (fits 25, preflight fits 20, evaluation preflights
30, dev KiCad 45 / others 15, test KiCad 50 / others 20 minutes; CPU export audits 60); estimates are measured L1 wall
times (sacct of the G4-G9 jobs).

Amendment A4 (2026-11-09, README):  python3 make_jobs.py --stage a4_test --node node08
  a4_test            fusion_delta test passes 1 and 2 of the 8 checkpoints released by audit_evals.py --stage a4
                     (validation/a4_test_plan.json): 16 jobs, 4 lanes, the test jobs' resources and lowered limits;
                     A3-campaign checkpoints keep --campaign a3. Natives are not re-run. Every job first runs
                     common_l1.guard('a4_test_authorized') (sbatch(guard=...); no other stage renders a guard line).

Amendment A5 (2026-11-09, README):  python3 make_jobs.py --stage a5_test --node node08
  a5_test            3 jobs (one per target, 1 GPU each) from validation/a5_test_plan.json; inside a job, for pass 0, 1,
                     2: native, maps_full s43, maps_full s44, fusion_delta s43, fusion_delta s44, all --campaign a5,
                     sequentially on the job's one GPU, with GPU UUID logging (a5_gpu/<job>_<id>.log). Lanes: KiCad;
                     math then NanoCoder (afterany). Rendered by render_a5(); render() and every other stage unchanged.
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import (PKG_REL, DOMAINS, LRS, ARMS, SWEEP_SUBSET, FINAL_SUBSET, TEST_PASSES, NATIVE_TEST_PASSES,  # noqa: E402
                       NODE_ROOT, A3_KINDS, A3_CAMPAIGN, run_id, read)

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
# Amendment A3: measured L1 wall minutes per job (sacct, G6-G9; mean over the six A3 kinds), and the lowered limits
A3_FIT_MIN = {'math': 3.1, 'nanocoder': 3.2, 'kicad': 5.4}
A3_HEAVY = {'body_r256': 1.15}
A3_DEV_MIN = {('math', 'mapped'): 1.2, ('nanocoder', 'mapped'): 2.2, ('kicad', 'mapped'): 8.6,
              ('math', 'native'): 1.5, ('nanocoder', 'native'): 2.3, ('kicad', 'native'): 15.7}
A3_TEST_MIN = {('math', 'mapped'): 2.4, ('nanocoder', 'mapped'): 3.4, ('kicad', 'mapped'): 13.9,
               ('math', 'native'): 2.9, ('nanocoder', 'native'): 3.7, ('kicad', 'native'): 30.1}
A3_EVAL_LIMIT = {'dev': {'math': 15, 'nanocoder': 15, 'kicad': 45}, 'test': {'math': 20, 'nanocoder': 20, 'kicad': 50}}
# Amendment A4: measured wall minutes of each checkpoint's pass-0 test job (sacct ElapsedRaw / 60; jobs 59460, 59444,
# 59486, 59469, 59454, 59438 on 2026-11-07 and 61226, 61215 on 2026-11-08)
A4_PASS0_MIN = {'4b_math_subset43_fusion_delta_lr1e-3': 141 / 60, '4b_math_subset44_fusion_delta_lr1e-3': 148 / 60,
                '4b_kicad_subset43_fusion_delta_lr1e-3': 902 / 60, '4b_kicad_subset44_fusion_delta_lr1e-3': 875 / 60,
                '4b_nanocoder_subset43_fusion_delta_lr3e-4': 199 / 60, '4b_nanocoder_subset44_fusion_delta_lr3e-4': 208 / 60,
                '4b_kicad_subset43_fusion_delta_lr3e-3': 803 / 60, '4b_kicad_subset44_fusion_delta_lr3e-3': 811 / 60}
A4_FLAG = 'a4_test_authorized'


def sbatch(name, args, minutes, node, gpus, cpus, mem, signal=False, receipt=True, offline=True, module=False, guard=None):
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
    if guard:   # Amendment A4: job-level policy flag + Slurm check, read from the extracted bundle (set -e stops the job)
        code = f'import sys; sys.path.insert(0, "{P}"); import common_l1; common_l1.guard("{guard}")'
        lines.append(f'{PY} -B -c {shlex.quote(code)}')
    cmd = [PY] + (['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2'] if module else []) + args
    lines.append(f'exec timeout --signal=TERM {max(60, minutes * 60 - 60)} {shlex.join(cmd)}')
    return '\n'.join(lines) + '\n'


def J(name, args, est, limit, gpus, cpus, mem, **kw):
    unit = kw.pop('unit', None)   # A3 dev: jobs of one unit run consecutively in one lane (schedule)
    return dict(name=name, args=args, est=est, limit=limit, gpus=gpus, cpus=cpus, mem=mem, kw=kw, after=kw.pop('after', []), unit=unit)


def gpu1(name, args, est, limit, **kw):
    return J(name, args, est, limit, 1, 8, '64G', **kw)


def fit(d, kind, lr, subset, preflight=False):
    est = 2.0 if preflight else FIT_MIN[d] * HEAVY.get(kind, 1.0)
    args = [f'{P}/l1_fit.py', '--lr', lr, '--manifest', f'{P}/manifests/4b_{d}_subset{subset}.json', '--size', '4b', '--kind', kind]
    name = ('fitpf_' if preflight else 'fit_') + run_id(d, subset, kind, lr)[3:]
    return J(name, args + (['--preflight'] if preflight else []), est, 20 if preflight else 60, 2, 16, '128G', signal=True, module=True)


def cpu(name, args, est, limit, mem='16G', **kw):
    return J(name, args, est, limit, 0, 2, mem, **kw)


def evaluation(split, d, method, checkpoint=None, run=None, p=0, preflight=False, campaign=None, unit=None):
    args = [f'{P}/l1_eval.py', '--split', split, '--domain', d, '--method', method, '--temperature', '0', '--timing-pass', str(p)]
    if checkpoint:
        args += ['--checkpoint', checkpoint]
    if split == 'dev':
        args += ['--workers', '2', '--worker', '0']
    if campaign:   # Amendment A3
        args += ['--campaign', campaign]
    a3 = 'a3' if campaign else ''
    if preflight:
        args += ['--preflight']
        return gpu1(f'{a3}evpf_{split}_{d}_{method}', args, 1.0 if campaign else 1.5, 30)
    est = (A3_DEV_MIN if split == 'dev' else A3_TEST_MIN)[(d, method)] if campaign else (DEV_MIN if split == 'dev' else TEST_MIN)[(d, method)]
    limit = A3_EVAL_LIMIT[split][d] if campaign else (60 if split == 'dev' else 90)
    tag = run[3:] if run else f'{d}_native'
    return gpu1(f'{a3}{split}_{tag}_p{p}', args, est, limit, unit=unit)


def a3fit(d, kind, subset, preflight=False):
    """Amendment A3 fit at LR 3e-3: the original fit() job with the 'a3' name prefix, measured estimate, lowered limit."""
    j = fit(d, kind, '3e-3', subset, preflight=preflight)
    j.update(name='a3' + j['name'], est=0.5 if preflight else A3_FIT_MIN[d] * A3_HEAVY.get(kind, 1.0), limit=20 if preflight else 25)
    return j


def a3_changed():
    f = HERE / 'selection_a3.json'
    if not f.exists():
        raise SystemExit('selection_a3.json missing: run select_lr.py --a3 on the A3 dev results first (README A3 gate)')
    return [tuple(c) for c in read(f)['changed']]


def a3_planned():
    """A3 test runs released by audit_evals.py --stage a3_test (a subset whose 3e-3 fit stopped or failed its export
    audit has no release and is not rendered; aggregate.py --a3 reports it)."""
    f = HERE / 'validation/a3_test_plan.json'
    if not f.exists():
        raise SystemExit('validation/a3_test_plan.json missing: run audit_evals.py --stage a3_test first (README A3 gate)')
    return {r for r, p in read(f).items() if 'keys' in p}


def a4_plan():
    """Amendment A4 runs released by audit_evals.py --stage a4."""
    f = HERE / 'validation/a4_test_plan.json'
    if not f.exists():
        raise SystemExit('validation/a4_test_plan.json missing: run audit_evals.py --stage a4 first (README A4)')
    return read(f)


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
    elif stage == 'a3_fit_preflight':
        jobs = [a3fit(d, k, SWEEP_SUBSET, preflight=True) for d in DOMAINS for k in A3_KINDS]
    elif stage == 'a3_eval_preflight':
        for d in DOMAINS:
            pf = ckpt(run_id(d, SWEEP_SUBSET, 'maps_full', '3e-3'), 'preflight')
            jobs.append(evaluation('test', d, 'native', preflight=True, campaign=A3_CAMPAIGN))
            jobs.append(evaluation('test', d, 'mapped', checkpoint=pf, preflight=True, campaign=A3_CAMPAIGN))
    elif stage == 'a3_sweep':
        jobs = [a3fit(d, k, SWEEP_SUBSET) for k in A3_KINDS for d in DOMAINS]
        jobs += [cpu(f'a3exportidx_s{SWEEP_SUBSET}_{d}', [f'{P}/export_index.py', '--subset', str(SWEEP_SUBSET), '--runs',
                                                         ','.join(run_id(d, SWEEP_SUBSET, k, '3e-3') for k in A3_KINDS)], 5, 60,
                     after=['__ALL_FITS__']) for d in DOMAINS]
    elif stage == 'a3_dev':
        chosen = selection()
        for d in DOMAINS:
            jobs.append(evaluation('dev', d, 'native', campaign=A3_CAMPAIGN))
            for i, k in enumerate(A3_KINDS):
                pair = [run_id(d, SWEEP_SUBSET, k, chosen[k][d]), run_id(d, SWEEP_SUBSET, k, '3e-3')]
                if i % 2:   # alternate which of the two runs first
                    pair.reverse()
                for r in pair:
                    jobs.append(evaluation('dev', d, 'mapped', checkpoint=ckpt(r), run=r, campaign=A3_CAMPAIGN, unit=f'{d}_{k}'))
    elif stage == 'a3_final_fit':
        changed = a3_changed()
        jobs = [a3fit(d, k, FINAL_SUBSET) for k, d in changed]
        jobs += [cpu(f'a3exportidx_s{FINAL_SUBSET}_{d}', [f'{P}/export_index.py', '--subset', str(FINAL_SUBSET), '--runs',
                                                         ','.join(run_id(d, FINAL_SUBSET, k, '3e-3') for k, dd in changed if dd == d)], 5, 60,
                     after=['__ALL_FITS__']) for d in DOMAINS if any(dd == d for _, dd in changed)]
    elif stage == 'a3_test':
        changed, planned = a3_changed(), a3_planned()
        for d in DOMAINS:
            runs = [(k, run_id(d, s, k, '3e-3')) for k, dd in changed if dd == d for s in (SWEEP_SUBSET, FINAL_SUBSET)]
            runs = [(k, r) for k, r in runs if r in planned]
            if runs:   # same-campaign native for every affected target
                jobs += [evaluation('test', d, 'native', p=p, campaign=A3_CAMPAIGN) for p in NATIVE_TEST_PASSES]
            for k, r in runs:
                jobs += [evaluation('test', d, 'mapped', checkpoint=ckpt(r), run=r, p=p, campaign=A3_CAMPAIGN) for p in TEST_PASSES[k]]
    elif stage == 'a4_test':
        for r, v in sorted(a4_plan().items()):
            d = v['domain']
            for p in v['passes']:
                j = evaluation('test', d, 'mapped', checkpoint=ckpt(r), run=r, p=p, campaign=A3_CAMPAIGN if v['campaign'] == 'a3' else None)
                j.update(name=f'a4test_{r[3:]}_p{p}', est=A4_PASS0_MIN.get(r, A3_TEST_MIN[(d, 'mapped')]), limit=A3_EVAL_LIMIT['test'][d])
                j['kw']['guard'] = A4_FLAG
                jobs.append(j)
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
        units = {}   # a job without a unit is its own unit (then identical to sorting jobs by (-est, name))
        for j in group:
            units.setdefault(j.get('unit') or j['name'], []).append(j)
        for u in sorted(units.values(), key=lambda js: (-sum(x['est'] for x in js), js[0]['name'])):
            i = load.index(min(load)); out[i] += [x['name'] for x in u]; load[i] += sum(x['est'] for x in u)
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


def render(stage, node, lanes, root=None):
    """root: output directory instead of jobs/ (test_cpu.py renders into a temporary directory)."""
    base = Path(root) if root else HERE / 'jobs'
    jobs = stage_jobs(stage)
    if not jobs:
        raise SystemExit(f'{stage}: no jobs to render (no changed cells in selection_a3.json)')
    names = [j['name'] for j in jobs]; assert len(names) == len(set(names)), 'duplicate job names'
    out = base / stage; out.mkdir(parents=True, exist_ok=True)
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
    sub = base / f'submit_{stage}.sh'; sub.write_text(script); sub.chmod(0o755)
    gpu_h = sum(j['est'] * j['gpus'] for j in jobs) / 60
    limit_gpu_h = sum(j['limit'] * j['gpus'] for j in jobs) / 60
    wall = sum(g['wall_minutes'] for g in plan) / 60
    sched = dict(stage=stage, node=node, lanes=lanes, jobs=len(jobs), gpu_jobs=sum(1 for j in jobs if j['gpus']),
                 cpu_jobs=sum(1 for j in jobs if not j['gpus']), estimated_gpu_hours=round(gpu_h, 2),
                 time_limit_envelope_gpu_hours=round(limit_gpu_h, 2), estimated_wall_hours=round(wall, 2),
                 max_concurrent_gpus=lanes, plan=plan,
                 commands={j['name']: dict(args=j['args'], gpus=j['gpus'], cpus=j['cpus'], mem=j['mem'], limit=j['limit'],
                                           est=j['est'], after=j['after']) for j in jobs})
    (base / f'schedule_{stage}.json').write_text(json.dumps(sched, indent=1) + '\n')
    return sched


# Amendment A5: Slurm limits and per-evaluation timeouts (minutes) from sacct ElapsedRaw of the existing evaluations of
# exactly these checkpoints/natives (README A5 table); estimates = measured means per evaluation (minutes).
A5_LIMIT = {'math': 75, 'kicad': 375, 'nanocoder': 90}
A5_EVAL_TIMEOUT = {('math', 'native'): 10, ('math', 'mapped'): 10, ('nanocoder', 'native'): 10, ('nanocoder', 'mapped'): 10,
                   ('kicad', 'native'): 45, ('kicad', 'mapped'): 25}
A5_EST = {'math': 2229 / 60, 'kicad': 15500 / 60, 'nanocoder': 3099 / 60}
A5_LANES = [['kicad'], ['math', 'nanocoder']]
A5_GPU_QUERY = 'nvidia-smi --query-gpu=index,uuid,name,clocks.max.sm --format=csv'


def a5_plan():
    f = HERE / 'validation/a5_test_plan.json'
    if not f.exists():
        raise SystemExit('validation/a5_test_plan.json missing: run audit_evals.py --stage a5 first (README A5)')
    return read(f)


def a5_job(d, plan, node):
    """One target: every A5 evaluation of d, interleaved by pass, sequentially on the job's single GPU."""
    name = f'a5test_{d}'
    srcs = [v for v in plan.values() if v['domain'] == d]
    order = ['native'] + [f'{k}_s{s}' for k in ('maps_full', 'fusion_delta') for s in (SWEEP_SUBSET, FINAL_SUBSET)]
    tag = lambda v: 'native' if v['method'] == 'native' else f"{v['kind']}_s{v['subset']}"  # noqa: E731
    srcs = sorted(srcs, key=lambda v: order.index(tag(v)))
    assert [tag(v) for v in srcs] == order, (d, [tag(v) for v in srcs])
    gpulog = f'{P}/a5_gpu/{name}_${{SLURM_JOB_ID}}.log'
    torch_uuid = ('import torch; p = torch.cuda.get_device_properties(0); '
                  'print("TORCH_DEVICE", torch.cuda.device_count(), p.name, "uuid", p.uuid, flush=True)')
    lines = ['#!/bin/bash', f'#SBATCH --job-name=l1-{name}', '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
             '#SBATCH --qos=high', f'#SBATCH --nodelist={node}', '#SBATCH --gres=gpu:1', '#SBATCH --cpus-per-task=8', '#SBATCH --mem=64G',
             f'#SBATCH --time={A5_LIMIT[d]}', f'#SBATCH --output={LOGS}/%x-%j.out', f'#SBATCH --error={LOGS}/%x-%j.err',
             'set -euo pipefail', f'cd {NODE_ROOT}',
             f'flock {NODE_ROOT}/.rebuttal-extract.lock tar -xf {BUNDLE} -C {NODE_ROOT}',
             f'test -f {NODE_ROOT}/model_staging/rebuttal_stage_receipt.json',
             f'test -f {NODE_ROOT}/model_staging/l1_stage_receipt.json',
             'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1',
             f'GPULOG={gpulog}', 'mkdir -p "$(dirname "$GPULOG")"', 'FAILED=0',
             'gpu() {  # same-GPU record: environment + nvidia-smi (all visible GPUs and the CUDA_VISIBLE_DEVICES one)',
             '  { echo "### $1 $(date -Is) job=${SLURM_JOB_ID} host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} '
             'SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset} SLURM_STEP_GPUS=${SLURM_STEP_GPUS:-unset} GPU_DEVICE_ORDINAL=${GPU_DEVICE_ORDINAL:-unset}"',
             f'    {A5_GPU_QUERY} || echo "nvidia-smi failed"',
             f'    echo "# -i ${{CUDA_VISIBLE_DEVICES:-0}}"; {A5_GPU_QUERY} -i "${{CUDA_VISIBLE_DEVICES:-0}}" || echo "nvidia-smi -i failed"',
             '  } 2>&1 | tee -a "$GPULOG"', '}',
             'tgpu() {  # the UUID torch sees as device 0',
             f'  {{ echo "### torch $1 $(date -Is)"; {PY} -B -c {shlex.quote(torch_uuid)} || echo "torch uuid query failed"; }} 2>&1 | tee -a "$GPULOG"', '}',
             'run() {  # run TAG TIMEOUT_S ARGS...; a failed evaluation is recorded and the job continues',
             '  local t=$1 lim=$2; shift 2; gpu "before $t"; local rc=0',
             f'  timeout --signal=TERM "$lim" {PY} "$@" || rc=$?',
             '  echo "### done $t $(date -Is) rc=$rc" | tee -a "$GPULOG"; [ "$rc" -eq 0 ] || FAILED=1', '}',
             'gpu start', 'tgpu start']
    for p in (0, 1, 2):
        for v in srcs:
            i = v['passes'].index(p)
            args = [f'{P}/l1_eval.py', '--split', 'test', '--domain', d, '--method', v['method'], '--temperature', '0', '--timing-pass', str(p)]
            if v['method'] == 'mapped':
                args += ['--checkpoint', ckpt(v['name'])]
            args += ['--campaign', 'a5']
            assert v['keys'][i]
            lines.append(f"run p{p}_{tag(v)} {A5_EVAL_TIMEOUT[(d, v['method'])] * 60} {shlex.join(args)}")
    lines += ['gpu end', 'tgpu end', 'echo "### A5 job finished FAILED=$FAILED" | tee -a "$GPULOG"', 'exit "$FAILED"']
    return name, '\n'.join(lines) + '\n', len(srcs) * 3


def render_a5(node, root=None):
    """Amendment A5 renderer (separate from render(): one job holds 15 evaluations of one target)."""
    base = Path(root) if root else HERE / 'jobs'
    plan = a5_plan()
    out = base / 'a5_test'; out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('*.sbatch'):
        old.unlink()
    names, n_eval = {}, 0
    for d in DOMAINS:
        name, text, n = a5_job(d, plan, node); names[d] = name; n_eval += n
        (out / f'{name}.sbatch').write_text(text)
    lines = ['#!/bin/bash', '# Submit stage a5_test (Turing login node). Renders only; review README A5 first.',
             '# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {LOGS}', 'OUT=submitted_a5_test.txt; : > "$OUT"']
    for i, lane in enumerate(A5_LANES):
        lines.append(f'prev=""  # lane {i} (1-GPU jobs)')
        for k, d in enumerate(lane):
            lines.append('dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"' if k == 0 else 'dep="--dependency=afterany:$prev"')
            lines.append(f'prev=$(sbatch --parsable $dep a5_test/{names[d]}.sbatch); echo "{names[d]} $prev" | tee -a "$OUT"')
    sub = base / 'submit_a5_test.sh'; sub.write_text('\n'.join(lines) + '\n'); sub.chmod(0o755)
    sched = dict(stage='a5_test', node=node, lanes=len(A5_LANES), jobs=len(names), gpu_jobs=len(names), cpu_jobs=0, evaluations=n_eval,
                 estimated_gpu_hours=round(sum(A5_EST.values()) / 60, 2), time_limit_envelope_gpu_hours=round(sum(A5_LIMIT.values()) / 60, 2),
                 estimated_wall_hours=round(max(sum(A5_EST[d] for d in lane) for lane in A5_LANES) / 60, 2), max_concurrent_gpus=len(A5_LANES),
                 lanes_plan=[[names[d] for d in lane] for lane in A5_LANES], limits_minutes=A5_LIMIT,
                 eval_timeouts_minutes={f'{d}/{m}': v for (d, m), v in A5_EVAL_TIMEOUT.items()})
    (base / 'schedule_a5_test.json').write_text(json.dumps(sched, indent=1) + '\n')
    return sched


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True); ap.add_argument('--node', default='node08')
    ap.add_argument('--lanes', type=int, default=4)
    a = ap.parse_args(); assert 1 <= a.lanes <= 4
    stages = ['stage', 's1_preflight', 's1', 'fit_preflight', 'eval_preflight', 'sweep', 'dev'] if a.stage == 'all' else [a.stage]
    if a.stage == 'a5_test':   # Amendment A5
        sched = render_a5(a.node)
        print(json.dumps({k: v for k, v in sched.items() if k not in ('plan', 'commands')})); return
    for s in stages:
        sched = render(s, a.node, a.lanes)
        print(json.dumps({k: v for k, v in sched.items() if k not in ('plan', 'commands')}))


if __name__ == '__main__':
    main()
