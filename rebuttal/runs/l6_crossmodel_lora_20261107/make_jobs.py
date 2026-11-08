#!/usr/bin/env python3
"""Render Slurm scripts, lane plans and submit scripts for ONE L6 stage (renders only; submits nothing).

  python3 -B make_jobs.py --stage {preflight,solve,fit_xavier,fit_lsq,dev,eval,fallback_native_preflight,fallback_native,
                                   fallback_reference,all}
                          [--node node08] [--lanes 4] [--o1]

Stages (README section 6; each is submitted only after the previous gate passed and the user set its policy flag):
  preflight          solve preflight (16 records, 1 GPU) -> lsq fit preflight; xavier fit preflight (3 updates, 2 GPUs);
                     CPU audits of the three outputs; bounded evaluation preflights (8 length-stratified prompts x 4 tasks)
                     of the xavier LoRA preflight export and of the lsq_only preflight export (1 GPU each)
  solve              full least-squares solve on the 8,192 records (1 GPU) -> CPU solve audit
  fit_xavier         xavier body-LoRA fit(s) (core LR 1e-4; --o1 also 1e-3; 2 GPUs) -> CPU export audits
  fit_lsq            lsq body-LoRA fit(s) (needs the audited solve) -> CPU export audits
  dev                (O1 only) every fit arm x 4 tasks on the 32-prompt dev subset, pass 0
  eval               confirmation: lsq_only + the evaluated fit arms (core: both LR-1e-4 arms; O1: the dev-selected LR
                     per projection, data/lr_selection.json) x 4 tasks, pass 0
  fallback_native_preflight / fallback_native   bounded native preflight (4 tasks), then native Qwen3-8B DFlash 3 passes
                     x 4 tasks (only if t1o's same-campaign natives are unavailable)
  fallback_reference t1o reference cells x 4 tasks, pass 0 (only if t1o's evaluations are unavailable)
L6b stages (README Amendment A3; flags l6b_*; `--stage l6b_all` renders all of them):
  l6b_preflight      3-update fit preflights of rectid_r128_lr1e-4 and rectid_map_r128_lr1e-4 (2 GPUs each) -> CPU export
                     audits -> bounded evaluation preflights of both preflight exports (8 prompts x 4 tasks, 1 GPU each)
  l6b_fit            the four L6b fits (rectid / rectid_map x LR 1e-4, 1e-3; 2 GPUs) -> CPU export audits
  l6b_dev            the four L6b fits x 4 tasks on the 32-prompt dev subset, pass 0
  l6b_eval           confirmation: the dev-selected LR per L6b interface (data/l6b_lr_selection.json) x 4 tasks, pass 0
  l6b_native         optional (l6b_native_authorized): native Qwen3-8B DFlash 3 passes x 4 tasks via l6b_eval.py
--root DIR renders into DIR instead of jobs/ (tests); --selection is a test hook for l6b_eval only.
Resources: fits 2 GPUs, 16 CPUs (18 allocated), 128G; GPU solve/evaluations 1 GPU, 8 CPUs, 64G; CPU-only jobs 2 CPUs,
16G (u22 bills CPU jobs above 2 cores as a GPU). Every job extracts the bundle and runs node_check.py under the
extraction lock. Expected minutes come from recorded durations (README section 7); limits are ~2.5x (fits/evaluations
resume from resume.pt / per-prompt rows, so a TIMEOUT costs a resubmission only).
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l6 as C  # noqa: E402
import common_l6b as B  # noqa: E402

P = C.REL
# expected minutes per job (README section 7): fits = Table 22 AUF fit 1,898.6 s + setup/export (t1o est 33 min) + LoRA;
# solve = paper T4 closed-form solve 1,067 s at 3.0 M positions scaled to 2.70 M + I/O; evaluations = paper/t1o seconds
FIT_EST, FIT_LIMIT = 35, 90
FITPF_EST, FITPF_LIMIT = 8, 25
SOLVE_EST, SOLVE_LIMIT, SOLVEPF_EST, SOLVEPF_LIMIT = 25, 75, 6, 20
EVAL_EST = {'lora': {'math': 11, 'gsm': 7, 'code': 24, 'chat': 34}, 'lsq_only': {'math': 8.5, 'gsm': 5, 'code': 11, 'chat': 21},
            'native': {'math': 10, 'gsm': 6, 'code': 10, 'chat': 20}}
EVAL_LIMIT = {'math': 45, 'gsm': 45, 'code': 60, 'chat': 85}
DEV_EST = {'math': 4, 'gsm': 3, 'code': 7, 'chat': 10}
DEV_LIMIT = {'math': 20, 'gsm': 20, 'code': 30, 'chat': 40}
EVPF_EST, EVPF_LIMIT = 10, 30
CPU_EST = {'solve': 10, 'fit': 15}
CPU_LIMIT = {'solve': 45, 'fit': 60}
# L6b (Amendment A3) expected minutes = L6's RECORDED Slurm elapsed times (sacct, node08, 2026-11-07/08):
# fit preflights 0:26-0:27; LoRA fits 28:55-31:14 (t1o maps-only AUF fits 30:40-30:42; rectid_map trains both -> 34);
# eval preflight 6:14 (xavier export); dev per task xavier-LoRA lr1e-4 8:32/2:58/11:31/15:47, lsq-LoRA 2:42/1:24/3:10/6:52;
# confirmation xavier-LoRA lr1e-3 17:52/8:55/33:59/44:45, lsq-LoRA 7:17/3:52/9:48/19:13; natives 7:26/4:08/8:52/17:57.
# rectid (frozen identity) is budgeted at the slow (xavier-like) speed, rectid_map at the lsq-like speed (README A3 s.7).
B_FITPF_EST, B_FITPF_LIMIT = 1, 25
B_FIT_EST = {'rectid': 32, 'rectid_map': 34}
B_EVPF_EST, B_EVPF_LIMIT = 6.5, 30
B_DEV_EST = {'rectid': {'math': 8.5, 'gsm': 3, 'code': 11.5, 'chat': 16},
             'rectid_map': {'math': 2.7, 'gsm': 1.4, 'code': 3.3, 'chat': 7.2}}
B_EVAL_EST = {'rectid': {'math': 18, 'gsm': 9, 'code': 34, 'chat': 45},
              'rectid_map': {'math': 7.5, 'gsm': 4, 'code': 10, 'chat': 19.5},
              'native': {'math': 7.5, 'gsm': 4.2, 'code': 9, 'chat': 18}}
B_EVAL_LIMIT = {'math': 45, 'gsm': 45, 'code': 75, 'chat': 100}
B_STAGES = ['l6b_preflight', 'l6b_fit', 'l6b_dev', 'l6b_eval', 'l6b_native']


def sbatch(j, node):
    lines = ['#!/bin/bash', f"#SBATCH --job-name=l6-{j['name']}", '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
             '#SBATCH --qos=high', f'#SBATCH --nodelist={node}']
    if j['gpus']:
        lines.append(f"#SBATCH --gres=gpu:{j['gpus']}")
    lines += [f"#SBATCH --cpus-per-task={j['cpus']}", f"#SBATCH --mem={j['mem']}", f"#SBATCH --time={j['limit']}",
              f'#SBATCH --output={C.LOGS}/%x-%j.out', f'#SBATCH --error={C.LOGS}/%x-%j.err']
    if j['gpus'] == 2:
        lines.append('#SBATCH --signal=B:USR1@120')
    check = [C.PY, f'{P}/node_check.py', '--role', j['role']] + (['--checkpoint', j['checkpoint']] if j['checkpoint'] else [])
    lines += ['set -euo pipefail', f'cd {C.NODE_ROOT}', f'flock {C.LOCK} tar -xf {C.BUNDLE} -C {C.NODE_ROOT}',
              f'test -f {C.NODE_ROOT}/model_staging/rebuttal_stage_receipt.json',
              f'export L6_BUNDLE_SHA256=$(sha256sum {C.BUNDLE} | cut -c1-64)',
              'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1',
              f'flock {C.LOCK} {shlex.join(check)}']
    budget = max(60, j['limit'] * 60 - 90)
    for k, args in enumerate(j['cmds']):
        cmd = [C.PY] + (['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2'] if j['gpus'] == 2 else []) + args
        prefix = 'exec ' if k == len(j['cmds']) - 1 else ''
        lines.append(f'{prefix}timeout --signal=TERM {budget} {shlex.join(cmd)}')
    return '\n'.join(lines) + '\n'


def J(name, cmds, est, limit, gpus, role, after=(), checkpoint=None):
    cpus, mem = {0: (2, '16G'), 1: (8, '64G'), 2: (16, '128G')}[gpus]
    return dict(name=name, cmds=cmds, est=est, limit=limit, gpus=gpus, cpus=cpus, mem=mem, role=role, after=list(after),
                checkpoint=checkpoint)


def fit_arms(o1, interface):
    return [k for k, v in C.ARMS.items() if v['interface'] == interface and (v['core'] or o1)]


def eval_arms(o1):
    if not o1:
        return [k for k, v in C.ARMS.items() if v['core']]
    f = HERE / 'data/lr_selection.json'
    if not f.exists():
        raise SystemExit('data/lr_selection.json missing: run select_lr.py after the dev stage (README gate G5)')
    return list(C.read(f)['selected'].values())


def ev(arm, task, kind, cohort='confirmation', preflight=False, after=()):
    args = [f'{P}/l6_eval.py', '--arm', arm, '--task', task, '--timing-pass', '0']
    if cohort == 'dev':
        args += ['--cohort', 'dev']
    if preflight:
        args.append('--preflight')
    ck = None if arm == 'native' else (C.t1o_checkpoint_rel(arm[4:]) if arm.startswith('ref:') else C.checkpoint_rel(arm, preflight))
    if cohort == 'dev':
        return J(f'dev_{arm}_{task}', [args], DEV_EST[task], DEV_LIMIT[task], 1, 'eval', after, ck)
    return J(f'ev_{arm.replace(":", "_")}_{task}', [args], EVAL_EST[kind][task], EVAL_LIMIT[task], 1, 'eval', after, ck)


def l6b_eval_arms(selection=None):
    if selection is None:
        if not B.SELECTION.exists():
            raise SystemExit('data/l6b_lr_selection.json missing: run select_lr.py --l6b after the l6b_dev stage (README A3)')
        selection = C.read(B.SELECTION)['selected']
    assert set(selection) == set(B.INTERFACES) and all(v is None or B.ARMS[v]['interface'] == k for k, v in selection.items()), \
        selection
    return [selection[i] for i in B.INTERFACES if selection[i]]      # null = both LRs of that interface stopped (reported)


def ev_b(arm, task, cohort='confirmation', preflight=False, timing='0', after=()):
    args = [f'{P}/l6b_eval.py', '--arm', arm, '--task', task, '--timing-pass', timing]
    if cohort == 'dev':
        args += ['--cohort', 'dev']
    if preflight:
        args.append('--preflight')
    if arm == 'native':
        return J(f'b_ev_native_{task}_p{timing}', [args], B_EVAL_EST['native'][task], EVAL_LIMIT[task], 1, 'eval', after)
    i = B.ARMS[arm]['interface']; ck = B.checkpoint_rel(arm, preflight)
    if cohort == 'dev':
        return J(f'b_dev_{arm}_{task}', [args], B_DEV_EST[i][task], DEV_LIMIT[task], 1, 'eval', after, ck)
    return J(f'b_ev_{arm}_{task}', [args], B_EVAL_EST[i][task], B_EVAL_LIMIT[task], 1, 'eval', after, ck)


def l6b_stage_jobs(stage, selection=None):
    jobs = []
    if stage == 'l6b_preflight':
        for arm in B.PREFLIGHT_ARMS:
            i = B.ARMS[arm]['interface']
            jobs.append(J(f'b_fitpf_{i}', [[f'{P}/l6b_fit.py', '--arm', arm, '--preflight']], B_FITPF_EST, B_FITPF_LIMIT, 2,
                          'l6b_fit'))
            jobs.append(J(f'b_audit_fitpf_{i}', [[f'{P}/l6b_export_audit.py', '--arm', arm, '--preflight']], CPU_EST['fit'],
                          CPU_LIMIT['fit'], 0, 'l6b_export', after=[f'b_fitpf_{i}']))
            jobs.append(J(f'b_evpf_{i}', [ev_b(arm, t, preflight=True)['cmds'][0] for t in C.TASKS], B_EVPF_EST, B_EVPF_LIMIT, 1,
                          'eval', after=[f'b_audit_fitpf_{i}'], checkpoint=B.checkpoint_rel(arm, True)))
    elif stage == 'l6b_fit':
        for arm, a in B.ARMS.items():
            jobs.append(J(f'b_fit_{arm}', [[f'{P}/l6b_fit.py', '--arm', arm]], B_FIT_EST[a['interface']], FIT_LIMIT, 2,
                          'l6b_fit'))
            jobs.append(J(f'b_audit_{arm}', [[f'{P}/l6b_export_audit.py', '--arm', arm]], CPU_EST['fit'], CPU_LIMIT['fit'], 0,
                          'l6b_export', after=[f'b_fit_{arm}']))
    elif stage == 'l6b_dev':
        jobs = [ev_b(arm, t, cohort='dev') for arm in B.ARMS for t in C.TASKS]
    elif stage == 'l6b_eval':
        jobs = [ev_b(arm, t) for arm in l6b_eval_arms(selection) for t in C.TASKS]
    elif stage == 'l6b_native':
        jobs = [ev_b('native', t, timing=p) for p in ('0', '1', '2') for t in C.TASKS]
    else:
        raise SystemExit(stage)
    return jobs


def stage_jobs(stage, o1, selection=None):
    if stage in B_STAGES:
        return l6b_stage_jobs(stage, selection)
    jobs = []
    if stage == 'preflight':
        jobs.append(J('solve_pf', [[f'{P}/l6_solve.py', '--preflight']], SOLVEPF_EST, SOLVEPF_LIMIT, 1, 'solve'))
        jobs.append(J('audit_solve_pf', [[f'{P}/l6_export_audit.py', '--target', 'solve', '--preflight']], 5, 30, 0, 'export',
                      after=['solve_pf']))
        jobs.append(J('fitpf_xavier', [[f'{P}/l6_fit.py', '--arm', 'xavier_r128_lr1e-4', '--preflight']], FITPF_EST, FITPF_LIMIT, 2, 'fit'))
        jobs.append(J('fitpf_lsq', [[f'{P}/l6_fit.py', '--arm', 'lsq_r128_lr1e-4', '--preflight']], FITPF_EST, FITPF_LIMIT, 2, 'fit',
                      after=['audit_solve_pf']))
        for arm, dep in (('xavier_r128_lr1e-4', 'fitpf_xavier'), ('lsq_r128_lr1e-4', 'fitpf_lsq')):
            jobs.append(J(f'audit_{dep}', [[f'{P}/l6_export_audit.py', '--target', 'fit', '--arm', arm, '--preflight']],
                          CPU_EST['fit'], CPU_LIMIT['fit'], 0, 'export', after=[dep]))
        for arm, dep in (('xavier_r128_lr1e-4', 'audit_fitpf_xavier'), (C.LSQ_ONLY, 'audit_solve_pf')):
            cmds = [ev(arm, t, 'lora', preflight=True)['cmds'][0] for t in C.TASKS]
            jobs.append(J(f'evpf_{arm}', cmds, EVPF_EST, EVPF_LIMIT, 1, 'eval', after=[dep]))
    elif stage == 'solve':
        jobs.append(J('solve', [[f'{P}/l6_solve.py']], SOLVE_EST, SOLVE_LIMIT, 1, 'solve'))
        jobs.append(J('audit_solve', [[f'{P}/l6_export_audit.py', '--target', 'solve']], CPU_EST['solve'], CPU_LIMIT['solve'], 0,
                      'export', after=['solve']))
    elif stage in ('fit_xavier', 'fit_lsq'):
        for arm in fit_arms(o1, stage.split('_')[1]):
            jobs.append(J(f'fit_{arm}', [[f'{P}/l6_fit.py', '--arm', arm]], FIT_EST, FIT_LIMIT, 2, 'fit'))
            jobs.append(J(f'audit_{arm}', [[f'{P}/l6_export_audit.py', '--target', 'fit', '--arm', arm]], CPU_EST['fit'],
                          CPU_LIMIT['fit'], 0, 'export', after=[f'fit_{arm}']))
    elif stage == 'dev':
        if not o1:
            raise SystemExit('the dev stage exists only under O1 (LR grid)')
        jobs = [ev(arm, t, 'lora', cohort='dev') for arm in C.ARMS for t in C.TASKS]
    elif stage == 'eval':
        jobs = [ev(C.LSQ_ONLY, t, 'lsq_only') for t in C.TASKS] + [ev(arm, t, 'lora') for arm in eval_arms(o1) for t in C.TASKS]
    elif stage == 'fallback_native_preflight':
        cmds = [ev('native', t, 'native', preflight=True)['cmds'][0] for t in C.TASKS]
        jobs.append(J('evpf_native', cmds, EVPF_EST, EVPF_LIMIT, 1, 'eval'))
    elif stage == 'fallback_native':
        for p in ('0', '1', '2'):
            for t in C.TASKS:
                j = ev('native', t, 'native'); j['name'] = f'ev_native_{t}_p{p}'
                i = j['cmds'][0].index('--timing-pass'); j['cmds'][0][i + 1] = p
                jobs.append(j)
    elif stage == 'fallback_reference':
        jobs = [ev(f'ref:{r}', t, 'lora' if 'auf' in r else 'lsq_only') for r in C.T1O_REF_CELLS for t in C.TASKS]
    else:
        raise SystemExit(stage)
    return jobs


def plan(jobs, lanes):
    """Lanes bound concurrent GPUs: 2-GPU jobs in lanes//2 chains, 1-GPU jobs in `lanes` chains (longest first);
    jobs with explicit 'after' dependencies and CPU jobs are chained by afterok and not laned."""
    out = []
    for gpus, n in ((2, max(1, lanes // 2)), (1, lanes)):
        group = [j for j in jobs if j['gpus'] == gpus and not j['after']]
        chains, load = [[] for _ in range(n)], [0.0] * n
        for j in sorted(group, key=lambda x: (-x['est'], x['name'])):
            i = load.index(min(load)); chains[i].append(j['name']); load[i] += j['est']
        out.append(dict(gpus_per_job=gpus, lanes=[c for c in chains if c], wall_minutes=max(load) if group else 0.0))
    return out


def submit_script(stage, jobs, lanes_plan):
    lines = ['#!/bin/bash', f'# Submit L6 stage {stage} from the Turing login node. Renders only; check the README gate first.',
             '# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages\' GPU jobs.',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {C.LOGS}', f'OUT=submitted_{stage}.txt; : > "$OUT"',
             'declare -A ID']
    for group in lanes_plan:
        for i, lane in enumerate(group['lanes']):
            lines.append(f"prev=\"\"  # lane {i} ({group['gpus_per_job']}-GPU jobs)")
            for k, name in enumerate(lane):
                lines.append('dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"' if k == 0
                             else 'dep="--dependency=afterany:$prev"')
                lines.append(f'prev=$(sbatch --parsable $dep {stage}/{name}.sbatch); ID[{name}]=$prev; echo "{name} $prev" | tee -a "$OUT"')
    done = {n for g in lanes_plan for lane in g['lanes'] for n in lane}
    rest = [j for j in jobs if j['name'] not in done]
    while rest:
        progressed = False
        for j in list(rest):
            if all(d in done for d in j['after']):
                dep = (' --dependency=afterok:' + ':'.join('${ID[%s]}' % d for d in j['after'])) if j['after'] else ''
                lines.append(f'id=$(sbatch --parsable{dep} {stage}/{j["name"]}.sbatch); ID[{j["name"]}]=$id; echo "{j["name"]} $id" | tee -a "$OUT"')
                done.add(j['name']); rest.remove(j); progressed = True
        assert progressed, f'unresolvable dependencies: {[j["name"] for j in rest]}'
    return '\n'.join(lines) + '\n'


def render(stage, node, lanes, o1, root=None, selection=None):
    jobs = stage_jobs(stage, o1, selection)
    names = [j['name'] for j in jobs]
    assert len(names) == len(set(names)), 'duplicate job names'
    root = Path(root) if root else HERE / 'jobs'
    out = root / stage
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('*.sbatch'):
        old.unlink()
    for j in jobs:
        assert j['gpus'] or (j['cpus'] <= 2 and j['mem'] == '16G'), 'CPU-only jobs must use <= 2 CPUs and <= 16G'
        assert j['gpus'] <= 2
        (out / f"{j['name']}.sbatch").write_text(sbatch(j, node))
    lp = plan(jobs, lanes)
    sub = root / f'submit_{stage}.sh'
    sub.write_text(submit_script(stage, jobs, lp)); sub.chmod(0o755)
    sched = dict(stage=stage, node=node, lanes=lanes, o1=o1, jobs=len(jobs), gpu_jobs=sum(1 for j in jobs if j['gpus']),
                 cpu_jobs=sum(1 for j in jobs if not j['gpus']),
                 estimated_gpu_hours=round(sum(j['est'] * j['gpus'] for j in jobs) / 60, 2),
                 time_limit_envelope_gpu_hours=round(sum(j['limit'] * j['gpus'] for j in jobs) / 60, 2),
                 estimated_wall_hours_laned=round(sum(g['wall_minutes'] for g in lp) / 60, 2), plan=lp,
                 commands={j['name']: dict(cmds=j['cmds'], gpus=j['gpus'], cpus=j['cpus'], mem=j['mem'], limit=j['limit'],
                                           est=j['est'], after=j['after']) for j in jobs})
    (root / f'schedule_{stage}.json').write_text(json.dumps(sched, indent=1) + '\n')
    return sched


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True); ap.add_argument('--node', default='node08')
    ap.add_argument('--lanes', type=int, default=4); ap.add_argument('--o1', action='store_true')
    ap.add_argument('--root', help='render into this directory instead of jobs/ (tests)')
    ap.add_argument('--selection', help='l6b_eval test hook: JSON {interface: arm} instead of data/l6b_lr_selection.json')
    a = ap.parse_args(); assert 1 <= a.lanes <= 4
    selection = json.loads(a.selection) if a.selection else None
    if a.stage == 'all':
        stages = ['preflight', 'solve', 'fit_xavier', 'fit_lsq', 'eval', 'fallback_native_preflight', 'fallback_native',
                  'fallback_reference']
    elif a.stage == 'l6b_all':
        stages = [s for s in B_STAGES if s != 'l6b_eval' or selection or B.SELECTION.exists()]
    else:
        stages = [a.stage]
    for s in stages:
        sched = render(s, a.node, a.lanes, a.o1, a.root, selection)
        print(json.dumps({k: v for k, v in sched.items() if k not in ('plan', 'commands')}))


if __name__ == '__main__':
    main()
