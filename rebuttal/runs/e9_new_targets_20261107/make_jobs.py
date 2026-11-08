#!/usr/bin/env python3
"""Render Slurm scripts, lane schedules and submit scripts for ONE stage of the E9/L8 package (launches nothing).

  python3 make_jobs.py --stage <stage> [--node node08] [--lanes 4] [--optional] [--o1] [--headroom8b]

Stages (README section 7; each is submitted only after the previous gate passed and its policy flag was set):
  stage            login-node download script (jobs/stage/login_stage.sh, run by hand) + node copy job (CPU, 2 cores)
  s1_preflight     collector identity contract on 4b_math (CPU) + per target: bounded generate -> bounded capture
  a9               output-change check per target (1 GPU; needs the policy exception, README 2.6)
  s1               per target: generate -> capture (1 GPU each) -> bind (CPU, the paper's bind_selected.py)
  fit_preflight    2-update fits: per target x primary kind (+ optional kinds with --optional) + 2 identity fits on
                   L1's math manifest (maps_full, body_r128)
  eval_preflight   bounded evaluations: per target {native, mapped(maps_full preflight export)} + math identity native
  fit              512-update fits: 2 targets x 2 subsets x primary kinds (+ --optional) -> CPU export audit
  test             128-prompt evaluations: native 3 passes; maps_full 3 passes per checkpoint; body_r128 1 (+2 with --o1);
                   optional kinds 1 (paper / L1 placement convention)
  headroom_static  H_w for the 7 LoRA targets (CPU)
  headroom_pf      bounded base-target preflights (7; needs headroom_base_eval_authorized)
  headroom_base    base-target native evaluations, 128 prompts, 1 pass (7; tau is deterministic under greedy decoding)
Resources: as L1 / the historical jobs: collection/capture/evaluation 1 GPU, 8 CPUs (10 allocated), 64G; fits 2 GPUs,
16 CPUs (18 allocated), 128G, USR1@120; CPU-only jobs 2 CPUs, <= 16G (jobs above 2 cores are billed a GPU).
Minutes: estimates from measured costs (README section 6); limits about 2-3x the estimate. Collection and capture
resume from their own outputs (collect_missing.py skips existing rollouts, s1 capture skips existing feature files
only through a resubmission of the same released contract), so a TIMEOUT loses no work.
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_e9 import (PKG_REL, DOMAINS, SCOPE, SUBSETS, PRIMARY_KINDS, OPTIONAL_KINDS, TEST_PASSES, NATIVE_PASSES,  # noqa: E402
                       O1_BODY_PASSES, HEADROOM_TARGETS, NODE_ROOT, run_id)

BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/e9_code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs_e9'
PY = '/home/yashas.kotre/.venv/bin/python'
P = PKG_REL
L1_MANIFEST = 'rebuttal/runs/l1_lora_sweep_20261107/manifests/4b_math_subset43.json'
# (estimate minutes, limit minutes)
GEN = {'nacha': (300, 600), 'medical': (35, 120)}
CAP = {'nacha': (85, 240), 'medical': (15, 60)}
FIT = {'nacha': (11, 30), 'medical': (5, 20)}
EVAL_MIN = {('nacha', 'native'): (33, 90), ('nacha', 'mapped'): (24, 75), ('medical', 'native'): (5, 30), ('medical', 'mapped'): (5, 30)}
BASE_MIN = {'4b_math': (4, 30), '4b_kicad': (25, 90), '4b_nanocoder': (5, 30), '8b_math': (5, 30), '8b_codealpaca': (5, 30),
            '4b_nacha': (30, 90), '4b_medical': (5, 30)}


def sbatch(name, args, minutes, node, gpus, cpus, mem, signal=False, module=False, receipt=True, offline=True):
    lines = ['#!/bin/bash', f'#SBATCH --job-name=e9-{name}', '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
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
        lines.append(f'test -f {NODE_ROOT}/model_staging/e9_stage_receipt.json')
    lines.append('export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1' + (' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1' if offline else ''))
    cmd = [PY] + (['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2'] if module else []) + args
    lines.append(f'exec timeout --signal=TERM {max(60, minutes * 60 - 60)} {shlex.join(cmd)}')
    return '\n'.join(lines) + '\n'


def J(name, args, est, limit, gpus, cpus, mem, after=(), **kw):
    return dict(name=name, args=args, est=est, limit=limit, gpus=gpus, cpus=cpus, mem=mem, kw=kw, after=list(after))


def gpu1(name, args, est, limit, after=()):
    return J(name, args, est, limit, 1, 8, '64G', after)


def cpu(name, args, est, limit, mem='16G', after=(), **kw):
    return J(name, args, est, limit, 0, 2, mem, after, **kw)


def fit(d, kind, subset, preflight=False, identity=False):
    if identity:
        args = [f'{P}/e9_fit.py', '--identity-l1', '--manifest', L1_MANIFEST, '--size', '4b', '--kind', kind, '--preflight']
        return J(f'fitpf_identity_math_{kind}', args, 3, 20, 2, 16, '128G', signal=True, module=True)
    args = [f'{P}/e9_fit.py', '--manifest', f'{P}/s1/bind_root/manifests/{SCOPE[d]}_subset{subset}.json', '--size', '4b', '--kind', kind]
    est, lim = (3, 20) if preflight else FIT[d]
    if kind == 'mapsfull_body_r128' and not preflight:
        est, lim = round(est * 1.25), round(lim * 1.25)
    name = ('fitpf_' if preflight else 'fit_') + run_id(d, subset, kind)[3:]
    return J(name, args + (['--preflight'] if preflight else []), est, lim, 2, 16, '128G', signal=True, module=True)


def evaluation(d, method, p=0, checkpoint=None, run=None, preflight=False, base=False, size='4b'):
    args = [f'{P}/e9_eval.py'] + (['--base-target', '--size', size] if base else []) + \
           ['--domain', d, '--method', method, '--temperature', '0', '--timing-pass', str(p)]
    if checkpoint:
        args += ['--checkpoint', checkpoint]
    if preflight:
        args += ['--preflight']
    if base:
        key = f'{size}_{d}'
        est, lim = (2, 20) if preflight else BASE_MIN[key]
        return gpu1(('hrpf_' if preflight else 'hr_') + key, args, est, lim)
    if preflight:
        return gpu1(f'evpf_{d}_{method}', args, 2, 30)
    est, lim = EVAL_MIN[(d, method)]
    return gpu1(f'test_{run[3:] if run else d + "_native"}_p{p}', args, est, lim)


def ckpt(run, folder='fits'):
    return f'{P}/{folder}/{run}/export/model.safetensors'


def stage_jobs(stage, optional, o1, headroom8b):
    kinds = PRIMARY_KINDS + (OPTIONAL_KINDS if optional else [])
    h8 = ['--headroom8b'] if headroom8b else []
    jobs = []
    if stage == 'stage':
        jobs.append(J('stage_node', [f'{P}/stage_adapters.py', '--node', '--root', NODE_ROOT] + h8, 10, 60, 0, 2, '8G', receipt=False))
    elif stage == 's1_preflight':
        jobs.append(cpu('s1pf_identity_math', [f'{P}/e9_s1.py', '--scope', '4b_math', '--stage', 'generate', '--preflight', '--contract-only'], 10, 45))
        for d in DOMAINS:
            jobs.append(gpu1(f'genpf_{d}', [f'{P}/e9_s1.py', '--scope', SCOPE[d], '--stage', 'generate', '--preflight'], 6, 30))
            jobs.append(gpu1(f'cappf_{d}', [f'{P}/e9_s1.py', '--scope', SCOPE[d], '--stage', 'capture', '--preflight'], 5, 30, after=[f'genpf_{d}']))
    elif stage == 'a9':
        jobs = [gpu1(f'a9_{d}', [f'{P}/a9_check.py', '--domain', d], 6, 30) for d in DOMAINS]
    elif stage == 's1':
        for d in DOMAINS:
            jobs.append(gpu1(f'gen_{d}', [f'{P}/e9_s1.py', '--scope', SCOPE[d], '--stage', 'generate'], *GEN[d]))
            jobs.append(gpu1(f'cap_{d}', [f'{P}/e9_s1.py', '--scope', SCOPE[d], '--stage', 'capture'], *CAP[d], after=[f'gen_{d}']))
            jobs.append(cpu(f'bind_{d}', [f'{P}/e9_bind.py', '--scope', SCOPE[d]], 30, 120, after=[f'cap_{d}']))
    elif stage == 'fit_preflight':
        jobs = [fit(d, k, 43, preflight=True) for d in DOMAINS for k in kinds]
        jobs += [fit('math', k, 43, identity=True) for k in PRIMARY_KINDS]
    elif stage == 'eval_preflight':
        for d in DOMAINS:
            jobs.append(evaluation(d, 'native', preflight=True))
            jobs.append(evaluation(d, 'mapped', checkpoint=ckpt(run_id(d, 43, 'maps_full'), 'preflight'), preflight=True))
        jobs.append(gpu1('evpf_identity_math_native', [f'{P}/e9_eval.py', '--domain', 'math', '--method', 'native', '--temperature', '0',
                                                       '--timing-pass', '0', '--preflight'], 2, 30))
    elif stage == 'fit':
        jobs = [fit(d, k, s) for k in kinds for d in DOMAINS for s in SUBSETS]
        jobs.append(cpu('export_index', [f'{P}/export_index.py'], 40, 180, after=['__ALL_FITS__']))
    elif stage == 'test':
        for d in DOMAINS:
            jobs += [evaluation(d, 'native', p=p) for p in NATIVE_PASSES]
            for k in kinds:
                passes = TEST_PASSES[k] + (O1_BODY_PASSES if (o1 and k == 'body_r128') else [])
                for s in SUBSETS:
                    r = run_id(d, s, k)
                    jobs += [evaluation(d, 'mapped', p=p, checkpoint=ckpt(r), run=r) for p in passes]
    elif stage == 'headroom_static':
        jobs = [cpu('headroom_static', [f'{P}/headroom_static.py', '--root', NODE_ROOT], 30, 120)]
    elif stage in ('headroom_pf', 'headroom_base'):
        for key, (size, d) in HEADROOM_TARGETS.items():
            if size == '8b' and not headroom8b:
                continue
            jobs.append(evaluation(d, 'native', base=True, size=size, preflight=stage == 'headroom_pf'))
    else:
        raise SystemExit(stage)
    return jobs


def schedule(jobs, lanes):
    """Lanes bounding concurrent GPUs: 2-GPU jobs use lanes//2 lanes, 1-GPU jobs without dependencies `lanes` lanes;
    jobs with explicit dependencies and CPU jobs are chained by afterok (their GPUs are counted in the README plan)."""
    plan = []
    for group, n in (([j for j in jobs if j['gpus'] == 2], max(1, lanes // 2)), ([j for j in jobs if j['gpus'] == 1 and not j['after']], lanes)):
        out, load = [[] for _ in range(n)], [0.0] * n
        for j in sorted(group, key=lambda x: (-x['est'], x['name'])):
            i = load.index(min(load)); out[i].append(j['name']); load[i] += j['est']
        plan.append(dict(lanes=[x for x in out if x], wall_minutes=max(load) if group else 0.0, gpus_per_job=group[0]['gpus'] if group else 0))
    return plan


def submit(stage, jobs, plan):
    lines = ['#!/bin/bash', f'# Submit stage {stage} (Turing login node). Renders only; review the README gates first.',
             '# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {LOGS}', f'OUT=submitted_{stage}.txt; : > "$OUT"', 'declare -A ID']
    tails = []
    for group in plan:
        for i, lane in enumerate(group['lanes']):
            if group['gpus_per_job'] == 2:
                tails.append(lane[-1])
            lines.append(f'prev=""  # lane {i} ({group["gpus_per_job"]}-GPU jobs)')
            for k, name in enumerate(lane):
                lines.append('dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"' if k == 0 else 'dep="--dependency=afterany:$prev"')
                lines.append(f'prev=$(sbatch --parsable $dep {stage}/{name}.sbatch); ID[{name}]=$prev; echo "{name} $prev" | tee -a "$OUT"')
    done = set(n for g in plan for lane in g['lanes'] for n in lane)
    rest = [j for j in jobs if j['name'] not in done]
    while rest:
        progressed = False
        for j in list(rest):
            deps, kind = j['after'], 'afterok'
            if deps == ['__ALL_FITS__']:
                deps, kind = tails, 'afterany'      # a diverged fit must not block the export audit of the others
            if all(x in done for x in deps):
                if deps:
                    lines.append(f'dep="--dependency={kind}:' + ':'.join('${ID[%s]}' % x for x in deps) + '"')
                else:
                    lines.append('dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"')
                lines.append(f'id=$(sbatch --parsable $dep {stage}/{j["name"]}.sbatch); ID[{j["name"]}]=$id; echo "{j["name"]} $id" | tee -a "$OUT"')
                done.add(j['name']); rest.remove(j); progressed = True
        assert progressed, f'unresolvable dependencies {[j["name"] for j in rest]}'
    return '\n'.join(lines) + '\n'


LOGIN_SCRIPT = f'''#!/bin/bash
# E9 adapter download on the Turing LOGIN node (no Slurm). Run by hand after setting stage_login_authorized in the
# bundled execution_policy.json; nothing is written outside ~/spec_decode/rebuttal/e9_login and ~/spec_decode/rebuttal/e9_stage.
set -euo pipefail
mkdir -p ~/spec_decode/rebuttal/e9_login
tar -xf {BUNDLE} -C ~/spec_decode/rebuttal/e9_login
cd ~/spec_decode/rebuttal/e9_login
{PY} {P}/stage_adapters.py --login "$@"
'''


def render(stage, node, lanes, optional, o1, headroom8b):
    jobs = stage_jobs(stage, optional, o1, headroom8b)
    names = [j['name'] for j in jobs]
    assert len(names) == len(set(names)), 'duplicate job names'
    out = HERE / 'jobs' / stage
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('*.sbatch'):
        old.unlink()
    for j in jobs:
        assert j['gpus'] or (j['cpus'] <= 2 and int(j['mem'][:-1]) <= 16), 'CPU-only jobs must use <= 2 CPUs and <= 16G'
        assert j['gpus'] <= 2
        (out / f"{j['name']}.sbatch").write_text(sbatch(j['name'], j['args'], j['limit'], node, j['gpus'], j['cpus'], j['mem'], **j['kw']))
    if stage == 'stage':
        (out / 'login_stage.sh').write_text(LOGIN_SCRIPT); (out / 'login_stage.sh').chmod(0o755)
    plan = schedule(jobs, lanes)
    sub = HERE / 'jobs' / f'submit_{stage}.sh'
    sub.write_text(submit(stage, jobs, plan)); sub.chmod(0o755)
    sched = dict(stage=stage, node=node, lanes=lanes, optional=optional, o1=o1, headroom8b=headroom8b, jobs=len(jobs),
                 gpu_jobs=sum(1 for j in jobs if j['gpus']), cpu_jobs=sum(1 for j in jobs if not j['gpus']),
                 estimated_gpu_hours=round(sum(j['est'] * j['gpus'] for j in jobs) / 60, 2),
                 time_limit_envelope_gpu_hours=round(sum(j['limit'] * j['gpus'] for j in jobs) / 60, 2),
                 estimated_lane_wall_hours=round(sum(g['wall_minutes'] for g in plan) / 60, 2), plan=plan,
                 commands={j['name']: dict(args=j['args'], gpus=j['gpus'], cpus=j['cpus'], mem=j['mem'], limit=j['limit'], est=j['est'],
                                           after=j['after']) for j in jobs})
    (HERE / 'jobs' / f'schedule_{stage}.json').write_text(json.dumps(sched, indent=1) + '\n')
    return sched


STAGES = ['stage', 's1_preflight', 'a9', 's1', 'fit_preflight', 'eval_preflight', 'fit', 'test', 'headroom_static', 'headroom_pf', 'headroom_base']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True); ap.add_argument('--node', default='node08')
    ap.add_argument('--lanes', type=int, default=4); ap.add_argument('--optional', action='store_true'); ap.add_argument('--o1', action='store_true')
    ap.add_argument('--headroom8b', action='store_true')
    a = ap.parse_args(); assert 1 <= a.lanes <= 4
    for s in (STAGES if a.stage == 'all' else [a.stage]):
        sched = render(s, a.node, a.lanes, a.optional, a.o1, a.headroom8b)
        print(json.dumps({k: v for k, v in sched.items() if k not in ('plan', 'commands')}))


if __name__ == '__main__':
    main()
