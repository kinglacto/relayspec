#!/usr/bin/env python3
"""Render Slurm scripts, lane schedules and submit scripts for ONE stage (launches nothing; no sbatch call is made).

  python3 -B l1b_jobs.py --stage <stage> [--node node08] [--lanes 4]
  python3 -B l1b_jobs.py --estimate            GPU-hour estimate of every stage (jobs/estimate.json; renders nothing)

Stages (README section 6; each is submitted only after the previous gate passed and the user set its policy flag):
  pca               1 GPU: widened PCA (pca.py, top-768), L1's S1 subset-43 features                       [G1]
  fit_preflight     18 two-update fits at LR 1e-3, subset 43: 5 L1b kinds x 3 targets + maps_full identity x 3 [G2]
  eval_preflight    6 bounded test evaluations: native + mapped (mapsdelta_r180 preflight export) per target  [G2]
  sweep             60 fits: 5 kinds x 4 LRs x 3 targets, subset 43 (+3 CPU export audits)                  [G3]
  dev               60 dev evaluations (L1's 64-prompt dev split, 1 pass)                                    [G4]
  final_fit         15 subset-44 fits at the selected LR (+3 CPU export audits; needs selection.json)        [G5]
  test              30 mapped (2 subsets x 15, 1 pass) + 9 native (3 passes x 3 targets)                     [G6]
  ref_eval          7 default-LR readout test evaluations (L1 subset-43 fits at LR 1e-4)        [any time after G2]
  s2_fit_preflight  13 two-update stage-2 fits at LR 1e-3 (N = 2,048 per kind/target + math r180 N = 16)   [G7]
  s2_fit            39 stage-2 fits at the bound LRs (+3 CPU export audits; needs validation/s2_binding.json) [G8]
  s2_eval           39 stage-2 test evaluations, 1 pass (needs validation/s2_plan.json)                     [G9]
Resources copy L1 (stage 1) and L4 (stage 2) jobs: fits 2 GPUs, 16 CPUs (18 allocated), 128G, USR1@120; evaluations
1 GPU, 8 CPUs, 64G; CPU-only jobs 2 CPUs, 16G. Time limits as pre-registered (README 7): stage-1 fits 25 min, dev KiCad
45 / others 15, test KiCad 50 / others 20; stage-2 (L4's) fits 15, evaluations KiCad 60 / others 20; preflights 10;
PCA 15. Every job extracts the bundle and runs l1b_node_check.py under the extraction lock with retries.
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1b import (PKG_REL, L1_REL, NODE_ROOT, LOCK, DOMAINS, LRS, PREFLIGHT_LR, SWEEP_SUBSET, FINAL_SUBSET, S1_KINDS,  # noqa: E402
                        IDENTITY_KIND, TEST_PASSES, NATIVE_TEST_PASSES, REF_CELLS, S2_CELLS, S2_PREFLIGHTS, run_id, s2_run,
                        l1_manifest_rel, l45_manifest_rel, read)

BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/l1b_code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs_l1b'
PY = '/home/yashas.kotre/.venv/bin/python'
P = PKG_REL
# expected wall minutes per job = sacct means of the same job types (L1, L4 on node08, 2026-11-07), rounded up
FIT_MIN = {'math': 3.3, 'nanocoder': 3.3, 'kicad': 5.6}                       # L1 fits: 3.1 / 3.2 / 5.5
S2_FIT_MIN = {'math': {16: 0.45, 128: 0.55, 512: 0.8, 2048: 1.8}, 'nanocoder': {16: 0.45, 128: 0.55, 512: 0.8, 2048: 1.85},
              'kicad': {16: 0.5, 128: 0.65, 512: 1.15, 2048: 3.15}}           # L4 fits: 0.34-0.37 / 0.43-0.53 / 0.68-1.02 / 1.70-3.02
DEV_MIN = {'math': 1.3, 'nanocoder': 2.4, 'kicad': 9.0}                       # L1 dev mapped: 1.2 / 2.3 / 8.6 (max 12.6)
TEST_MIN = {'math': 2.5, 'nanocoder': 3.7, 'kicad': 14.5}                     # L1 test mapped: 2.4 / 3.6 / 14.1
NATIVE_MIN = {'math': 3.0, 'nanocoder': 3.8, 'kicad': 30.5}                   # L1 test native: 2.9 / 3.7 / 30.1
REF_MIN = {'math': 2.5, 'nanocoder': 3.7, 'kicad': 16.0}                      # untuned (1e-4) drafters decode slower on KiCad
S2_EVAL_MIN = {'math': 3.8, 'nanocoder': 4.4, 'kicad': {16: 40.0, 128: 28.0, 512: 22.0, 2048: 18.0}}   # L4: KiCad 29.5-48 / 26.7-28.6 / 20.1
LIMIT = dict(pca=15, fitpf=10, evpf=10, fit=25, s2_fit=15, dev_kicad=45, dev=15, test_kicad=50, test=20, s2_eval_kicad=60, s2_eval=20,
             export_sweep=60, export_final=30, export_s2=30)


def sbatch(name, args, minutes, node, gpus, cpus, mem, role, checkpoint=None, signal=False, module=False):
    lines = ['#!/bin/bash', f'#SBATCH --job-name=l1b-{name}', '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
             '#SBATCH --qos=high', f'#SBATCH --nodelist={node}']
    if gpus:
        lines.append(f'#SBATCH --gres=gpu:{gpus}')
    lines += [f'#SBATCH --cpus-per-task={cpus}', f'#SBATCH --mem={mem}', f'#SBATCH --time={minutes}',
              f'#SBATCH --output={LOGS}/%x-%j.out', f'#SBATCH --error={LOGS}/%x-%j.err']
    if signal:
        lines.append('#SBATCH --signal=B:USR1@120')
    check = [PY, f'{P}/l1b_node_check.py', '--role', role] + (['--checkpoint', checkpoint] if checkpoint else [])
    lines += ['set -euo pipefail', f'cd {NODE_ROOT}',
              f'flock {LOCK} tar -xf {BUNDLE} -C {NODE_ROOT}',
              f'test -f {NODE_ROOT}/model_staging/rebuttal_stage_receipt.json',
              f'test -f {NODE_ROOT}/model_staging/l1_stage_receipt.json',
              'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1',
              'for i in 1 2 3 4 5; do   # prerequisite/hash check under the extraction lock; lock released between attempts',
              f'  if flock {LOCK} {shlex.join(check)}; then break; fi',
              '  [ "$i" = 5 ] && { echo "L1b: node check failed"; exit 4; }; sleep $((5 * i))',
              'done']
    cmd = [PY] + (['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2'] if module else []) + args
    lines.append(f'exec timeout --signal=TERM {max(60, minutes * 60 - 60)} {shlex.join(cmd)}')
    return '\n'.join(lines) + '\n'


def J(name, args, est, limit, gpus, cpus, mem, role, **kw):
    return dict(name=name, args=args, est=est, limit=limit, gpus=gpus, cpus=cpus, mem=mem, role=role,
                checkpoint=kw.pop('checkpoint', None), after=kw.pop('after', []), kw=kw)


def fit(d, kind, lr, subset=SWEEP_SUBSET, n=None, preflight=False):
    manifest = l1_manifest_rel(d, subset) if n is None else l45_manifest_rel(d, n)
    args = [f'{P}/l1b_fit.py', '--lr', lr, '--manifest', manifest, '--size', '4b', '--kind', kind] + (['--preflight'] if preflight else [])
    rid = run_id(d, subset, kind, lr) if n is None else s2_run(d, kind, lr, n)
    role = 'fit1' if n is None else 'fit2'
    if preflight:
        return J(('fitpf_' if n is None else 's2fitpf_') + rid[3:], args, 0.5, LIMIT['fitpf'], 2, 16, '128G', role, signal=True, module=True)
    est, lim = (FIT_MIN[d], LIMIT['fit']) if n is None else (S2_FIT_MIN[d][n], LIMIT['s2_fit'])
    return J('fit_' + rid[3:], args, est, lim, 2, 16, '128G', role, signal=True, module=True)


def evaluation(name, split, d, method, est, limit, checkpoint=None, p=0, preflight=False):
    args = [f'{P}/l1b_eval.py', '--split', split, '--domain', d, '--method', method, '--temperature', '0', '--timing-pass', str(p)]
    if checkpoint:
        args += ['--checkpoint', checkpoint]
    if split == 'dev':
        args += ['--workers', '2', '--worker', '0']
    if preflight:
        args += ['--preflight']
    return J(name, args, est, limit, 1, 8, '64G', 'eval', checkpoint=checkpoint)


def export_audit(stage, subset, d, est, limit):
    return J(f'exportidx_{stage}_s{subset}_{d}', [f'{P}/l1b_export_index.py', '--stage', stage, '--subset', str(subset), '--domain', d],
             est, limit, 0, 2, '16G', 'export', after=['__ALL_FITS__'])


def ckpt(rid, folder='fits', pkg=P):
    return f'{pkg}/{folder}/{rid}/export/model.safetensors'


def need(name):
    f = HERE / name
    if not f.exists():
        raise SystemExit(f'{name} missing: run the gate that writes it first (README section 6)')
    return read(f)


def stage_jobs(stage, chosen=None, s2_lr=None, s2_plan=None):
    """chosen/s2_lr/s2_plan override the files (used by --estimate with the pre-registered job counts)."""
    jobs = []
    if stage == 'pca':
        jobs.append(J('pca', [f'{P}/l1b_pca.py'], 1.0, LIMIT['pca'], 1, 8, '64G', 'pca'))
    elif stage == 'fit_preflight':
        jobs = [fit(d, k, PREFLIGHT_LR, preflight=True) for d in DOMAINS for k in S1_KINDS + [IDENTITY_KIND]]
    elif stage == 'eval_preflight':
        for d in DOMAINS:
            pf = ckpt(run_id(d, SWEEP_SUBSET, 'mapsdelta_r180', PREFLIGHT_LR), 'preflight')
            jobs.append(evaluation(f'evpf_test_{d}_native', 'test', d, 'native', 0.8, LIMIT['evpf'], preflight=True))
            jobs.append(evaluation(f'evpf_test_{d}_mapped', 'test', d, 'mapped', 0.8, LIMIT['evpf'], checkpoint=pf, preflight=True))
    elif stage == 'sweep':
        jobs = [fit(d, k, lr) for k in S1_KINDS for lr in LRS for d in DOMAINS]
        jobs += [export_audit('s1', SWEEP_SUBSET, d, 10, LIMIT['export_sweep']) for d in DOMAINS]
    elif stage == 'dev':
        for d in DOMAINS:
            for k in S1_KINDS:
                for lr in LRS:
                    r = run_id(d, SWEEP_SUBSET, k, lr)
                    jobs.append(evaluation(f'dev_{r[3:]}_p0', 'dev', d, 'mapped', DEV_MIN[d], LIMIT['dev_kicad' if d == 'kicad' else 'dev'],
                                           checkpoint=ckpt(r)))
    elif stage == 'final_fit':
        chosen = chosen or need('selection.json')['chosen']
        jobs = [fit(d, k, chosen[k][d], FINAL_SUBSET) for k in S1_KINDS for d in DOMAINS if chosen[k][d]]
        jobs += [export_audit('s1', FINAL_SUBSET, d, 5, LIMIT['export_final']) for d in DOMAINS]
    elif stage == 'test':
        chosen = chosen or need('selection.json')['chosen']
        for d in DOMAINS:
            lim = LIMIT['test_kicad' if d == 'kicad' else 'test']
            for p in NATIVE_TEST_PASSES:
                jobs.append(evaluation(f'test_{d}_native_p{p}', 'test', d, 'native', NATIVE_MIN[d], lim, p=p))
            for k in S1_KINDS:
                if not chosen[k][d]:
                    continue
                for s in (SWEEP_SUBSET, FINAL_SUBSET):
                    r = run_id(d, s, k, chosen[k][d])
                    for p in TEST_PASSES:
                        jobs.append(evaluation(f'test_{r[3:]}_p{p}', 'test', d, 'mapped', TEST_MIN[d], lim, checkpoint=ckpt(r), p=p))
    elif stage == 'ref_eval':
        for d, k in REF_CELLS:
            r = run_id(d, SWEEP_SUBSET, k, '1e-4')
            jobs.append(evaluation(f'ref_{r[3:]}_p0', 'test', d, 'mapped', REF_MIN[d], LIMIT['test_kicad' if d == 'kicad' else 'test'],
                                   checkpoint=ckpt(r, pkg=L1_REL)))
    elif stage == 's2_fit_preflight':
        jobs = [fit(d, k, PREFLIGHT_LR, n=n, preflight=True) for d, k, n in S2_PREFLIGHTS]
    elif stage == 's2_fit':
        lr = s2_lr or need('validation/s2_binding.json')['lr']
        jobs = [fit(d, k, lr[k][d], n=n) for d, k, n in S2_CELLS if lr[k][d]]
        jobs += [export_audit('s2', SWEEP_SUBSET, d, 6, LIMIT['export_s2']) for d in DOMAINS]
    elif stage == 's2_eval':
        plan = s2_plan or need('validation/s2_plan.json')
        for rid, e in sorted(plan.items()):
            if 'keys' not in e:
                continue
            d, n = rid.split('_')[1], int(rid.rsplit('_n', 1)[1])
            est = S2_EVAL_MIN['kicad'][n] if d == 'kicad' else S2_EVAL_MIN[d]
            jobs.append(evaluation(f's2eval_{rid[3:]}_p0', 'test', d, 'mapped', est, LIMIT['s2_eval_kicad' if d == 'kicad' else 's2_eval'],
                                   checkpoint=ckpt(rid)))
    else:
        raise SystemExit(f'unknown stage {stage}')
    return jobs


STAGES = ['pca', 'fit_preflight', 'eval_preflight', 'sweep', 'dev', 'final_fit', 'test', 'ref_eval', 's2_fit_preflight', 's2_fit', 's2_eval']


def schedule(jobs, lanes):
    """Lane plan bounding concurrent GPUs: 2-GPU fits use lanes//2 lanes, 1-GPU jobs `lanes` lanes (longest first).
    CPU export audits are chained after every fit lane (afterany: a diverged fit must not block the audit)."""
    plan = []
    fits = [j for j in jobs if j['gpus'] == 2]
    ones = [j for j in jobs if j['gpus'] == 1]
    assert not (fits and ones), 'a stage holds either 2-GPU or 1-GPU jobs'
    for group, n in ((fits, max(1, lanes // 2)), (ones, lanes)):
        if not group:
            continue
        out, load = [[] for _ in range(n)], [0.0] * n
        for j in sorted(group, key=lambda x: (-x['est'], x['name'])):
            i = load.index(min(load)); out[i].append(j['name']); load[i] += j['est']
        plan.append(dict(lanes=[l for l in out if l], wall_minutes=round(max(load), 1), gpus_per_job=group[0]['gpus']))
    return plan


def submit(stage, jobs, plan):
    lines = ['#!/bin/bash', f'# Submit stage {stage} (Turing login node). Renders only; review the README gates first.',
             '# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), so that L1b and other packages',
             '# never hold more than 4 GPUs together. Check `squeue -u yashas.kotre` first.',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {LOGS}', f'OUT=submitted_{stage}.txt; : > "$OUT"', 'declare -A ID']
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
        dep = ' --dependency=afterany:' + ':'.join('${ID[%s]}' % t for t in tails)
        lines.append(f'id=$(sbatch --parsable{dep} {stage}/{j["name"]}.sbatch); ID[{j["name"]}]=$id; echo "{j["name"]} $id" | tee -a "$OUT"')
    return '\n'.join(lines) + '\n'


def summary(stage, jobs, plan, lanes):
    return dict(stage=stage, jobs=len(jobs), gpu_jobs=sum(1 for j in jobs if j['gpus']), cpu_jobs=sum(1 for j in jobs if not j['gpus']),
                estimated_gpu_hours=round(sum(j['est'] * j['gpus'] for j in jobs) / 60, 2),
                time_limit_envelope_gpu_hours=round(sum(j['limit'] * j['gpus'] for j in jobs) / 60, 2),
                estimated_wall_hours=round(sum(g['wall_minutes'] for g in plan) / 60, 2), max_concurrent_gpus=lanes)


def render(stage, node, lanes):
    jobs = stage_jobs(stage)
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
    sched = dict(summary(stage, jobs, plan, lanes), node=node, lanes=lanes, plan=plan,
                 commands={j['name']: dict(args=j['args'], gpus=j['gpus'], cpus=j['cpus'], mem=j['mem'], limit=j['limit'],
                                           est=j['est'], after=j['after']) for j in jobs})
    (HERE / 'jobs' / f'schedule_{stage}.json').write_text(json.dumps(sched, indent=1) + '\n')
    return sched


def estimate(lanes=4):
    """Every stage with the pre-registered job counts (selection-dependent stages use one LR per cell, which is what
    the selection yields); writes jobs/estimate.json. Stage 1 = pca..test, readout = ref_eval, stage 2 = s2_*."""
    any_lr = {k: {d: PREFLIGHT_LR for d in DOMAINS} for k in S1_KINDS + ['body_r16', 'body_r64']}
    s2_plan = {s2_run(d, k, PREFLIGHT_LR, n): dict(keys=['x']) for d, k, n in S2_CELLS}
    rows = {}
    for s in STAGES:
        jobs = stage_jobs(s, chosen=any_lr, s2_lr=any_lr, s2_plan=s2_plan)
        rows[s] = summary(s, jobs, schedule(jobs, lanes), lanes)
    groups = {'stage 1': STAGES[:7], 'default-LR readout': ['ref_eval'], 'stage 2': STAGES[8:]}
    tot = {g: dict(gpu_hours=round(sum(rows[s]['estimated_gpu_hours'] for s in ss), 2),
                   envelope=round(sum(rows[s]['time_limit_envelope_gpu_hours'] for s in ss), 2),
                   wall_hours=round(sum(rows[s]['estimated_wall_hours'] for s in ss), 2)) for g, ss in groups.items()}
    tot['total'] = dict(gpu_hours=round(sum(v['gpu_hours'] for v in tot.values()), 2), envelope=round(sum(v['envelope'] for v in tot.values()), 2),
                        wall_hours=round(sum(v['wall_hours'] for v in tot.values()), 2))
    res = dict(stages=rows, totals=tot, units=dict(FIT_MIN=FIT_MIN, S2_FIT_MIN=S2_FIT_MIN, DEV_MIN=DEV_MIN, TEST_MIN=TEST_MIN,
                                                   NATIVE_MIN=NATIVE_MIN, REF_MIN=REF_MIN, S2_EVAL_MIN=S2_EVAL_MIN, LIMIT=LIMIT))
    (HERE / 'jobs').mkdir(exist_ok=True)
    (HERE / 'jobs/estimate.json').write_text(json.dumps(res, indent=1) + '\n')
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage'); ap.add_argument('--node', default='node08')
    ap.add_argument('--lanes', type=int, default=4); ap.add_argument('--estimate', action='store_true')
    a = ap.parse_args(); assert 1 <= a.lanes <= 4
    if a.estimate:
        r = estimate(a.lanes)
        for s, v in r['stages'].items():
            print(f"{s:<17} jobs {v['jobs']:>3}  GPU-h {v['estimated_gpu_hours']:>6}  envelope {v['time_limit_envelope_gpu_hours']:>6}  wall {v['estimated_wall_hours']} h")
        print(json.dumps(r['totals']))
        return
    stages = ['pca', 'fit_preflight', 'eval_preflight', 'sweep', 'dev', 'ref_eval', 's2_fit_preflight'] if a.stage == 'renderable' else [a.stage]
    for s in stages:
        sched = render(s, a.node, a.lanes)
        print(json.dumps({k: v for k, v in sched.items() if k not in ('plan', 'commands')}))


if __name__ == '__main__':
    main()
