#!/usr/bin/env python3
"""E2b: render Slurm scripts, dependency-lane submit scripts, plan.json and schedule.json. LAUNCHES NOTHING.

Stages (each needs its execution_policy.json flag, set by the operator only after the previous gate; README runbook):
  collection_preflight  gen_pf -> cap_pf -> audit (CPU 2) -> fetch (CPU 2)                         flag collection_preflight_authorized
  collection_full       gen_w1 -> gen_w2 (afterany) -> cap (afterok)                                flag collection_authorized
  fit_preflight         fit_pf (2 GPUs; builds the manifest first) -> audit (CPU 2) -> fetch       flag fit_preflight_authorized
  fit_full              fit (2 GPUs) -> receipt (CPU 2) -> fetch (CPU 2; backs the checkpoint up)  flag fit_authorized
  eval_preflight        8 bounded preflights (4 cohorts x native/mapped) in lanes -> fetch          flag evaluation_preflight_authorized
  eval_full             24 runs (8 cells x passes 0/1/2) in lanes -> fetch                         flag evaluation_authorized
Resources copied from the historical jobs: collection/fit/matched-harness evaluation 16 CPUs / 128G (jobs/ and
fit_eval_jobs/ of experiments/dflash_matched_domain_t2_t4_20260923; the fit uses 2 GPUs because the unchanged fitter
asserts WORLD_SIZE == 2); canonical-evaluator jobs 8 CPUs / 64G (experiments/p1_code_pairing_20260925/make_jobs.py).
CPU-only jobs: 2 CPUs, no GPU (so they are not billed a GPU). Concurrency: <= 4 GPUs; a 16-CPU request is allocated 18
CPUs, so at most 3 such jobs share node08 -> evaluation lane 3 carries canonical (8-CPU) jobs only.

  python3 make_jobs.py --node node08 [--lanes 4]
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PKG_REL = 'rebuttal/runs/e2b_t2_refit_20261107'
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'
NODE_PKG = f'{NODE_ROOT}/{PKG_REL}'
DEPLOY = '/home/yashas.kotre/spec_decode/rebuttal/e2b'                 # jobs/, submit_*.sh, bundle, supplement, fetch/
BUNDLE = f'{DEPLOY}/code_bundle.tar'
SUPPLEMENT = f'{DEPLOY}/e2b_supplement.tar'
FETCH = f'{DEPLOY}/fetch'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs'
PY = '/home/yashas.kotre/.venv/bin/python'   # moved from ~/opsd/.venv on 2026-10-06 (ENVIRONMENT.md)
RUN_ID = 'T2_subsetmatched_codealpaca_20260922_fivew'
MANIFEST = f'{PKG_REL}/manifests/T2_matched_codealpaca.json'
CHECKPOINT = f'{PKG_REL}/fits/{RUN_ID}/export/overrides.safetensors'

GPU16 = dict(gpus=1, cpus=16, mem='128G')      # historical collection + matched-harness evaluation jobs
FIT = dict(gpus=2, cpus=16, mem='128G')        # historical fit jobs
CANON = dict(gpus=1, cpus=8, mem='64G')        # historical canonical-evaluator jobs (P1)
CPU2 = dict(gpus=0, cpus=2, mem='32G')         # audits / receipts
FETCH2 = dict(gpus=0, cpus=2, mem='8G')

# Historical elapsed minutes (sacct, node08): T2 CodeAlpaca generate_pf 2.2, capture_pf 0.8, generate_w1 69.0, w2 0.7,
# capture 27.2, fit_pf 0.2, fit 6.9 (2 GPUs); matched mapped pass 5.3-5.5, native 4.8-4.9; canonical T2 LCB mapped 7.8-8.2;
# E2a fresh CodeAlpaca 5.0-7.0, fresh LCB 8.1 (T4) / 11.3 (T1); preflights 0.6-1.1.
EST = {'gen_pf': 2.2, 'cap_pf': 0.8, 'gen_w1': 69.0, 'gen_w2': 0.7, 'cap': 27.2, 'fit_pf': 1.0, 'fit': 6.9,
       ('codealpaca_fresh', 'mapped'): 5.5, ('codealpaca_fresh', 'native'): 5.0,
       ('codealpaca_original', 'mapped'): 5.4, ('codealpaca_original', 'native'): 4.9,
       ('code_fresh', 'mapped'): 9.0, ('code_fresh', 'native'): 9.0,
       ('code_original', 'mapped'): 8.0, ('code_original', 'native'): 8.0, 'eval_pf': 1.0}
COHORTS = ['codealpaca_fresh', 'codealpaca_original', 'code_fresh', 'code_original']
PASSES = [0, 1, 2]


def harness(cohort):
    return 'matched' if cohort.startswith('codealpaca') else 'canonical'


def eval_cmd(cohort, method, r, pre):
    if harness(cohort) == 'matched':
        a = [f'{PKG_REL}/e2b_eval_matched.py', '--cohort', cohort, '--method', method, '--timing-pass', str(r)]
    else:
        a = [f'{PKG_REL}/e2b_eval.py', '--cohort', cohort, '--pair', 'T2', '--task', 'code', '--method', method,
             '--temperature', '0', '--timing-pass', str(r)] + (['--checkpoint', CHECKPOINT] if method == 'mapped' else [])
    return a + (['--preflight'] if pre else [])


def header(tag, res, minutes, node, models=True):
    gres = f"#SBATCH --gres=gpu:{res['gpus']}\n" if res['gpus'] else ''
    return f'''#!/bin/bash
#SBATCH --job-name=e2b-{tag}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={node}
{gres}#SBATCH --cpus-per-task={res['cpus']}
#SBATCH --mem={res['mem']}
#SBATCH --time={minutes}
#SBATCH --output={LOGS}/%x-%j.out
#SBATCH --error={LOGS}/%x-%j.err
set -euo pipefail
cd {NODE_ROOT}
flock {NODE_ROOT}/.rebuttal-extract.lock tar -xf {BUNDLE} -C {NODE_ROOT}
flock {NODE_ROOT}/.rebuttal-extract.lock tar -xf {SUPPLEMENT} -C {NODE_ROOT}
sha256sum --quiet -c {PKG_REL}/required_files.sha256
''' + (f'test -f {NODE_ROOT}/model_staging/rebuttal_stage_receipt.json\n' if models else '') + f'''export E2B_BUNDLE_SHA256=$(sha256sum {BUNDLE} | cut -d' ' -f1) E2B_SUPPLEMENT_SHA256=$(sha256sum {SUPPLEMENT} | cut -d' ' -f1)
echo "E2B bundle $E2B_BUNDLE_SHA256 supplement $E2B_SUPPLEMENT_SHA256 node $(hostname) /tmp free $(df -BG --output=avail /tmp | tail -1)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
'''


def disk_guard(need_gb, marker):
    return (f'avail=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)\n'
            f'if ! ls -d {marker} >/dev/null 2>&1 && [ "$avail" -lt {need_gb} ]; then '
            f'echo "E2B_DISK_GUARD: ${{avail}}G free on /tmp, need {need_gb}G (features ~96G)"; exit 3; fi\n')


def py(args, minutes=None):
    body = f'{PY} {shlex.join(args)}'
    return f'exec timeout --signal=TERM {max(60, minutes * 60 - 60)} {body}\n' if minutes else f'exec {body}\n'


def jobs(node):
    J = {}  # tag -> (stage, script text, est minutes, res, kind)

    def add(stage, tag, res, minutes, body, est, kind='cpu', models=True):
        J[tag] = (stage, header(tag, res, minutes, node, models) + body, est, res, kind)

    col = f'{PKG_REL}/e2b_collect.py'
    add('collection_preflight', 'col_generate_pf', GPU16, 30, py([col, '--stage', 'generate', '--preflight'], 30), EST['gen_pf'], 'gpu')
    add('collection_preflight', 'col_capture_pf', GPU16, 30, py([col, '--stage', 'capture', '--preflight'], 30), EST['cap_pf'], 'gpu')
    add('collection_preflight', 'col_audit_pf', CPU2, 30, py([f'{PKG_REL}/e2b_audit_collection.py'], 30), 1)
    add('collection_preflight', 'col_fetch_pf', FETCH2, 30, py([f'{PKG_REL}/e2b_fetch.py', '--stage', 'collection_pf', '--dest', FETCH], 30), 1, models=False)
    feats = f'{NODE_PKG}/pair_collection/T2/codealpaca/*/features'
    add('collection_full', 'col_generate_w1', GPU16, 240, disk_guard(130, f'{NODE_PKG}/pair_collection/T2/codealpaca/*/rollouts') +
        py([col, '--stage', 'generate'], 240), EST['gen_w1'], 'gpu')
    add('collection_full', 'col_generate_w2', GPU16, 240, py([col, '--stage', 'generate'], 240), EST['gen_w2'], 'gpu')
    add('collection_full', 'col_capture', GPU16, 240, disk_guard(110, feats) + py([col, '--stage', 'capture'], 240), EST['cap'], 'gpu')
    fit = [PY, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2', f'{PKG_REL}/e2b_fit.py', '--manifest', MANIFEST]
    for stage, tag, mins, flag, extra in [('fit_preflight', 'fit_pf', 30, 'preflight', ['--preflight']), ('fit_full', 'fit', 120, 'full', [])]:
        add(stage, tag, FIT, mins, f'{PY} {PKG_REL}/e2b_build_manifest.py --for {flag}\nexec {shlex.join(fit + extra)}\n',
            EST['fit_pf' if extra else 'fit'], 'gpu2')
    add('fit_preflight', 'fit_audit_pf', CPU2, 30, py([f'{PKG_REL}/e2b_audit_fit.py'], 30), 2)
    add('fit_preflight', 'fit_fetch_pf', FETCH2, 30, py([f'{PKG_REL}/e2b_fetch.py', '--stage', 'fit_pf', '--dest', FETCH], 30), 1, models=False)
    add('fit_full', 'fit_receipt', CPU2, 30, py([f'{PKG_REL}/e2b_fit_receipt.py'], 30), 1, models=False)
    add('fit_full', 'fit_fetch_full', FETCH2, 30, py([f'{PKG_REL}/e2b_fetch.py', '--stage', 'fit_full', '--dest', FETCH], 30), 2, models=False)
    plan = []
    for cohort in COHORTS:
        for method in ('native', 'mapped'):
            h = harness(cohort); res = GPU16 if h == 'matched' else CANON
            pf_min, full_min = (45, 240) if h == 'matched' else (30, 60)
            tag = f'{cohort}_{method}'
            add('eval_preflight', f'{tag}_pf', res, pf_min, py(eval_cmd(cohort, method, 0, True), pf_min), EST['eval_pf'], h)
            for r in PASSES:
                add('eval_full', f'{tag}_p{r}', res, full_min, py(eval_cmd(cohort, method, r, False), full_min), EST[(cohort, method)], h)
            plan.append(dict(tag=tag, cohort=cohort, method=method, harness=h, passes=PASSES,
                             prompts='fresh' if cohort.endswith('fresh') else 'original',
                             preflight=eval_cmd(cohort, method, 0, True), commands={r: eval_cmd(cohort, method, r, False) for r in PASSES}))
    add('eval_preflight', 'eval_fetch_pf', FETCH2, 30, py([f'{PKG_REL}/e2b_fetch.py', '--stage', 'eval_pf', '--dest', FETCH], 30), 1, models=False)
    add('eval_full', 'eval_fetch_full', FETCH2, 30, py([f'{PKG_REL}/e2b_fetch.py', '--stage', 'eval_full', '--dest', FETCH], 30), 1, models=False)
    return J, plan


def lanes(items, n):
    """items: (tag, minutes, harness). Longest first; 'matched' (16-CPU) jobs only in lanes 0..n-2 when n == 4."""
    out, load = [[] for _ in range(n)], [0.0] * n
    allowed = lambda h: range(n - 1) if (h == 'matched' and n == 4) else range(n)
    for tag, m, h in sorted(items, key=lambda x: (x[2] != 'matched', -x[1], x[0])):
        i = min(allowed(h), key=lambda k: (load[k], k)); out[i].append(tag); load[i] += m
    return out, load


def chain_lines(chain):
    """chain: list of (tag, dependency type on the previous job or None)."""
    lines = []
    for j, (tag, dep) in enumerate(chain):
        if j == 0:
            lines.append('dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"')
        else:
            lines.append(f'dep="--dependency={dep}:$prev"')
        lines.append(f'prev=$(sbatch --parsable $dep jobs/{tag}.sbatch); echo "{tag} $prev" | tee -a "$OUT"')
    return lines


def submit(stage, body):
    return '\n'.join(['#!/bin/bash', f'# E2b: submit the {stage} stage (Turing login node, from {DEPLOY}). Launches only this stage.',
                      '# Precondition: the stage flag is true in the bundled execution_policy.json and the gate before it passed (README).',
                      '# AFTER=<jobid> makes the first job(s) wait for that job (afterok).',
                      'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {LOGS}', f'OUT=submitted_{stage}.txt; : > "$OUT"']
                     + body) + '\n'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--node', required=True); ap.add_argument('--lanes', type=int, default=4)
    a = ap.parse_args(); assert 1 <= a.lanes <= 4
    J, plan = jobs(a.node)
    out = HERE / 'jobs'; out.mkdir(exist_ok=True)
    for old in out.glob('*.sbatch'):
        if old.stem not in J:
            raise SystemExit(f'unexpected stale job file {old.name}; render into a clean jobs/ directory')
    for tag, (_, text, _, _, _) in J.items():
        (out / f'{tag}.sbatch').write_text(text)
    scripts = {
        'collection_preflight': chain_lines([('col_generate_pf', None), ('col_capture_pf', 'afterok'), ('col_audit_pf', 'afterok'), ('col_fetch_pf', 'afterany')]),
        'collection_full': chain_lines([('col_generate_w1', None), ('col_generate_w2', 'afterany'), ('col_capture', 'afterok')]),
        'fit_preflight': chain_lines([('fit_pf', None), ('fit_audit_pf', 'afterok'), ('fit_fetch_pf', 'afterany')]),
        'fit_full': chain_lines([('fit', None), ('fit_receipt', 'afterok'), ('fit_fetch_full', 'afterany')]),
    }
    sched = dict(node=a.node, lanes=a.lanes)
    for stage in ('eval_preflight', 'eval_full'):
        items = [(t, J[t][2], J[t][4]) for t in J if J[t][0] == stage and 'fetch' not in t]
        L, load = lanes(items, a.lanes)
        body = ['ALL=""']
        for i, lane in enumerate(L):
            body.append(f'prev=""  # lane {i}')
            for j, tag in enumerate(lane):
                body.append('dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"' if j == 0 else 'dep="--dependency=afterany:$prev"')
                body.append(f'prev=$(sbatch --parsable $dep jobs/{tag}.sbatch); echo "{tag} $prev" | tee -a "$OUT"; ALL="$ALL:$prev"')
        fetch = 'eval_fetch_pf' if stage == 'eval_preflight' else 'eval_fetch_full'
        body.append(f'prev=$(sbatch --parsable --dependency=afterany$ALL jobs/{fetch}.sbatch); echo "{fetch} $prev" | tee -a "$OUT"')
        scripts[stage] = body
        sched[stage] = dict(lanes=L, lane_minutes=[round(x, 1) for x in load], wall_minutes=round(max(load), 1))
    for stage, body in scripts.items():
        p = HERE / f'submit_{stage}.sh'; p.write_text(submit(stage, body)); p.chmod(0o755)
    gpu_min = {}
    for tag, (stage, _, est, res, _) in J.items():
        gpu_min[stage] = gpu_min.get(stage, 0) + est * res['gpus']
    sched['estimated_gpu_hours'] = {k: round(v / 60, 2) for k, v in gpu_min.items()}
    sched['estimated_gpu_hours_total'] = round(sum(gpu_min.values()) / 60, 2)
    sched['jobs'] = {stage: [t for t in J if J[t][0] == stage] for stage in dict.fromkeys(v[0] for v in J.values())}
    sched['gpu_jobs'] = sum(1 for v in J.values() if v[3]['gpus']); sched['cpu_jobs'] = sum(1 for v in J.values() if not v[3]['gpus'])
    (HERE / 'plan.json').write_text(json.dumps(plan, indent=1) + '\n')
    (HERE / 'schedule.json').write_text(json.dumps(sched, indent=1) + '\n')
    print(json.dumps({k: v for k, v in sched.items() if k not in ('jobs', 'eval_preflight', 'eval_full')}))
    print('eval_preflight wall', sched['eval_preflight']['wall_minutes'], 'min; eval_full wall', sched['eval_full']['wall_minutes'], 'min')


if __name__ == '__main__':
    main()
