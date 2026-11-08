#!/usr/bin/env python3
"""E2a: render Slurm scripts, lane schedule and submit scripts (launches nothing).

Every fresh cell runs on the harness that produced the corresponding paper cell (README.md, amendment A1):
  same-dataset Chat/CodeAlpaca  -> original matched-domain harnesses via e2a_eval_matched.py
      T1: experiments/dflash_matched_domain_20260922/evaluate_matched.py (native: pass 0 only, as the harness enforces)
      T4 seed 20260922 + native: experiments/dflash_matched_domain_t2_t4_20260923/evaluate_matched.py
      T4 seeds 20260923/24: experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/evaluate_matched.py
  CodeAlpaca->LiveCodeBench, NuminaMath->MATH/GSM8K -> canonical experiments/paper_expansion_20260919/evaluate.py
      via e2a_eval.py (as experiments/p1_code_pairing_20260925 and the paper)
Mapped: one timing pass per checkpoint. Native: passes 0/1/2 where the harness allows (T1 matched: pass 0).
Each cell has one bounded 8-prompt preflight. One node; dependency lanes bound concurrent GPUs to --lanes (<= 4).

  python3 make_jobs.py --node node08 [--lanes 4]
"""
import argparse, json, shlex
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = 'rebuttal/runs/e2a_fresh_transfer_20261106'
BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs'
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'
PY = '/home/yashas.kotre/.venv/bin/python'  # relocated from opsd/.venv on 2026-10-06 (ENVIRONMENT.md)
B = '/home/yashas.kotre/rebuttal_backup_20261006/node09/spec_decode/experiments'
SEEDS = (20260922, 20260923, 20260924)


def ckpt(pair, fam, label):
    if fam == 'numina':
        return f'{B}/paper_expansion_20260919/fits/T4_subset{label}_fivew/export/overrides.safetensors'
    if pair == 'T1':
        return f'{B}/paper_expansion_20260919/fits/T1_subsetmatched_{fam}_{label}_fivew/export/overrides.safetensors'
    pkg = 'dflash_matched_domain_t2_t4_20260923' if label == 20260922 else 'dflash_matched_domain_seed_extension_t2_t4_20260924'
    return f'{B}/{pkg}/fits/T4_subsetmatched_{fam}_{label}_fivew/export/overrides.safetensors'


def canonical(pair, cohort, method, path, r, pre):
    a = [f'{PKG}/e2a_eval.py', '--cohort', cohort, '--pair', pair, '--task', cohort, '--method', method,
         '--temperature', '0', '--timing-pass', str(r)]
    return a + (['--checkpoint', path] if method == 'mapped' else []) + (['--preflight'] if pre else [])


def matched(pair, domain, method, seed, r, pre):
    if pair == 'T1':
        a = [f'{PKG}/e2a_eval_matched.py', '--harness', 't1', '--domain', domain, '--method', method]
        a += ['--checkpoint-seed', str(seed)] if method == 'mapped' else []
    elif method == 'mapped' and seed != 20260922:
        a = [f'{PKG}/e2a_eval_matched.py', '--harness', 'seedext', '--pair', pair, '--domain', domain, '--method', method,
             '--selection-seed', str(seed)]
    else:
        a = [f'{PKG}/e2a_eval_matched.py', '--harness', 't2t4', '--pair', pair, '--domain', domain, '--method', method]
    return a + ['--timing-pass', str(r)] + (['--preflight'] if pre else [])


def cells():
    out = []
    for pair in ('T1', 'T4'):
        for domain in ('codealpaca', 'chat'):  # same-dataset: matched harness
            for s in SEEDS:
                out.append(dict(pair=pair, cohort=domain, fit_family=domain, harness='matched', method='mapped', label=str(s),
                                checkpoint=ckpt(pair, domain, s), passes=[0],
                                cmd=lambda r, pre, pair=pair, d=domain, s=s: matched(pair, d, 'mapped', s, r, pre)))
            out.append(dict(pair=pair, cohort=domain, fit_family=domain, harness='matched', method='native', label=None, checkpoint=None,
                            passes=[0] if pair == 'T1' else [0, 1, 2],
                            cmd=lambda r, pre, pair=pair, d=domain: matched(pair, d, 'native', None, r, pre)))
        for s in SEEDS:  # CodeAlpaca fit -> LiveCodeBench: canonical evaluator
            p = ckpt(pair, 'codealpaca', s)
            out.append(dict(pair=pair, cohort='code', fit_family='codealpaca', harness='canonical', method='mapped', label=str(s),
                            checkpoint=p, passes=[0], cmd=lambda r, pre, pair=pair, p=p: canonical(pair, 'code', 'mapped', p, r, pre)))
        out.append(dict(pair=pair, cohort='code', fit_family='codealpaca', harness='canonical', method='native', label=None,
                        checkpoint=None, passes=[0, 1, 2], cmd=lambda r, pre, pair=pair: canonical(pair, 'code', 'native', None, r, pre)))
    for cohort in ('math', 'gsm'):  # NuminaMath fits (T4 subsets 43/44) -> canonical evaluator
        for s in (43, 44):
            p = ckpt('T4', 'numina', s)
            out.append(dict(pair='T4', cohort=cohort, fit_family='numina', harness='canonical', method='mapped', label=f'subset{s}',
                            checkpoint=p, passes=[0], cmd=lambda r, pre, c=cohort, p=p: canonical('T4', c, 'mapped', p, r, pre)))
        out.append(dict(pair='T4', cohort=cohort, fit_family='numina', harness='canonical', method='native', label=None,
                        checkpoint=None, passes=[0, 1, 2], cmd=lambda r, pre, c=cohort: canonical('T4', c, 'native', None, r, pre)))
    return out


EST = {'math': 15, 'gsm': 12, 'code': 28, 'chat': 28, 'codealpaca': 15}
PF_EST, PF_LIMIT = 7, 30


def est(pair, cohort):
    return round(EST[cohort] * (1.3 if pair == 'T4' else 1.0))


# CPU/memory per harness exactly as the paper's evaluation jobs: matched-domain harness jobs
# (experiments/dflash_matched_domain_*/jobs) 16 CPUs / 128G; canonical evaluator jobs (p1_code_pairing) 8 CPUs / 64G.
RES = {'matched': (16, '128G'), 'canonical': (8, '64G')}


def script(name, args, minutes, node, harness):
    cpus, mem = RES[harness]
    return f'''#!/bin/bash
#SBATCH --job-name=e2a-{name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={node}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={minutes}
#SBATCH --output={LOGS}/%x-%j.out
#SBATCH --error={LOGS}/%x-%j.err
set -euo pipefail
cd {NODE_ROOT}
flock {NODE_ROOT}/.rebuttal-extract.lock tar -xf {BUNDLE} -C {NODE_ROOT}
test -f {NODE_ROOT}/model_staging/rebuttal_stage_receipt.json
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM {minutes * 60 - 60} {PY} {shlex.join(args)}
'''


def lanes(items, n):
    out, load = [[] for _ in range(n)], [0] * n
    for tag, m in sorted(items, key=lambda x: (-x[1], x[0])):
        i = load.index(min(load)); out[i].append(tag); load[i] += m
    return out, load


def submit_script(schedule, stage):
    lines = ['#!/bin/bash', f'# Submit the {stage} stage in dependency lanes (Turing login node).',
             '# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {LOGS}', f'OUT=submitted_{stage}.txt; : > "$OUT"']
    for i, lane in enumerate(schedule):
        lines.append(f'prev=""  # lane {i}')
        for j, tag in enumerate(lane):
            first = 'dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"'
            lines.append(first if j == 0 else 'dep="--dependency=afterany:$prev"')
            lines.append(f'prev=$(sbatch --parsable $dep jobs/{tag}.sbatch); echo "{tag} $prev" | tee -a "$OUT"')
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--node', required=True); ap.add_argument('--lanes', type=int, default=4)
    a = ap.parse_args(); assert 1 <= a.lanes <= 4
    jobs = HERE / 'jobs'; jobs.mkdir(exist_ok=True)
    for old in jobs.glob('*.sbatch'): old.unlink()
    plan, pf, full = [], [], []
    for c in cells():
        tag = f"{c['pair']}_{c['cohort']}_{c['method']}" + (f"_{c['label']}" if c['label'] else '')
        (jobs / f'{tag}_pf.sbatch').write_text(script(f'{tag}-pf', c['cmd'](0, True), PF_LIMIT, a.node, c['harness']))
        pf.append((f'{tag}_pf', PF_EST))
        m = est(c['pair'], c['cohort'])
        for r in c['passes']:
            (jobs / f'{tag}_p{r}.sbatch').write_text(script(f'{tag}-p{r}', c['cmd'](r, False), max(45, 2 * m), a.node, c['harness']))
            full.append((f'{tag}_p{r}', m))
        plan.append({k: v for k, v in c.items() if k != 'cmd'} | dict(tag=tag, commands={r: c['cmd'](r, False) for r in c['passes']},
                                                                       preflight=c['cmd'](0, True)))
    pf_l, pf_load = lanes(pf, a.lanes); full_l, full_load = lanes(full, a.lanes)
    sched = dict(node=a.node, lanes=a.lanes, preflight=pf_l, full=full_l, preflight_jobs=len(pf), full_jobs=len(full),
                 mapped_runs=sum(len(p['passes']) for p in plan if p['method'] == 'mapped'),
                 native_runs=sum(len(p['passes']) for p in plan if p['method'] == 'native'),
                 estimated_gpu_hours=round((sum(m for _, m in pf) + sum(m for _, m in full)) / 60, 2),
                 estimated_wall_hours=round((max(pf_load) + max(full_load)) / 60, 2))
    (HERE / 'plan.json').write_text(json.dumps(plan, indent=1) + '\n')
    (HERE / 'schedule.json').write_text(json.dumps(sched, indent=1) + '\n')
    for stage, s in (('preflight', pf_l), ('full', full_l)):
        p = HERE / f'submit_{stage}.sh'; p.write_text(submit_script(s, stage)); p.chmod(0o755)
    print(json.dumps({k: v for k, v in sched.items() if k not in ('preflight', 'full')}))


if __name__ == '__main__':
    main()
