#!/usr/bin/env python3
"""Render Slurm scripts, lane plans and submit scripts for one L9 stage (renders only; submits nothing).

  python3 -B make_jobs.py --stage {bind_dry,preflight,bind_main,gate,micro,full,o1,o2,all} [--lanes 3] [--node node08]
                          [--python rebuttal|paper]

Stages (README section 6):
  bind_dry   CPU  l9_bind.py --bankset dry (paper Sep-12 exports)                                       G1
  preflight  GPU  dry-run gates: mapped c4, body c4 (paper harness, paper exports) + micro --preflight    G2
  bind_main  CPU  l9_bind.py --bankset main (L1 subset-44 final fits at the selected LR)                 G3a
  gate       GPU  integration gates on the main banks: mapped/body c1 + c32 (mixing check), KiCad
                  equivalence (body vs merged export, mapped vs merged export; c1), body permuted c32     G3b
  micro      GPU  l9_micro.py --bankset main                                                            G4
  full       GPU  14 full cells: mapped c1..c32, body c1..c32, native c4..c32 (paper full tag)          G5
  o1         CPU+GPU body_r16 bind (+gate c1/c32) and 5 full cells (optional, flag o1_body_r16_authorized)
  o2         GPU  native c1 full cell (optional, pre-registered drift rule, flag o2_native_c1_authorized)
Resources: serving/micro jobs 1 GPU, 8 CPUs, 48G (the paper's serving allocation); CPU jobs 2 CPUs/16G. Every job
extracts the bundle under the shared lock and runs node_check.py under the lock (retries). Time limits ~2.5x the
expected minutes (README section 7), from the paper's recorded job durations.
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l9 as C  # noqa: E402

P = C.REL
# Paper client-sweep full-job durations (minutes, Slurm elapsed incl. startup and the bounded cold pass;
# setup/status.json jobs 33122-33148): mapped c1 44.8, c4 15.5, c8 9.7, c16 7.3, c32 6.5; native c1 78.3, c4 26.5,
# c8 16.3, c16 17.4, c32 10.4. Body (drafter LoRA) is assumed 1.3x mapped (README 7). +1 min extraction/node check.
FULL_EST = {'mapped': {1: 45.8, 4: 16.5, 8: 10.7, 16: 8.3, 32: 7.5},
            'native': {1: 79.3, 4: 27.5, 8: 17.3, 16: 18.4, 32: 11.4},
            'body': {1: 59.2, 4: 21.2, 8: 13.6, 16: 10.5, 32: 9.5}}
FULL_EST['body_r16'] = FULL_EST['body']
GATE_EST, GATE_LIMIT, PREFLIGHT_EST, PREFLIGHT_LIMIT = 3.5, 20, 8.0, 30


def limit(est):
    return int(5 * -(-2.5 * est // 5))


def J(name, args, est, lim, gpus, role, bankset=None, after=()):
    cpus, mem = (8, '48G') if gpus else (2, '16G')
    return dict(name=name, args=args, est=est, limit=lim, gpus=gpus, cpus=cpus, mem=mem, role=role, bankset=bankset, after=list(after))


def cell(arm, tag, clients, bankset, est, lim, extra=()):
    tagname = f"{arm}_{tag}_c{clients}" + ('_' + '_'.join(e.strip('-').replace('requests_', '') for e in extra if e != 'kicad_gate')
                                          if extra else '')
    if 'kicad_gate' in extra:
        tagname = f'{arm}_{tag}_c{clients}_kicad'
    return J(tagname, [f'{P}/l9_serve.py', '--arm', arm, '--tag', tag, '--clients', str(clients), '--bankset', bankset, *extra],
             est, lim, 1, 'serve', bankset)


def stage_jobs(stage):
    jobs = []
    if stage == 'bind_dry':
        jobs.append(J('bind_dry', [f'{P}/l9_bind.py', '--bankset', 'dry'], 15, 60, 0, 'bind', 'dry'))
    elif stage == 'preflight':
        for arm in ('mapped', 'body'):
            jobs.append(cell(arm, 'gate', 4, 'dry', PREFLIGHT_EST, PREFLIGHT_LIMIT))
        jobs.append(J('micro_dry_preflight', [f'{P}/l9_micro.py', '--bankset', 'dry', '--preflight'], 5, 20, 1, 'micro', 'dry'))
    elif stage == 'bind_main':
        jobs.append(J('bind_main', [f'{P}/l9_bind.py', '--bankset', 'main'], 10, 60, 0, 'bind', 'main'))
    elif stage == 'gate':
        for arm in ('mapped', 'body'):
            for c in (1, 32):
                jobs.append(cell(arm, 'gate', c, 'main', GATE_EST, GATE_LIMIT))
        for arm in ('body', 'pooled_body', 'mapped', 'pooled_maps'):
            jobs.append(cell(arm, 'gate', 1, 'main', GATE_EST, GATE_LIMIT, ('--requests', 'kicad_gate')))
        jobs.append(J('body_gate_c32_permuted', [f'{P}/l9_serve.py', '--arm', 'body', '--tag', 'gate', '--clients', '32',
                                                 '--bankset', 'main', '--permuted'], GATE_EST, GATE_LIMIT, 1, 'serve', 'main'))
    elif stage == 'micro':
        jobs.append(J('micro_main', [f'{P}/l9_micro.py', '--bankset', 'main'], 15, 40, 1, 'micro', 'main'))
    elif stage == 'full':
        for arm in ('mapped', 'body', 'native'):
            for c in C.ARMS[arm]['clients']:
                jobs.append(cell(arm, 'full', c, 'main', FULL_EST[arm][c], limit(FULL_EST[arm][c])))
    elif stage == 'o1':
        jobs.append(J('bind_main_o1', [f'{P}/l9_bind.py', '--bankset', 'main', '--o1'], 12, 60, 0, 'bind', 'main'))
        for c in (1, 32):
            jobs.append(dict(cell('body_r16', 'gate', c, 'main', GATE_EST, GATE_LIMIT), after=['bind_main_o1']))
        for c in C.CLIENTS:
            jobs.append(dict(cell('body_r16', 'full', c, 'main', FULL_EST['body_r16'][c], limit(FULL_EST['body_r16'][c])),
                             after=['body_r16_gate_c1', 'body_r16_gate_c32']))
    elif stage == 'o2':
        jobs.append(cell('native', 'full', 1, 'main', FULL_EST['native'][1], limit(FULL_EST['native'][1])))
    else:
        raise SystemExit(stage)
    return jobs


def sbatch(j, node, py):
    lines = ['#!/bin/bash', f"#SBATCH --job-name=l9-{j['name']}", '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
             '#SBATCH --qos=high', f'#SBATCH --nodelist={node}']
    if j['gpus']:
        lines.append(f"#SBATCH --gres=gpu:{j['gpus']}")
    lines += [f"#SBATCH --cpus-per-task={j['cpus']}", f"#SBATCH --mem={j['mem']}", f"#SBATCH --time={j['limit']}",
              f'#SBATCH --output={C.LOGS}/%x-%j.out', f'#SBATCH --error={C.LOGS}/%x-%j.err',
              'set -euo pipefail', f'cd {C.NODE_ROOT}', f'flock {C.LOCK} tar -xf {C.BUNDLE} -C {C.NODE_ROOT}',
              f'test -f {C.NODE_ROOT}/model_staging/rebuttal_stage_receipt.json',
              f'export L9_BUNDLE_SHA256=$(sha256sum {C.BUNDLE} | cut -c1-64)',
              'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false',
              'unset SD_WARMUP_ALL_PREFILLS SD_STOP_ON_COLD SD_VERIFIER_AUDIT SD_POOLED_EXPORT SD_BODY_BANK']
    if not j['gpus']:
        lines.append('export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2')
    check = [py, f'{P}/node_check.py', '--role', j['role']] + (['--bankset', j['bankset']] if j['bankset'] else [])
    lines.append(f'flock {C.LOCK} {shlex.join(check)}')
    budget = max(60, j['limit'] * 60 - 90)
    lines.append(f"exec timeout --signal=TERM {budget} {shlex.join([py] + j['args'])}")
    return '\n'.join(lines) + '\n'


def plan(jobs, lanes):
    """Lane chains for 1-GPU jobs (round robin over the job order, which interleaves arms per client count) and the
    CPU jobs; returns (lanes, wall estimate)."""
    gpu = [j for j in jobs if j['gpus'] and not j['after']]
    chains, load = [[] for _ in range(lanes)], [0.0] * lanes
    for j in sorted(gpu, key=lambda x: (-x['est'], x['name'])):
        i = load.index(min(load)); chains[i].append(j['name']); load[i] += j['est']
    return [c for c in chains if c], max(load) if gpu else 0.0


def submit_script(tag, jobs, lanes):
    lines = ['#!/bin/bash', f'# Submit L9 {tag} from the Turing login node. Renders only; check the README gate first.',
             '# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {C.LOGS}', f'OUT=submitted_{tag}.txt; : > "$OUT"', 'declare -A ID']
    done = set()
    for i, lane in enumerate(lanes):
        lines.append(f'prev=""  # lane {i}')
        for k, name in enumerate(lane):
            lines.append('dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"' if k == 0 else 'dep="--dependency=afterany:$prev"')
            lines.append(f'prev=$(sbatch --parsable $dep {tag}/{name}.sbatch); ID[{name}]=$prev; echo "{name} $prev" | tee -a "$OUT"')
            done.add(name)
    rest = [j for j in jobs if j['name'] not in done]
    while rest:
        progressed = False
        for j in list(rest):
            if all(d in done for d in j['after']):
                dep = (' --dependency=afterok:' + ':'.join('${ID[%s]}' % d for d in j['after'])) if j['after'] else ''
                lines.append(f'id=$(sbatch --parsable{dep} {tag}/{j["name"]}.sbatch); ID[{j["name"]}]=$id; echo "{j["name"]} $id" | tee -a "$OUT"')
                done.add(j['name']); rest.remove(j); progressed = True
        assert progressed, [j['name'] for j in rest]
    return '\n'.join(lines) + '\n'


def render(stage, node, lanes, py):
    jobs = stage_jobs(stage)
    names = [j['name'] for j in jobs]
    assert len(names) == len(set(names)), names
    out = HERE / 'jobs' / stage
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('*.sbatch'):
        old.unlink()
    for j in jobs:
        assert j['gpus'] <= 1 and (j['gpus'] or (j['cpus'] <= 2 and j['mem'] == '16G'))
        (out / f"{j['name']}.sbatch").write_text(sbatch(j, node, py))
    chains, wall = plan(jobs, lanes)
    sub = HERE / 'jobs' / f'submit_{stage}.sh'
    sub.write_text(submit_script(stage, jobs, chains)); sub.chmod(0o755)
    sched = dict(stage=stage, node=node, lanes=chains, python=py, jobs=len(jobs), gpu_jobs=sum(1 for j in jobs if j['gpus']),
                 cpu_jobs=sum(1 for j in jobs if not j['gpus']), estimated_gpu_hours=round(sum(j['est'] * j['gpus'] for j in jobs) / 60, 2),
                 time_limit_envelope_gpu_hours=round(sum(j['limit'] * j['gpus'] for j in jobs) / 60, 2),
                 wall_minutes_estimate=round(wall, 1), job_table=[{k: j[k] for k in ('name', 'est', 'limit', 'gpus', 'cpus', 'mem', 'after')} for j in jobs])
    (HERE / 'jobs' / f'schedule_{stage}.json').write_text(json.dumps(sched, indent=1) + '\n')
    return sched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['bind_dry', 'preflight', 'bind_main', 'gate', 'micro', 'full', 'o1', 'o2', 'all'])
    ap.add_argument('--node', default='node08')
    ap.add_argument('--lanes', type=int, default=3)
    ap.add_argument('--python', choices=['rebuttal', 'paper'], default='rebuttal')
    a = ap.parse_args()
    assert 1 <= a.lanes <= 4
    py = C.PY_REBUTTAL if a.python == 'rebuttal' else C.PY_PAPER
    stages = ['bind_dry', 'preflight', 'bind_main', 'gate', 'micro', 'full', 'o1', 'o2'] if a.stage == 'all' else [a.stage]
    total = 0.0
    for s in stages:
        sched = render(s, a.node, a.lanes, py)
        total += sched['estimated_gpu_hours'] if s not in ('o1', 'o2') else 0
        print(f"{s:10s} jobs={sched['jobs']:3d} est={sched['estimated_gpu_hours']:5.2f} GPU-h  limits={sched['time_limit_envelope_gpu_hours']:6.2f}"
              f"  wall~{sched['wall_minutes_estimate']} min")
    if a.stage == 'all':
        print(f'core total (without o1/o2): {total:.2f} GPU-h')


if __name__ == '__main__':
    main()
