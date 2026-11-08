#!/usr/bin/env python3
"""Render E4 Slurm scripts, lane-chained submit scripts and jobs/schedule.json. LAUNCHES NOTHING.

  python3 make_jobs.py [--node node09]   (default common_e4.NODE = node09, Amendment 1/2)

Every job calls e4_stage.py or e4_run.py; those refuse to run unless the stage flag in execution_policy.json is true and the
releases of the previous gate exist (README 8). Partner-specific commands are not in the sbatch files: e4_run.py takes them
from the approved binding, so the scripts can be rendered now and stay valid after G1.

Stages (submit only after the previous gate passed; A2-only stages are rendered but not used in case A1):
  stage              1 CPU job (2 CPUs, 16G): copy + hash the partner share on node08
  capture_preflight  A2: 3 bounded recaptures, 4 rows per split (1 GPU, 16 CPUs, 128G)   capture   A2: 3 recaptures (all commands of a task in one job)
  fit_preflight      SD2-FT+AUF x3 (2 GPUs) | OmniDraft+AUF x3 (1 GPU) [+ A2 RelaySpec x3 (2 GPUs)], seed 42, bounded
  eval_preflight     12 bounded evaluations (1 GPU)
  fit                9 SD2-FT+AUF (lane of 2 GPUs) + 9 OmniDraft+AUF (two lanes of 1 GPU)  -> <= 4 GPUs
  relayspec_refit    A2: 9 RelaySpec AUF refits in two lanes of 2 GPUs
  eval               36 single-pass evaluations in 4 lanes of 1 GPU, ordered by seed slot so that unadapted pass k runs
                     between the seed-SEEDS[k] checkpoints
  retime             O1 (optional): 18 own-loss Table 6 checkpoints re-timed
"""
import argparse
import hashlib
import json
import shlex
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import costs  # noqa: E402
from common_e4 import (BUNDLE, DEPLOY, LOCK, LOGS, NEW_ARMS, NODE, NODE_PKG, NODE_ROOT, OPTIONAL_O1, PKG, PKG_REL, RES,  # noqa: E402
                       SEEDS, TASKS, VENV_PY, write)

STAGE_ORDER = ['stage', 'capture_preflight', 'capture', 'fit_preflight', 'eval_preflight', 'fit', 'relayspec_refit', 'eval', 'retime']


def header(tag, res, minutes, node):
    gres = f"#SBATCH --gres=gpu:{res['gpus']}\n" if res['gpus'] else ''
    return f'''#!/bin/bash
#SBATCH --job-name=e4-{tag}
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
mkdir -p {NODE_ROOT}
cd {NODE_ROOT}
flock {LOCK} tar -xf {BUNDLE} -C {NODE_ROOT}
for i in 1 2 3 4 5; do   # hash check under the extraction lock, with retries (concurrent re-extraction briefly removes files)
  if flock {LOCK} sha256sum --quiet -c {PKG_REL}/package_sha256.txt; then break; fi
  [ "$i" = 5 ] && {{ echo "E4: package hash check failed"; exit 4; }}; sleep $((5 * i))
done
export E4_BUNDLE_SHA256=$(sha256sum {BUNDLE} | cut -d' ' -f1)
echo "E4 bundle $E4_BUNDLE_SHA256 node $(hostname) /tmp free $(df -BG --output=avail /tmp | tail -1)"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
'''


def run(stage, arm, task, key, pf, minutes):
    a = [f'{NODE_PKG}/e4_run.py', '--stage', stage, '--arm', arm, '--task', task, '--key', str(key),
         '--timeout-s', str(max(60, minutes * 60 - 90))] + (['--preflight'] if pf else [])
    return f'exec {VENV_PY} {shlex.join(a)}\n'


def jobs(node):
    e = costs.estimate()
    L, M = e['limits_min'], e['minutes_per_job']
    J = {}   # tag -> dict(stage, text, est, gpus, slot)

    def add(stage, tag, res, minutes, body, est, slot=0):
        J[tag] = dict(stage=stage, text=header(tag, res, minutes, node) + body, est=est, gpus=res['gpus'], limit=minutes, slot=slot,
                      res=res)
    add('stage', 'stage', RES['cpu2'], L['cpu'], f'exec {VENV_PY} {NODE_PKG}/e4_stage.py\n', 30)
    for d in TASKS:
        add('capture_preflight', f'cappf_{d}', RES['gpu16'], L['preflight'], run('capture', 'capture', d, 'all', True, L['preflight']), 4)
        add('capture', f'cap_{d}', RES['gpu16'], L['capture'][d], run('capture', 'capture', d, 'all', False, L['capture'][d]), M['capture'][d])
    fit_res = {'sd2ft_auf': RES['fit2'], 'omnidraft_auf': RES['fit1'], 'relayspec_auf': RES['fit2']}
    fit_kind = {'sd2ft_auf': 'fit_sd2ft', 'omnidraft_auf': 'fit_omnidraft', 'relayspec_auf': 'fit_relayspec'}
    eval_kind = {'sd2ft_auf': 'eval_sd2ft', 'omnidraft_auf': 'eval_omnidraft', 'relayspec_auf': 'eval_relayspec',
                 'unadapted': 'eval_unadapted', 'sd2ft_kl': 'eval_sd2ft', 'omnidraft_rkl': 'eval_omnidraft'}
    for arm in list(NEW_ARMS) + ['relayspec_auf']:
        for d in TASKS:
            add('fit_preflight', f'fitpf_{arm}_{d}', fit_res[arm], L['preflight'], run('fit', arm, d, 42, True, L['preflight']), 4)
            add('eval_preflight', f'evalpf_{arm}_{d}', RES['eval'], L['preflight'], run('eval', arm, d, 42, True, L['preflight']), 4)
            for s in SEEDS:
                k = fit_kind[arm]
                st_ = 'relayspec_refit' if arm == 'relayspec_auf' else 'fit'
                add(st_, f'fit_{arm}_{d}_s{s}', fit_res[arm], L[k][d], run('fit', arm, d, s, False, L[k][d]), M[k][d], slot=s)
                k = eval_kind[arm]
                add('eval', f'eval_{arm}_{d}_s{s}', RES['eval'], L[k][d], run('eval', arm, d, s, False, L[k][d]), M[k][d], slot=s)
    for d in TASKS:
        add('eval_preflight', f'evalpf_unadapted_{d}', RES['eval'], L['preflight'], run('eval', 'unadapted', d, 0, True, L['preflight']), 4)
        for p in (0, 1, 2):
            add('eval', f'eval_unadapted_{d}_p{p}', RES['eval'], L['eval_unadapted'][d],
                run('eval', 'unadapted', d, p, False, L['eval_unadapted'][d]), M['eval_unadapted'][d], slot=SEEDS[p])
    for arm in OPTIONAL_O1:
        for d in TASKS:
            for s in SEEDS:
                k = eval_kind[arm]
                add('retime', f'retime_{arm}_{d}_s{s}', RES['eval'], L[k][d], run('eval', arm, d, s, False, L[k][d]), M[k][d], slot=s)
    return J


def lane_plan(J, stage):
    tags = [t for t, j in J.items() if j['stage'] == stage]
    if stage == 'stage':
        return [tags]
    if stage in ('fit', 'fit_preflight'):
        two = sorted(t for t in tags if J[t]['gpus'] == 2)
        one = sorted(t for t in tags if J[t]['gpus'] == 1)
        lanes, load = [two, [], []], [0.0, 0.0]
        for t in sorted(one, key=lambda t: -J[t]['est']):
            i = 0 if load[0] <= load[1] else 1
            lanes[i + 1].append(t); load[i] += J[t]['est']
        if stage == 'fit_preflight':   # A2 RelaySpec preflights share the 2-GPU lane (they are not submitted in A1)
            lanes[0] = [t for t in two if 'relayspec' not in t] + [t for t in two if 'relayspec' in t]
        return lanes
    if stage == 'relayspec_refit':
        tags = sorted(tags, key=lambda t: -J[t]['est'])
        return [tags[0::2], tags[1::2]]
    if stage in ('capture_preflight', 'capture'):
        return [[t] for t in sorted(tags)]
    # evaluations: 4 lanes of 1 GPU, rounds by seed slot, longest first inside a round, least-loaded lane
    lanes, load = [[] for _ in range(4)], [0.0] * 4
    for slot in sorted({J[t]['slot'] for t in tags}):   # preflights: one round (slot 0)
        for t in sorted((t for t in tags if J[t]['slot'] == slot), key=lambda t: (-J[t]['est'], t)):
            i = min(range(4), key=lambda k: (load[k], k)); lanes[i].append(t); load[i] += J[t]['est']
    return lanes


def submit_script(stage, lanes):
    lines = ['#!/bin/bash', f'# E4: submit the {stage} stage from {DEPLOY}/jobs on the Turing login node. Launches only this stage.',
             '# Preconditions (README 8): the previous gate passed, the stage flag is true in the bundled execution_policy.json,',
             '# the bundle was rebuilt and uploaded after the last release. Check `squeue -u yashas.kotre` first (<= 4 GPUs in total).',
             '# Optional: SKIP_RELAYSPEC=1 (case A1: drop A2-only RelaySpec preflights).',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {LOGS}', f'OUT=submitted_{stage}.txt; : > "$OUT"']
    for i, lane in enumerate(lanes):
        lines.append(f'prev=""  # lane {i}')
        for t in lane:
            guard = 'if [ -z "${SKIP_RELAYSPEC:-}" ]; then ' if (stage == 'fit_preflight' and 'relayspec' in t) else ''
            end = '; fi' if guard else ''
            lines.append(guard + 'dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"; '
                         f'prev=$(sbatch --parsable $dep {stage}/{t}.sbatch); echo "{t} $prev" | tee -a "$OUT"' + end)
    return '\n'.join(lines) + '\n'


def package_hashes():
    files = sorted(p for p in PKG.glob('*.py')) + sorted(PKG.glob('binding/*.py')) + [PKG / 'binding/partner_binding.template.json']
    return ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {PKG_REL}/{p.relative_to(PKG)}\n' for p in files)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--node', default=NODE); a = ap.parse_args()
    J = jobs(a.node)
    out = PKG / 'jobs'
    sched = dict(node=a.node, rendered_only=True, stages={})
    for stage in STAGE_ORDER:
        (out / stage).mkdir(parents=True, exist_ok=True)
        for t, j in J.items():
            if j['stage'] == stage:
                (out / stage / f'{t}.sbatch').write_text(j['text'])
        lanes = lane_plan(J, stage)
        assert sum(len(l) for l in lanes) == sum(1 for j in J.values() if j['stage'] == stage)
        gpus_conc = sum(max((J[t]['gpus'] for t in l), default=0) for l in lanes)
        assert gpus_conc <= 4, (stage, gpus_conc)
        cpus_conc = sum(max((J[t]['res']['cpus'] for t in l), default=0) for l in lanes)
        (out / f'submit_{stage}.sh').write_text(submit_script(stage, lanes))
        sched['stages'][stage] = dict(
            jobs=sum(len(l) for l in lanes), lanes=lanes, max_concurrent_gpus=gpus_conc, max_concurrent_cpus=cpus_conc,
            est_wall_min=round(max(sum(J[t]['est'] for t in l) for l in lanes), 1),
            est_gpu_h=round(sum(J[t]['est'] * J[t]['gpus'] for l in lanes for t in l) / 60, 2),
            reservation_gpu_h=round(sum(J[t]['limit'] * J[t]['gpus'] for l in lanes for t in l) / 60, 2))
    write(out / 'schedule.json', sched)
    (PKG / 'package_sha256.txt').write_text(package_hashes())
    for s, v in sched['stages'].items():
        print(f"{s:18s} jobs {v['jobs']:3d}  lanes {len(v['lanes'])}  GPUs<= {v['max_concurrent_gpus']}  wall~{v['est_wall_min']:6.1f} min  "
              f"GPU-h~{v['est_gpu_h']:5.2f}  reserve {v['reservation_gpu_h']:5.2f}")
    print('RENDERED (nothing submitted)')


if __name__ == '__main__':
    main()
