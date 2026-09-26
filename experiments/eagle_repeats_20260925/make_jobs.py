#!/usr/bin/env python3
"""Render Slurm scripts, dependency lanes and submission scripts for the EAGLE repeat fits.
Launches nothing. Mirrors e4_bridge_20260925/make_jobs.py and p1_code_pairing_20260925/make_jobs.py:
account priyesh.shukla, partition u22, qos high, 1-2 GPUs/job, jobs unpack the package archive
from shared home before running, bounded preflights first, total concurrent GPUs <= 4.

Waves (each submitted only after the previous wave's manual review):
  A  staging (CPU) -> capture gates (4 records each, 1 GPU)
  B  full captures (1 GPU) -> fit gates (2-update fit + cap-64 posterior-audited eval, 1 GPU)
  C  full fits (2 GPUs) -> 3 timing passes per fit (math/nanocoder 2 shards, kicad 4 shards; 1 GPU each)
GPU slots: node08 has two lanes (math, nanocoder), node09 two lanes (kicad); in wave C node08's two
slots move to node09 once node08's evaluations end (afterany), so node09 then runs four kicad lanes.
"""
import json, shlex
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / 'plan.json').read_text())
HOMEB = '/home/yashas.kotre/spec_decode'
ARCHIVE = f'{HOMEB}/eagle_repeats_20260925.tar'
RELEASES = f'{HOMEB}/eagle_repeats_20260925_releases.tar'
LOGS = f'{HOMEB}/eagle_repeats_logs'
JOBDIR = f'{HOMEB}/eagle_repeats_jobs'
NODE = dict(math='node08', nanocoder='node08', kicad='node09')
SHARDS = dict(math=2, nanocoder=2, kicad=4)
SEEDS = (43, 44)
# Time limits (minutes) and expected wall minutes (from the seed-42 run, +load/warmup overhead).
LIMIT = dict(stage=30, capgate=25, capture=dict(math=30, nanocoder=30, kicad=120), fitgate=30,
             fit=dict(math=30, nanocoder=30, kicad=60), eval=dict(math=30, nanocoder=30, kicad=60))
EST = dict(capgate=8, capture=dict(math=11, nanocoder=12, kicad=70), fitgate=12,
           fit=dict(math=6, nanocoder=7, kicad=25), eval=dict(math=4.5, nanocoder=5, kicad=21))


def script(name, node, gpus, minutes, cmd, release):
    gres = f'#SBATCH --gres=gpu:{gpus}\n' if gpus else ''
    rel = (f'flock /tmp/yashas.kotre/spec_decode/.eagle-repeats-extract.lock tar --skip-old-files -xf {RELEASES} '
           f'-C /tmp/yashas.kotre/spec_decode\n') if release else ''
    return f'''#!/bin/bash
#SBATCH --job-name=er-{name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={node}
{gres}#SBATCH --cpus-per-task=8
#SBATCH --mem={96 if gpus else 32}G
#SBATCH --time={minutes}
#SBATCH --output={LOGS}/%x-%j.out
#SBATCH --error={LOGS}/%x-%j.err
set -euo pipefail
mkdir -p /tmp/yashas.kotre/spec_decode
cd /tmp/yashas.kotre/spec_decode
# Never overwrite anything already on the node; then refuse stale or modified package files.
flock /tmp/yashas.kotre/spec_decode/.eagle-repeats-extract.lock tar --skip-old-files -xf {ARCHIVE} -C /tmp/yashas.kotre/spec_decode
sha256sum --quiet -c experiments/eagle_repeats_20260925/package_sha256.txt
{rel}exec timeout --signal=TERM {minutes * 60 - 60} bash experiments/eagle_repeats_20260925/worker.sh {shlex.join(cmd)}
'''


jobs = {}


def add(tag, node, gpus, minutes, est, cmd, release, wave):
    jobs[tag] = dict(tag=tag, node=node, gpus=gpus, minutes=minutes, est=est, cmd=cmd, release=release, wave=wave)
    (HERE / 'jobs' / f'{tag}.sbatch').write_text(script(tag, node, gpus, minutes, cmd, release))


(HERE / 'jobs').mkdir(exist_ok=True)
for node in ('node08', 'node09'):
    doms = [d for d in NODE if NODE[d] == node]
    # one CPU staging job per node, all its subsets sequentially (build_sources is resumable)
    cmds = ' && '.join(f'bash experiments/eagle_repeats_20260925/worker.sh stage {d} {s}' for d in doms for s in SEEDS)
    tag = f'stage_{node}'
    text = script(tag, node, 0, LIMIT['stage'], ['stage', doms[0], '43'], False)
    text = text.replace(f"bash experiments/eagle_repeats_20260925/worker.sh stage {doms[0]} 43", f"bash -c {shlex.quote(cmds)}")
    jobs[tag] = dict(tag=tag, node=node, gpus=0, minutes=LIMIT['stage'], est=10, cmd=cmds, release=False, wave='A')
    (HERE / 'jobs' / f'{tag}.sbatch').write_text(text)
for d in NODE:
    for s in SEEDS:
        n = NODE[d]
        add(f'capgate_{d}{s}', n, 1, LIMIT['capgate'], EST['capgate'], ['capgate', d, str(s)], False, 'A')
        add(f'capture_{d}{s}', n, 1, LIMIT['capture'][d], EST['capture'][d], ['capture', d, str(s)], True, 'B')
        add(f'fitgate_{d}{s}', n, 1, LIMIT['fitgate'], EST['fitgate'], ['fitgate', d, str(s)], False, 'B')
        add(f'fit_{d}{s}', n, 2, LIMIT['fit'][d], EST['fit'][d], ['fit', d, str(s)], True, 'C')
        for p in range(3):
            for w in range(SHARDS[d]):
                add(f'eval_{d}{s}_p{p}_w{w}', n, 1, LIMIT['eval'][d], EST['eval'][d],
                    ['eval', d, str(s), str(p), str(w), str(SHARDS[d])], True, 'C')

# ---- dependency lanes: list of (tag, [(kind, dep_tag), ...]) in submission order per wave ----
waves = {'A': [], 'B': [], 'C': []}


def chain(wave, tags, first_deps=()):
    prev = None
    for t in tags:
        deps = list(first_deps) if prev is None else [('afterok', prev)]
        waves[wave].append((t, deps)); prev = t
    return prev


for node, doms in (('node08', ('math', 'nanocoder')), ('node09', ('kicad',))):
    waves['A'].append((f'stage_{node}', []))
    for s in SEEDS:  # lane per seed
        chain('A', [f'capgate_{d}{s}' for d in doms], [('afterok', f'stage_{node}')])
    for s in SEEDS:
        chain('B', [f'capture_{d}{s}' for d in doms] + [f'fitgate_{d}{s}' for d in doms])

# Wave C. node08: four 2-GPU fits in one chain (both node08 slots), then two 1-GPU eval lanes.
tail_fit08 = chain('C', [f'fit_{d}{s}' for d in ('math', 'nanocoder') for s in SEEDS])
tail_fit09 = chain('C', [f'fit_kicad{s}' for s in SEEDS])
ev08 = [f'eval_{d}{s}_p{p}_w{w}' for p in range(3) for d in ('math', 'nanocoder') for s in SEEDS for w in range(2)]
ev09 = [f'eval_kicad{s}_p{p}_w{w}' for p in range(3) for s in SEEDS for w in range(4)]
lanes08 = [ev08[0::2], ev08[1::2]]
load08 = [sum(jobs[t]['est'] for t in lane) for lane in lanes08]
t_fit08 = sum(jobs[f'fit_{d}{s}']['est'] for d in ('math', 'nanocoder') for s in SEEDS)
t_fit09 = sum(jobs[f'fit_kicad{s}']['est'] for s in SEEDS)
tails08 = [chain('C', lane, [('afterok', tail_fit08)]) for lane in lanes08]
# node09 lanes 0,1 start after its fits; lanes 2,3 inherit node08's slots (afterany on node08 eval tails).
start = [t_fit09, t_fit09, t_fit08 + load08[0], t_fit08 + load08[1]]
lanes09 = [[] for _ in range(4)]
for t in ev09:
    i = min(range(4), key=lambda k: start[k]); lanes09[i].append(t); start[i] += jobs[t]['est']
chain('C', lanes09[0], [('afterok', tail_fit09)]); chain('C', lanes09[1], [('afterok', tail_fit09)])
chain('C', lanes09[2], [('afterok', tail_fit09), ('afterany', tails08[0])])
chain('C', lanes09[3], [('afterok', tail_fit09), ('afterany', tails08[1])])


def submit_script(wave):
    lines = ['#!/bin/bash', f'# Wave {wave}. Run on the Turing master from {JOBDIR} (copied from jobs/). Prints tag -> job id.',
             'set -euo pipefail', f'mkdir -p {LOGS}', f'cd {JOBDIR}', 'declare -A J']
    for t, deps in waves[wave]:
        dep = ','.join(f'{k}:${{J[{d}]}}' for k, d in deps if any(d == x for x, _ in waves[wave]))
        opt = f'--dependency={dep} ' if dep else ''
        lines.append(f'J[{t}]=$(sbatch --parsable {opt}{t}.sbatch | cut -d";" -f1); echo "{t} ${{J[{t}]}}"')
    return '\n'.join(lines) + '\n'


for w in waves:
    (HERE / f'submit_wave{w}.sh').write_text(submit_script(w))
gpuh = {w: sum(jobs[t]['gpus'] * jobs[t]['est'] for t, _ in waves[w]) / 60 for w in waves}
limit_gpuh = {w: sum(jobs[t]['gpus'] * jobs[t]['minutes'] for t, _ in waves[w]) / 60 for w in waves}
wall_c = max(max(start), t_fit08 + max(load08))
schedule = dict(waves={w: [dict(tag=t, deps=deps, node=jobs[t]['node'], gpus=jobs[t]['gpus'],
                                est_min=jobs[t]['est'], limit_min=jobs[t]['minutes']) for t, deps in waves[w]] for w in waves},
                expected_gpu_hours=gpuh, time_limit_gpu_hours=limit_gpuh, expected_wave_c_wall_minutes=wall_c,
                node09_lane_finish_minutes=start, node08_eval_lane_minutes=load08)
(HERE / 'schedule.json').write_text(json.dumps(schedule, indent=1) + '\n')
print(len(jobs), 'jobs;', {w: len(v) for w, v in waves.items()}, 'expected GPU-h', {k: round(v, 2) for k, v in gpuh.items()},
      'limit GPU-h', {k: round(v, 1) for k, v in limit_gpuh.items()}, 'wave C wall ~%.0f min' % wall_c)
