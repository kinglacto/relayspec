#!/usr/bin/env python3
"""LongBench length check: render Slurm scripts and submit scripts. Launches nothing.

Two cells on the base Qwen3-4B target: native Qwen3-4B DFlash drafter and AR. Each: one bounded
4-prompt preflight, then one full pass over the 96 bucketed prompts (512-token cap).
Default: node09, one dependency lane (1 GPU), so it can run beside the fresh-cohort package's
three node08 lanes within the 4-GPU budget.   python3 make_jobs.py [--node node09] [--lanes 1]
"""
import argparse, json, shlex
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = 'experiments/longbench_check_20260925'
ARCHIVE = '/home/yashas.kotre/spec_decode/longbench_check_20260925.tar'
LOGS = '/home/yashas.kotre/spec_decode/longbench_logs'
# minutes: estimate (scheduling) / Slurm limit.  Estimates: ~16k output tokens per 96-prompt pass
# (24 gov_report summaries near the 512 cap + short QA answers), AR ~30 tok/s at 2-16K context,
# prefill <=16K tokens ~1-2 s each, plus ~4 min load/asset hashing/warmup.
EST = {'native': 12, 'ar': 22}
LIMIT = {'native': 60, 'ar': 90}
PF_EST, PF_LIMIT = 6, 30


def script(name, node, args, minutes):
    return f'''#!/bin/bash
#SBATCH --job-name=lb-{name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={node}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time={minutes}
#SBATCH --output={LOGS}/%x-%j.out
#SBATCH --error={LOGS}/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
flock /tmp/yashas.kotre/spec_decode/.lb-extract.lock tar -xf {ARCHIVE} -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM {minutes * 60 - 60} /home/yashas.kotre/opsd/.venv/bin/python {shlex.join(args)}
'''


def submit(lanes, stage):
    lines = ['#!/bin/bash', f'# Submit the {stage} stage (Turing login node). Optional AFTER=<jobid> dependency for each lane head.',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {LOGS}', f'OUT=submitted_{stage}.txt; : > "$OUT"']
    for i, lane in enumerate(lanes):
        lines.append(f'prev="${{AFTER:-}}"  # lane {i}')
        for tag in lane:
            lines.append('dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"')
            lines.append(f'prev=$(sbatch --parsable $dep jobs/{tag}.sbatch); echo "{tag} $prev" | tee -a "$OUT"')
    return '\n'.join(lines) + '\n'


ap = argparse.ArgumentParser(); ap.add_argument('--node', default='node09', choices=['node08', 'node09'])
ap.add_argument('--lanes', type=int, default=1, choices=[1, 2]); a = ap.parse_args()
jobs = HERE / 'jobs'; jobs.mkdir(exist_ok=True)
for old in jobs.glob('*.sbatch'): old.unlink()
plan = []
for m in ['native', 'ar']:
    pf = [f'{EXP}/longbench_eval.py', '--method', m, '--preflight']
    full = [f'{EXP}/longbench_eval.py', '--method', m]
    (jobs / f'{m}_pf.sbatch').write_text(script(f'{m}-pf', a.node, pf, PF_LIMIT))
    (jobs / f'{m}_p0.sbatch').write_text(script(f'{m}-p0', a.node, full, LIMIT[m]))
    plan.append(dict(tag=m, method=m, node=a.node, preflight=pf, full=full, est_minutes=EST[m], limit_minutes=LIMIT[m]))
tags = [p['tag'] for p in plan]
pf_lanes = [tags] if a.lanes == 1 else [[t] for t in tags]
full_lanes = [[f'{t}_p0' for t in tags]] if a.lanes == 1 else [[f'{t}_p0'] for t in tags]
pf_lanes = [[f'{t}_pf' for t in lane] for lane in pf_lanes]
for stage, lanes in (('preflight', pf_lanes), ('full', full_lanes)):
    p = HERE / f'submit_{stage}.sh'; p.write_text(submit(lanes, stage)); p.chmod(0o755)
gpu_min = 2 * PF_EST + sum(EST.values())
sched = dict(node=a.node, lanes=a.lanes, preflight=pf_lanes, full=full_lanes, estimated_gpu_hours=round(gpu_min / 60, 2),
             estimated_wall_hours_preflight=round((2 * PF_EST if a.lanes == 1 else PF_EST) / 60, 2),
             estimated_wall_hours_full=round((sum(EST.values()) if a.lanes == 1 else max(EST.values())) / 60, 2),
             slurm_limit_gpu_hours=round((2 * PF_LIMIT + sum(LIMIT.values())) / 60, 2))
(HERE / 'plan.json').write_text(json.dumps(plan, indent=1) + '\n')
(HERE / 'schedule.json').write_text(json.dumps(sched, indent=1) + '\n')
print(json.dumps(sched))
