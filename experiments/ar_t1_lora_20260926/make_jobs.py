#!/usr/bin/env python3
"""Render the Slurm scripts for the temperature-1 AR package (launches nothing).

Per cell: one bounded 8-prompt preflight (canonical --preflight, length-stratified prompts,
caps 1/16/64x5/2048) and one full 128-prompt timing pass 0, both through ar_eval.py.
node08, 1 GPU per job. The user limits this work to 2 GPUs in total together with the running
temperature-1 domain lanes, so jobs are chained into those lanes with afterany dependencies at
submission time (see README.md); no job here is submitted without a dependency.
"""
import json, shlex
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = 'experiments/ar_t1_lora_20260926'
ARCHIVE = '/home/yashas.kotre/spec_decode/ar_t1_lora_20260926.tar'
LOGS = '/home/yashas.kotre/spec_decode/art1_logs'
NODE = 'node08'
PF_MINUTES = 30


def script(name, args, minutes):
    return f'''#!/bin/bash
#SBATCH --job-name=art1-{name}
#SBATCH --account=priyesh.shukla
#SBATCH --partition=u22
#SBATCH --qos=high
#SBATCH --nodelist={NODE}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time={minutes}
#SBATCH --output={LOGS}/%x-%j.out
#SBATCH --error={LOGS}/%x-%j.err
set -euo pipefail
cd /tmp/yashas.kotre/spec_decode
# Unpack into a staging folder, then atomically rename changed files into place, so a job that is
# starting up never reads a half-extracted file (the 2026-09-26 00:28 t1d-T2 failure).
flock /tmp/yashas.kotre/spec_decode/.art1-extract.lock bash -c '
  S=$(mktemp -d /tmp/yashas.kotre/art1-stage.XXXXXX); tar -xf {ARCHIVE} -C "$S"
  (cd "$S" && find . -type f) | while read -r f; do
    cmp -s "$S/$f" "$f" || {{ mkdir -p "$(dirname "$f")"; cp "$S/$f" "$f.part.$$" && mv -f "$f.part.$$" "$f"; }}
  done'
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM {minutes * 60 - 60} /home/yashas.kotre/opsd/.venv/bin/python {shlex.join(args)}
'''


plan = json.loads((HERE / 'plan.json').read_text())
(HERE / 'jobs').mkdir(exist_ok=True)
for c in plan:
    base = [f'{EXP}/ar_eval.py', '--size', c['size'], '--domain', c['domain'], '--method', 'ar',
            '--temperature', '1', '--timing-pass', '0']
    (HERE / 'jobs' / f"{c['tag']}_pf.sbatch").write_text(script(c['tag'] + '-pf', base + ['--preflight'], PF_MINUTES))
    (HERE / 'jobs' / f"{c['tag']}_p0.sbatch").write_text(script(c['tag'] + '-p0', base, c['minutes']))
print('wrote', len(plan) * 2, 'job scripts')
