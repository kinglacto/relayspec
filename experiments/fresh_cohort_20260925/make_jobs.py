#!/usr/bin/env python3
"""Fresh T1 confirmation cohort: render Slurm scripts, lane schedule and submit scripts. Launches nothing.

Cells (per workload math/chat): T1 mapped x {original, subset43, subset44} NuminaMath fits, native
(Qwen3-8B DFlash drafter) and AR.  Every cell: one bounded 8-prompt preflight (canonical
--preflight: caps 1/16/64x5/2048 on length-stratified prompts) and three timing passes 0/1/2 over
all 128 prompts, all through fresh_eval.py (= unchanged canonical evaluator, eval file swapped).
node08 only; 1 GPU per job; dependency lanes bound the concurrent GPUs to --lanes (default 4).

  python3 make_jobs.py [--lanes 4] [--ar-passes 3]
"""
import argparse, json, shlex
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = 'experiments/fresh_cohort_20260925'
ARCHIVE = '/home/yashas.kotre/spec_decode/fresh_cohort_20260925.tar'
LOGS = '/home/yashas.kotre/spec_decode/fresh_logs'
NODE = 'node08'
FITS = {
    'original': 'experiments/dflash_phase2_20260913/runs/T1_mse25_n16384_e3_lr0.001/export/overrides.safetensors',
    'subset43': 'experiments/paper_expansion_20260919/fits/T1_subset43_fivew/export/overrides.safetensors',
    'subset44': 'experiments/paper_expansion_20260919/fits/T1_subset44_fivew/export/overrides.safetensors',
}
# node08 sha256 of the three exports (read-only check, 2026-09-25)
FIT_SHA = {
    'original': '0a910656d5ca125531873b85cf3a2fdd5f15b484a1e481f40409e0e526a8f005',
    'subset43': '3565bc6a2e84f506eb2c87d311b4b554ad0ea15051b02336bee673bbf87e424f',
    'subset44': 'd244ce647d1d91b1f7257d2f31858144356e78fdf139d87c85d60570b75f9d7a',
}
# Minutes per full 128-prompt pass incl. load/asset hashing/warmup (from completed T1 cohorts:
# DFlash math 7-10 min, chat 17-23 min of timed generation; AR 37.8 / 35.1 tok/s over ~90k tokens).
EST = {('math', 'dflash'): 15, ('chat', 'dflash'): 28, ('math', 'ar'): 47, ('chat', 'ar'): 50}
LIMIT = {('math', 'dflash'): 45, ('chat', 'dflash'): 60, ('math', 'ar'): 100, ('chat', 'ar'): 100}
PF_EST, PF_LIMIT = 6, 30


def command(task, method, fit, r, pre=False):
    args = [f'{EXP}/fresh_eval.py', '--pair', 'T1', '--task', task, '--method', method,
            '--temperature', '0', '--timing-pass', str(r)]
    if method == 'mapped': args += ['--checkpoint', FITS[fit]]
    return args + (['--preflight'] if pre else [])


def script(name, args, minutes):
    return f'''#!/bin/bash
#SBATCH --job-name=fc-{name}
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
flock /tmp/yashas.kotre/spec_decode/.fc-extract.lock tar -xf {ARCHIVE} -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM {minutes * 60 - 60} /home/yashas.kotre/opsd/.venv/bin/python {shlex.join(args)}
'''


def lanes(items, n):
    """Greedy longest-first assignment of (tag, minutes) to n dependency lanes."""
    out, load = [[] for _ in range(n)], [0] * n
    for tag, m in sorted(items, key=lambda x: (-x[1], x[0])):
        i = load.index(min(load)); out[i].append(tag); load[i] += m
    return out, load


def submit_script(schedule, stage):
    lines = ['#!/bin/bash', f'# Submit the {stage} stage in dependency lanes (run on the Turing login node).',
             '# Optional: AFTER=<jobid> makes the first job of every lane wait for that job.',
             'set -euo pipefail', f'cd "$(dirname "$0")"', f'mkdir -p {LOGS}',
             f'OUT=submitted_{stage}.txt; : > "$OUT"']
    for i, lane in enumerate(schedule):
        lines.append(f'prev="${{AFTER:-}}"  # lane {i}')
        for tag in lane:
            lines.append(f'dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"')
            lines.append(f'prev=$(sbatch --parsable $dep jobs/{tag}.sbatch); echo "{tag} $prev" | tee -a "$OUT"')
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', type=int, default=4)
    ap.add_argument('--ar-passes', type=int, choices=[1, 3], default=3)
    a = ap.parse_args()
    assert 1 <= a.lanes <= 4
    selection = json.loads((HERE / 'cohort_selection.json').read_text())
    for task in ('math', 'chat'):
        rows = json.loads((HERE.parents[1] / selection[task]).read_text()); assert len(rows) == 128
    cells = []
    for task in ('math', 'chat'):
        for fit in FITS: cells.append(dict(task=task, method='mapped', fit=fit))
        cells.append(dict(task=task, method='native', fit=None))
        cells.append(dict(task=task, method='ar', fit=None))
    jobs = HERE / 'jobs'; jobs.mkdir(exist_ok=True)
    for old in jobs.glob('*.sbatch'): old.unlink()
    plan, pf_items, full_items = [], [], []
    for c in cells:
        tag = f"{c['task']}_{c['method']}" + (f"_{c['fit']}" if c['fit'] else '')
        kind = 'ar' if c['method'] == 'ar' else 'dflash'
        passes = list(range(a.ar_passes)) if c['method'] == 'ar' else [0, 1, 2]
        (jobs / f'{tag}_pf.sbatch').write_text(script(f'{tag}-pf', command(c['task'], c['method'], c['fit'], 0, True), PF_LIMIT))
        pf_items.append((f'{tag}_pf', PF_EST))
        for r in passes:
            (jobs / f'{tag}_p{r}.sbatch').write_text(script(f'{tag}-p{r}', command(c['task'], c['method'], c['fit'], r), LIMIT[(c['task'], kind)]))
            full_items.append((f'{tag}_p{r}', EST[(c['task'], kind)]))
        plan.append(dict(c, tag=tag, passes=passes, checkpoint=FITS.get(c['fit']), checkpoint_sha256_node08=FIT_SHA.get(c['fit']),
                         eval=selection[c['task']], commands={r: command(c['task'], c['method'], c['fit'], r) for r in passes},
                         preflight=command(c['task'], c['method'], c['fit'], 0, True)))
    pf_lanes, pf_load = lanes(pf_items, a.lanes)
    full_lanes, full_load = lanes(full_items, a.lanes)
    gpu_min = sum(m for _, m in pf_items) + sum(m for _, m in full_items)
    schedule = dict(node=NODE, lanes=a.lanes, ar_passes=a.ar_passes, preflight=pf_lanes, preflight_lane_minutes=pf_load,
                    full=full_lanes, full_lane_minutes=full_load, preflight_jobs=len(pf_items), full_jobs=len(full_items),
                    estimated_gpu_hours=round(gpu_min / 60, 2), estimated_wall_hours_full=round(max(full_load) / 60, 2),
                    estimated_wall_hours_preflight=round(max(pf_load) / 60, 2))
    (HERE / 'plan.json').write_text(json.dumps(plan, indent=1) + '\n')
    (HERE / 'schedule.json').write_text(json.dumps(schedule, indent=1) + '\n')
    for stage, sched in (('preflight', pf_lanes), ('full', full_lanes)):
        p = HERE / f'submit_{stage}.sh'; p.write_text(submit_script(sched, stage)); p.chmod(0o755)
    print(len(plan), 'cells;', len(pf_items), 'preflights;', len(full_items), 'full runs;',
          'GPU-h', schedule['estimated_gpu_hours'], '; full wall h', schedule['estimated_wall_hours_full'], 'lanes', full_load)


if __name__ == '__main__':
    main()
