#!/usr/bin/env python3
"""E2a Amendment A2: render the 12 Slurm jobs (6 cells x new passes 1, 2), the lane schedule and the submit script from
validation/e2a3_plan.json (written by audit_3pass.py --stage release). Launches nothing.

One job = one cell x one new pass, one GPU, runs sequential (order in e2a3_plan.py). A failed run is recorded (rc) and
the job continues; the job exits non-zero if any run failed. GPU identity (CUDA_VISIBLE_DEVICES, SLURM_JOB_GPUS,
nvidia-smi index/uuid/name) is logged at job start and before every run. Two dependency lanes -> at most 2 GPUs.
Resources: 1 GPU, 8 CPUs, 64G (u22: >= 1 CPU per 8 GB), account/partition/QoS/node as pass 0; OMP_NUM_THREADS=2.

  python3 make_jobs_3pass.py [--lanes 2]
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e2a3_plan import CELLS, NEW_PASSES, PASS0_MIN, PKG, SET, SFX, read  # noqa: E402

BUNDLE = '/home/yashas.kotre/spec_decode/rebuttal/e2a3_code_bundle.tar'
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs_e2a3'
NODE_ROOT = '/tmp/yashas.kotre/spec_decode'
PY = '/home/yashas.kotre/.venv/bin/python'
NODE = 'node08'


def est(run):
    return PASS0_MIN[run['cell'] + ('_mapped' if run['method'] == 'mapped' else '_native')]


def ordered(runs, r):
    mapped = [x for x in runs if x['method'] == 'mapped']
    nat = [x for x in runs if x['method'] == 'native']
    assert len(nat) == 1
    return mapped + nat if r == 1 else nat + mapped


def script(name, runs):
    total = sum(est(x) for x in runs)
    limit = int(1.8 * total + 15)
    lines = [
        '#!/bin/bash', f'#SBATCH --job-name=e2a3-{name}', '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
        '#SBATCH --qos=high', f'#SBATCH --nodelist={NODE}', '#SBATCH --gres=gpu:1', '#SBATCH --cpus-per-task=8',
        '#SBATCH --mem=64G', f'#SBATCH --time={limit}', f'#SBATCH --output={LOGS}/%x-%j.out', f'#SBATCH --error={LOGS}/%x-%j.err',
        'set -uo pipefail', f'cd {NODE_ROOT} || exit 1',
        f'flock {NODE_ROOT}/.rebuttal-extract.lock tar -xf {BUNDLE} -C {NODE_ROOT} || exit 1',
        f'test -f {NODE_ROOT}/model_staging/rebuttal_stage_receipt.json || exit 1',
        'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1' + (f' E2A3_SET={SET}' if SFX else ''),
        f'{PY} -B -c \'import sys; sys.path.insert(0, "{PKG}"); import e2a3_plan; e2a3_plan.guard()\' || exit 1',
        'gpulog() { echo "GPU[$1] $(date -Is) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-}"; '
        'nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader | sed "s/^/GPU[$1] /"; }',
        'fail=0', 'gpulog start',
    ]
    for x in runs:
        rid = f"{x['tag']}_{x['kind']}_p{x['new_pass']}"
        t = int(60 * (2 * est(x) + 5))
        lines += [f'gpulog {rid}',
                  f'timeout --signal=TERM {t} {PY} {shlex.join(x["args"])}; rc=$?',
                  f'echo "E2A3 RUN {rid} rc=$rc $(date -Is)"; [ $rc -eq 0 ] || fail=1']
    lines += ['gpulog end', 'exit $fail']
    return '\n'.join(lines) + '\n', total, limit


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--lanes', type=int, default=2)
    a = ap.parse_args(); assert 1 <= a.lanes <= (3 if SFX else 2)
    plan = read(HERE / f'validation/e2a3_plan{SFX}.json')
    out = HERE / f'jobs_3pass{SFX}'; out.mkdir(exist_ok=True)
    jobs = []
    for pair, cohort in CELLS:
        for r in NEW_PASSES:
            runs = [x for x in plan['runs'] if x['cell'] == f'{pair}_{cohort}' and x['new_pass'] == r]
            runs = ordered(runs, r)
            name = f'{pair}_{cohort}_p{r}'
            text, total, limit = script(name, runs)
            p = out / f'{name}.sbatch'
            assert not p.exists() or p.read_text() == text, f'{p} exists with other content'
            p.write_text(text)
            jobs.append(dict(name=name, runs=[f"{x['tag']}:{x['kind']}" for x in runs], est_min=round(total, 1), limit_min=limit))
    lanes, load = [[] for _ in range(a.lanes)], [0.0] * a.lanes
    for j in sorted(jobs, key=lambda j: (-j['est_min'], j['name'])):
        i = load.index(min(load)); lanes[i].append(j['name']); load[i] += j['est_min']
    sched = dict(node=NODE, lanes=lanes, jobs=jobs, n_jobs=len(jobs), n_runs=len(plan['runs']),
                 est_gpu_hours=round(sum(j['est_min'] for j in jobs) / 60, 2), est_wall_hours=round(max(load) / 60, 2),
                 limit_gpu_hours=round(sum(j['limit_min'] for j in jobs) / 60, 2))
    (HERE / f'schedule_3pass{SFX}.json').write_text(json.dumps(sched, indent=1) + '\n')
    sub = ['#!/bin/bash', '# E2a A2: submit the 12 jobs in dependency lanes (Turing login node). At most --lanes GPUs.',
           'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {LOGS}', f'OUT=submitted_3pass{SFX}.txt; : >> "$OUT"']
    for i, lane in enumerate(lanes):
        sub.append(f'prev=""  # lane {i}')
        for k, name in enumerate(lane):
            sub.append('dep=""' if k == 0 else 'dep="--dependency=afterany:$prev"')
            sub.append(f'prev=$(sbatch --parsable $dep jobs_3pass{SFX}/{name}.sbatch); echo "{name} $prev" | tee -a "$OUT"')
    p = HERE / f'submit_3pass{SFX}.sh'; p.write_text('\n'.join(sub) + '\n'); p.chmod(0o755)
    print(json.dumps({k: v for k, v in sched.items() if k != 'jobs'}, indent=1))


if __name__ == '__main__':
    main()
