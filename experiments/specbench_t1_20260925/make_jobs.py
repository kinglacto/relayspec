#!/usr/bin/env python3
"""Spec-Bench T1: render Slurm scripts, plan, lane schedules and submit scripts. Launches nothing.

Arms (target Qwen3-8B; all through specbench_eval.py = unchanged canonical evaluator, eval file swapped):
  ar                      autoregressive target (1 timing pass by default, --ar-passes 3 for three)
  native                  Qwen3-8B native DFlash drafter
  mapped_math_{original,subset43,subset44}      Qwen3-4B DFlash drafter + NuminaMath five-map fits (as fresh_cohort)
  mapped_chat_{s20260922,s20260923,s20260924}   Qwen3-4B DFlash drafter + T1 in-domain UltraFeedback Chat fits
  mapped_mixed            one mixed-data fit from experiments/mixed_fit_t1_20260925, bound later with
                          --mixed-checkpoint <repo-relative export> --mixed-sha256 <node08 sha256>
Every arm: one bounded 8-prompt preflight on shard 0 (canonical --preflight; caps 1/16/64x5/2048; covers all six
Spec-Bench category groups) and timing passes 0/1/2; each full job runs the four 128-row shards sequentially.
Plus one CPU-only node tokenization check (--cpus-per-task=2, no GPU).  1 GPU per GPU job, node08 by default.

  python3 make_jobs.py [--lanes 2] [--ar-passes 1] [--node node08]
                       [--mixed-checkpoint PATH --mixed-sha256 SHA] [--submit-arms arm1,arm2]
Schedules for 1..4 lanes are always written (schedules/{preflight,full}_lanes{N}.txt); the submit scripts take the
lane count as their first argument (default --lanes).  --submit-arms restricts the submit scripts to a subset
(e.g. only mapped_mixed after its fit exists); plan.json always lists every bound arm.
"""
import argparse, json, shlex
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = 'experiments/specbench_t1_20260925'
ARCHIVE = '/home/yashas.kotre/spec_decode/specbench_t1_20260925.tar'
LOGS = '/home/yashas.kotre/spec_decode/specbench_logs'
PY = '/home/yashas.kotre/opsd/.venv/bin/python'
FITS = {  # repo-relative exports; node08 sha256 verified read-only on 2026-09-25
    'mapped_math_original': ('math_fits', 'experiments/dflash_phase2_20260913/runs/T1_mse25_n16384_e3_lr0.001/export/overrides.safetensors',
                             '0a910656d5ca125531873b85cf3a2fdd5f15b484a1e481f40409e0e526a8f005'),
    'mapped_math_subset43': ('math_fits', 'experiments/paper_expansion_20260919/fits/T1_subset43_fivew/export/overrides.safetensors',
                             '3565bc6a2e84f506eb2c87d311b4b554ad0ea15051b02336bee673bbf87e424f'),
    'mapped_math_subset44': ('math_fits', 'experiments/paper_expansion_20260919/fits/T1_subset44_fivew/export/overrides.safetensors',
                             'd244ce647d1d91b1f7257d2f31858144356e78fdf139d87c85d60570b75f9d7a'),
    'mapped_chat_s20260922': ('chat_fits', 'experiments/paper_expansion_20260919/fits/T1_subsetmatched_chat_20260922_fivew/export/overrides.safetensors',
                              '069d0a385adb6ef8559f7f62bacc03c74c74ebb4bd82b28b0d8a0520c1425c50'),
    'mapped_chat_s20260923': ('chat_fits', 'experiments/paper_expansion_20260919/fits/T1_subsetmatched_chat_20260923_fivew/export/overrides.safetensors',
                              '3065a785f496a43cddf06ad5e4ccd258905220dc27537540684ff568673da2bf'),
    'mapped_chat_s20260924': ('chat_fits', 'experiments/paper_expansion_20260919/fits/T1_subsetmatched_chat_20260924_fivew/export/overrides.safetensors',
                              '6bb1901acc053042bfb2372d2b0044ccd568b1392865a205d4bddea087c286a7'),
}
# Arms whose assets were verified (identical sha256) on node09 scratch; T1_subset43/44 exports are absent there.
NODE09_OK = {'ar', 'native', 'mapped_math_original', 'mapped_chat_s20260922', 'mapped_chat_s20260923', 'mapped_chat_s20260924'}

# ---- runtime model (minutes); see README "Cost estimate" ----
# Expected Qwen3-8B non-thinking output tokens per question by category (assumption; T1 Chat = 710/prompt,
# T1 GSM = 286/prompt measured), 20 per category per shard + 8 pads (4 translation, 4 qa).
OUT_TOK = {'mt_bench': 800, 'translation': 100, 'summarization': 250, 'qa': 250, 'math_reasoning': 300, 'rag': 300}
SHARD_TOKENS = 20 * sum(OUT_TOK.values()) + 4 * OUT_TOK['translation'] + 4 * OUT_TOK['qa']   # 41,400
# Pooled tok/s assumed per arm kind (T1 measurements: native Chat 88, Chat fits 87-89, NuminaMath fits on Chat
# 64-68 / on GSM 150-175, AR 35-38).
TPS = {'native': 88.0, 'chat_fits': 85.0, 'math_fits': 72.0, 'mixed': 85.0, 'ar': 36.0}
FIRST_LOAD, NEXT_LOAD = 4.0, 1.5        # load + asset hashing + warmup: cold first shard, page-cached later shards
SHARD_LIMIT = {'dflash': 40, 'ar': 75}  # per-shard `timeout` (minutes)
PF_EST, PF_LIMIT = 6, 30
TOK_EST, TOK_LIMIT = 3, 20


def est_minutes(kind):
    return round(FIRST_LOAD + 3 * NEXT_LOAD + 4 * SHARD_TOKENS / TPS[kind] / 60, 1)


def command(arm, r, shard, pre=False):
    method = 'ar' if arm['arm'] == 'ar' else 'native' if arm['arm'] == 'native' else 'mapped'
    args = [f'{EXP}/specbench_eval.py', '--shard', str(shard), '--pair', 'T1', '--task', 'chat', '--method', method,
            '--temperature', '0', '--timing-pass', str(r)]
    if method == 'mapped': args += ['--checkpoint', arm['checkpoint']]
    return args + (['--preflight'] if pre else [])


def header(name, minutes, node, gpu=True, cpus=8, mem='64G'):
    lines = ['#!/bin/bash', f'#SBATCH --job-name=sb-{name}', '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
             '#SBATCH --qos=high', f'#SBATCH --nodelist={node}']
    if gpu: lines.append('#SBATCH --gres=gpu:1')
    lines += [f'#SBATCH --cpus-per-task={cpus}', f'#SBATCH --mem={mem}', f'#SBATCH --time={int(minutes)}',
              f'#SBATCH --output={LOGS}/%x-%j.out', f'#SBATCH --error={LOGS}/%x-%j.err', 'set -euo pipefail',
              'cd /tmp/yashas.kotre/spec_decode',
              f'flock /tmp/yashas.kotre/spec_decode/.sb-extract.lock tar -xf {ARCHIVE} -C /tmp/yashas.kotre/spec_decode',
              'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1']
    return lines


def gpu_script(name, arm, runs, shard_limit, job_limit, node):
    lines = header(name, job_limit, node)
    if arm.get('checkpoint'): lines.append(f'test -s {arm["checkpoint"]}')
    for args in runs:
        lines.append(f'timeout --signal=TERM {shard_limit * 60} {PY} {shlex.join(args)}')
    return '\n'.join(lines) + '\n'


def tokcheck_script(node):
    lines = header('tokcheck-cpu', TOK_LIMIT, node, gpu=False, cpus=2, mem='8G')
    lines.append(f'exec timeout --signal=TERM {TOK_LIMIT * 60 - 60} {PY} {EXP}/check_tokenization.py')
    return '\n'.join(lines) + '\n'


def lanes(items, n):
    """Greedy longest-first assignment of (tag, minutes) to n dependency lanes."""
    out, load = [[] for _ in range(n)], [0.0] * n
    for tag, m in sorted(items, key=lambda x: (-x[1], x[0])):
        i = load.index(min(load)); out[i].append(tag); load[i] += m
    return out, [round(x, 1) for x in load]


def submit_script(stage, default_lanes, extra_first=None):
    lines = ['#!/bin/bash', f'# Submit the {stage} stage in dependency lanes (run on the Turing login node). Launches only when run.',
             f'# Usage: bash submit_{stage}.sh [LANES]   (LANES = 1..4, default {default_lanes}); reads schedules/{stage}_lanes<LANES>.txt',
             '# Optional: AFTER=<jobid> makes the first job of every lane wait for that job.',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'LANES="${{1:-{default_lanes}}}"',
             f'SCHED="schedules/{stage}_lanes${{LANES}}.txt"',
             '[ -f "$SCHED" ] || { echo "no schedule $SCHED (LANES must be 1..4)" >&2; exit 1; }',
             f'[ -f {ARCHIVE} ] || {{ echo "missing {ARCHIVE}" >&2; exit 1; }}',
             f'if [ -f specbench_t1_20260925.tar.sha256 ]; then (cd {Path(ARCHIVE).parent} && sha256sum -c "$OLDPWD/specbench_t1_20260925.tar.sha256"); fi',
             f'mkdir -p {LOGS}', f'OUT=submitted_{stage}_lanes${{LANES}}.txt; : > "$OUT"', 'declare -A prev',
             'for ((i=0; i<LANES; i++)); do prev[$i]="${AFTER:-}"; done']
    if extra_first:
        lines.append(f'[ -f jobs/{extra_first}.sbatch ] && {{ id=$(sbatch --parsable jobs/{extra_first}.sbatch); '
                     f'echo "{extra_first} $id cpu" | tee -a "$OUT"; }}')
    lines += ['while read -r lane tag; do', '  [ -z "$lane" ] && continue',
              '  dep=""; [ -n "${prev[$lane]}" ] && dep="--dependency=afterany:${prev[$lane]}"',
              '  id=$(sbatch --parsable $dep "jobs/${tag}.sbatch"); prev[$lane]=$id',
              '  echo "$tag $id lane$lane" | tee -a "$OUT"', 'done < "$SCHED"']
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', type=int, default=2)
    ap.add_argument('--ar-passes', type=int, choices=[1, 3], default=1)
    ap.add_argument('--node', choices=['node08', 'node09'], default='node08')
    ap.add_argument('--mixed-checkpoint', help='repo-relative overrides.safetensors of the mixed-data fit')
    ap.add_argument('--mixed-sha256', help='sha256 of that file on the execution node (read-only check)')
    ap.add_argument('--submit-arms', help='comma-separated subset of arms for the submit scripts (default: all)')
    a = ap.parse_args()
    assert 1 <= a.lanes <= 4
    assert bool(a.mixed_checkpoint) == bool(a.mixed_sha256), '--mixed-checkpoint and --mixed-sha256 go together'
    if a.mixed_sha256: assert len(a.mixed_sha256) == 64 and all(c in '0123456789abcdef' for c in a.mixed_sha256)
    sel = json.loads((HERE / 'cohort_selection.json').read_text())
    for p in sel['shards']: assert len(json.loads((ROOT / p).read_text())) == 128
    arms = [dict(arm='ar', family='ar', method='ar', checkpoint=None, checkpoint_sha256=None),
            dict(arm='native', family='native', method='native', checkpoint=None, checkpoint_sha256=None)]
    for name, (family, path, digest) in FITS.items():
        arms.append(dict(arm=name, family=family, method='mapped', checkpoint=path, checkpoint_sha256=digest))
    if a.mixed_checkpoint:
        assert not a.mixed_checkpoint.startswith('/'), 'use a repo-relative path'
        arms.append(dict(arm='mapped_mixed', family='mixed', method='mapped', checkpoint=a.mixed_checkpoint, checkpoint_sha256=a.mixed_sha256))
    names = [x['arm'] for x in arms]
    submit = names if not a.submit_arms else a.submit_arms.split(',')
    unknown = set(submit) - set(names)
    assert not unknown, f'unknown / unbound arms: {unknown} (mapped_mixed needs --mixed-checkpoint)'
    if a.node == 'node09':
        bad = [s for s in submit if s not in NODE09_OK]
        assert not bad, f'assets not verified on node09 for {bad}; use node08 or restrict --submit-arms'
    jobs = HERE / 'jobs'; jobs.mkdir(exist_ok=True)
    for old in jobs.glob('*.sbatch'): old.unlink()
    plan, pf_items, full_items = [], [], []
    shards = range(len(sel['shards']))
    for arm in arms:
        kind = 'ar' if arm['arm'] == 'ar' else arm['family'] if arm['family'] in TPS else 'native'
        passes = list(range(a.ar_passes)) if arm['arm'] == 'ar' else [0, 1, 2]
        limit = SHARD_LIMIT['ar' if arm['arm'] == 'ar' else 'dflash']
        pf = command(arm, 0, sel['preflight_shard'], True)
        (jobs / f"{arm['arm']}_pf.sbatch").write_text(gpu_script(f"{arm['arm']}-pf", arm, [pf], PF_LIMIT - 1, PF_LIMIT, a.node))
        est = est_minutes(kind)
        for r in passes:
            runs = [command(arm, r, k) for k in shards]
            (jobs / f"{arm['arm']}_p{r}.sbatch").write_text(gpu_script(f"{arm['arm']}-p{r}", arm, runs, limit, 4 * limit + 10, a.node))
        if arm['arm'] in submit:
            pf_items.append((f"{arm['arm']}_pf", PF_EST))
            full_items += [(f"{arm['arm']}_p{r}", est) for r in passes]
        plan.append(dict(arm, passes=passes, shards=list(sel['shards']), preflight_shard=sel['preflight_shard'],
                         est_minutes_per_pass_job=est, job_limit_minutes=4 * limit + 10,
                         preflight=pf, commands={str(r): [command(arm, r, k) for k in shards] for r in passes}))
    tok = not a.submit_arms
    (jobs / 'tokcheck_cpu.sbatch').write_text(tokcheck_script(a.node))
    sdir = HERE / 'schedules'; sdir.mkdir(exist_ok=True)
    for old in sdir.glob('*.txt'): old.unlink()
    by_lanes = {}
    for n in range(1, 5):
        pf_l, pf_load = lanes(pf_items, n); full_l, full_load = lanes(full_items, n)
        for stage, sched in (('preflight', pf_l), ('full', full_l)):
            (sdir / f'{stage}_lanes{n}.txt').write_text(''.join(f'{i} {t}\n' for i, lane in enumerate(sched) for t in lane))
        by_lanes[n] = dict(preflight_lane_minutes=pf_load, full_lane_minutes=full_load,
                           wall_hours_preflight=round(max(pf_load) / 60, 2), wall_hours_full=round(max(full_load) / 60, 2),
                           full=full_l, preflight=pf_l)
    gpu_min_pf, gpu_min_full = sum(m for _, m in pf_items), sum(m for _, m in full_items)
    upper = sum(PF_LIMIT for _ in pf_items) + sum(p['job_limit_minutes'] * len(p['passes']) for p in plan if p['arm'] in submit)
    schedule = dict(node=a.node, default_lanes=a.lanes, ar_passes=a.ar_passes, submit_arms=submit, tokcheck_cpu_job=tok,
                    preflight_jobs=len(pf_items), full_jobs=len(full_items), full_evaluator_runs=4 * len(full_items),
                    shard_tokens_assumed=SHARD_TOKENS, tps_assumed=TPS, est_minutes_per_pass_job={k: est_minutes(k) for k in TPS},
                    estimated_gpu_hours_preflight=round(gpu_min_pf / 60, 2), estimated_gpu_hours_full=round(gpu_min_full / 60, 2),
                    estimated_gpu_hours_total=round((gpu_min_pf + gpu_min_full) / 60, 2), slurm_upper_bound_gpu_hours=round(upper / 60, 1),
                    by_lanes=by_lanes)
    (HERE / 'plan.json').write_text(json.dumps(plan, indent=1) + '\n')
    (HERE / 'schedule.json').write_text(json.dumps(schedule, indent=1) + '\n')
    for stage in ('preflight', 'full'):
        p = HERE / f'submit_{stage}.sh'
        p.write_text(submit_script(stage, a.lanes, 'tokcheck_cpu' if stage == 'preflight' and tok else None)); p.chmod(0o755)
    print(len(plan), 'arms;', len(pf_items), 'preflights;', len(full_items), 'full jobs (x4 shards);',
          'GPU-h', schedule['estimated_gpu_hours_total'], f"(pf {schedule['estimated_gpu_hours_preflight']}, full {schedule['estimated_gpu_hours_full']});",
          'wall h full by lanes', {n: v['wall_hours_full'] for n, v in by_lanes.items()})


if __name__ == '__main__':
    main()
