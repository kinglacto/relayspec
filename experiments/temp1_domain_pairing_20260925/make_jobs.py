#!/usr/bin/env python3
"""Temperature-1 domain pairing: render Slurm scripts, priority-ordered lane schedule and submit scripts.

Launches nothing.  Arms per pair P in (T1, T2, T4), all through temp1_eval.py (= unchanged Table-1 T=1
evaluator, eval file swapped where needed), temperature 1, three timing passes each:
  (A) same-domain   P/codealpaca/ca<seed>    CodeAlpaca fit (selection seeds 20260922/23/24) on the CodeAlpaca test cohort
                    P/chat/chat<seed>        UltraFeedback-chat fit on the Chat cohort
  (B) paired code   P/codealpaca/numina_<f>  NuminaMath fits (original, subset43, subset44) on the CodeAlpaca test cohort
                    P/lcb/ca<seed>           CodeAlpaca fits on the Table-1 LiveCodeBench cohort
  native            P/codealpaca/native      always new (no T=1 native exists on this cohort)
                    T4/chat/native           new (re-rendered Llama Chat cohort of the in-domain study)
                    P/lcb/native, T1|T2/chat/native  REUSED from Table 1 T=1 (verify_reused_natives.py) unless
                                             --rerun-reused-natives is given
Every arm: one bounded canonical preflight (8 length-stratified prompts, caps 1/16/64x5/2048) = pass-0 contract.
Nodes: T1, T2 -> node08; T4 -> node09 (where the checkpoints/assets are).  1 GPU per job.
Schedule: jobs are ordered by priority -- all T1 jobs, then T2, then T4; inside a pair pass 0 of every arm
(natives first), then pass 1, then pass 2 -- and list-scheduled onto --lanes dependency chains
(each job goes to the lane that frees first), so T1 finishes first.

  python3 make_jobs.py [--lanes 2] [--pairs T1,T2,T4] [--rerun-reused-natives]
"""
import argparse, hashlib, json, math, shlex
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = f'experiments/{HERE.name}'
ARCHIVE = f'/home/yashas.kotre/spec_decode/{HERE.name}.tar'
LOGS = '/home/yashas.kotre/spec_decode/t1d_logs'
NODE = {'T1': 'node08', 'T2': 'node08', 'T4': 'node09'}
SEEDS = (20260922, 20260923, 20260924)
PE, MD, SE = 'experiments/paper_expansion_20260919/fits', 'experiments/dflash_matched_domain_t2_t4_20260923/fits', \
    'experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/fits'
EXPORT = 'export/overrides.safetensors'


def indomain(pair, dom, seed):
    base = PE if pair == 'T1' else (MD if seed == 20260922 else SE)
    return f'{base}/{pair}_subsetmatched_{dom}_{seed}_fivew/{EXPORT}'


NUMINA = {
    'T1': {'original': f'experiments/dflash_phase2_20260913/runs/T1_mse25_n16384_e3_lr0.001/{EXPORT}',
           'subset43': f'{PE}/T1_subset43_fivew/{EXPORT}', 'subset44': f'{PE}/T1_subset44_fivew/{EXPORT}'},
    'T2': {'original': f'experiments/dflash_phase2_remaining_20260915/artifacts/T2/fit/{EXPORT}',
           'subset43': f'{PE}/T2_subset43_fivew/{EXPORT}', 'subset44': f'{PE}/T2_subset44_fivew/{EXPORT}'},
    'T4': {'original': f'experiments/dflash_phase2_remaining_20260915/artifacts/T4/fit/{EXPORT}',
           'subset43': f'{PE}/T4_subset43_fivew/{EXPORT}', 'subset44': f'{PE}/T4_subset44_fivew/{EXPORT}'}}
# sha256 read on the execution node (ssh read-only sha256sum, 2026-09-25); they equal the checkpoint_sha
# recorded by the greedy matched-domain / P1 / Table-1 contracts of the same fits.
FIT_SHA = {
    indomain('T1', 'codealpaca', 20260922): '9f89d0bd3f507ec79f41ea7ac8b02161d0eadaa16f0793b74fd668085ad3a356',
    indomain('T1', 'codealpaca', 20260923): 'cf92f141c0bde2cb83badaa7e7ee4019cff9bc5c776d8b2aae2b67ce8348e6ce',
    indomain('T1', 'codealpaca', 20260924): 'fca1354cb14d58b3b5d2f119b6f965b05d5e70da04a9bccd8d00094aa86d9646',
    indomain('T1', 'chat', 20260922): '069d0a385adb6ef8559f7f62bacc03c74c74ebb4bd82b28b0d8a0520c1425c50',
    indomain('T1', 'chat', 20260923): '3065a785f496a43cddf06ad5e4ccd258905220dc27537540684ff568673da2bf',
    indomain('T1', 'chat', 20260924): '6bb1901acc053042bfb2372d2b0044ccd568b1392865a205d4bddea087c286a7',
    indomain('T2', 'codealpaca', 20260922): 'b315bae2949076871298a25c801b17c9a7c238228b5148f1733aef50945d842b',
    indomain('T2', 'codealpaca', 20260923): '617380f7ee489eb59c2673e2f9dcd28daa41b8e185a32abfdd44565781c41a20',
    indomain('T2', 'codealpaca', 20260924): '8f3fcefc83daad90356e701bec6a5e1c9f785d2d8b63a5a374738eac60665c6b',
    indomain('T2', 'chat', 20260922): '56b253cac0c43c08d214bb4a08064cd03e273f3ebac8ab3c895a971b316d19ff',
    indomain('T2', 'chat', 20260923): '9f1ca71e6a1484d65d79fa492a06044abcdcb22c8b2b02728576ea11baa7dfda',
    indomain('T2', 'chat', 20260924): 'cf40e85c03c68795f10fa05007f980b7dd8c59f1c30261db7a8df7735c677aff',
    indomain('T4', 'codealpaca', 20260922): '0e40f56ce92259be5ef14ecf5fc90f331c7f13894325639715f9d4f1a8108e73',
    indomain('T4', 'codealpaca', 20260923): '96f594b2aaad4c28b27944a48c20e08cf9a814dbcb1f9b3f5b08c50852b0bbe3',
    indomain('T4', 'codealpaca', 20260924): 'ec6687c2a3c95d4a46ea6e7e9d3a414b5cdd06b1f5fb16b46002f8d51043f6c3',
    indomain('T4', 'chat', 20260922): 'b63a65b34e304e57f4f71837f7d152fc3cc870a5f123230e9c4599803389feb6',
    indomain('T4', 'chat', 20260923): 'aae3b91c63540be1aa7d782fe61f42ae360eafc464256a4ef9b15e36d616e29e',
    indomain('T4', 'chat', 20260924): '6b3f79e3b949a9d9e8a17a1ce79f5d2cab6f69c238d1cfea8ba884d84cb10935',
    NUMINA['T1']['original']: '0a910656d5ca125531873b85cf3a2fdd5f15b484a1e481f40409e0e526a8f005',
    NUMINA['T1']['subset43']: '3565bc6a2e84f506eb2c87d311b4b554ad0ea15051b02336bee673bbf87e424f',
    NUMINA['T1']['subset44']: 'd244ce647d1d91b1f7257d2f31858144356e78fdf139d87c85d60570b75f9d7a',
    NUMINA['T2']['original']: '88f1145a3a9bff552d6ec1fa5934a3adfa9a66b435461fa76b2f817b90803cc0',
    NUMINA['T2']['subset43']: '46b29d5f310deb45f816e29c02c712b0aa927f980f0933f54a6ddb27d065d45e',
    NUMINA['T2']['subset44']: 'fa75648d9dbf5ebd2572e57f92e48d3f539c7b694109941e13ce58fe94249ada',
    NUMINA['T4']['original']: '03984555d76232c3340fcdb1087ff5a0a50241becbd9f6748ca2bf7c49dbafe8',
    NUMINA['T4']['subset43']: '8226c4b6d73881cc5cd24cab342c26e3882f5ae151f0b249a016783231190cdc',
    NUMINA['T4']['subset44']: '9feeb8afddd74f6dfb4adb0a093c685e0e0f4603ea1f3d74be75a7bacfbdb9d6'}
PF_LIMIT = 30


def command(arm, r, pre=False):
    args = [f'{EXP}/temp1_eval.py', '--cohort', arm['cohort'], '--pair', arm['pair'], '--method', arm['method'],
            '--temperature', '1', '--timing-pass', str(r)]
    if arm['checkpoint']: args += ['--checkpoint', arm['checkpoint']]
    return args + (['--preflight'] if pre else [])


def script(name, node, args, minutes):
    return f'''#!/bin/bash
#SBATCH --job-name=t1d-{name}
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
flock /tmp/yashas.kotre/spec_decode/.t1d-extract.lock tar -xf {ARCHIVE} -C /tmp/yashas.kotre/spec_decode
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
exec timeout --signal=TERM {minutes * 60 - 60} /home/yashas.kotre/opsd/.venv/bin/python {shlex.join(args)}
'''


def list_schedule(items, n):
    """items in priority order: (tag, minutes). Each goes to the lane that frees first (ties: lowest index)."""
    lanes, load, timeline = [[] for _ in range(n)], [0.0] * n, {}
    for tag, m in items:
        i = load.index(min(load)); lanes[i].append(tag); timeline[tag] = (i, load[i], load[i] + m); load[i] += m
    return lanes, load, timeline


def submit_script(schedule, stage):
    lines = ['#!/bin/bash', f'# Submit the {stage} stage in dependency lanes (run on the Turing login node).',
             '# Priority order inside every lane: T1, then T2, then T4.',
             '# Optional: AFTER=<jobid>[:<jobid>...] makes the first job of every lane wait for those jobs (afterany).',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {LOGS}',
             f'OUT=submitted_{stage}.txt; : > "$OUT"']
    for i, lane in enumerate(schedule):
        lines.append(f'prev="${{AFTER:-}}"  # lane {i}')
        for tag in lane:
            lines.append('dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"')
            lines.append(f'prev=$(sbatch --parsable $dep jobs/{tag}.sbatch); echo "{tag} $prev" | tee -a "$OUT"')
    return '\n'.join(lines) + '\n'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', type=int, default=2)
    ap.add_argument('--pairs', default='T1,T2,T4')
    ap.add_argument('--rerun-reused-natives', action='store_true',
                    help='also re-measure the LCB (T1/T2/T4) and Qwen Chat (T1/T2) natives instead of reusing Table 1 T=1')
    a = ap.parse_args()
    pairs = [p for p in ('T1', 'T2', 'T4') if p in a.pairs.split(',')]
    assert 1 <= a.lanes <= 4 and pairs
    est = json.loads((HERE / 'estimates.json').read_text())['minutes']
    pf_est = json.loads((HERE / 'estimates.json').read_text())['preflight_min']
    cohorts = json.loads((HERE / 'cohort_selection.json').read_text())
    reused = json.loads((HERE / 'reused_natives.json').read_text())['references']
    arms = []
    for pair in ('T1', 'T2', 'T4'):  # plan.json always covers every pair; --pairs selects what is scheduled
        for cohort in ('codealpaca', 'chat', 'lcb'):
            ref = reused.get(f'{pair}/{cohort}')
            if cohort == 'codealpaca' or a.rerun_reused_natives or not (ref and ref['reusable']):
                arms.append(dict(pair=pair, cohort=cohort, kind='native', label='native', method='native', checkpoint=None, group='native'))
        for s in SEEDS:
            arms.append(dict(pair=pair, cohort='codealpaca', kind='indomain', label=f'ca{s}', method='mapped', seed=s,
                             checkpoint=indomain(pair, 'codealpaca', s), group='A_same_domain'))
        for s in SEEDS:
            arms.append(dict(pair=pair, cohort='chat', kind='indomain', label=f'chat{s}', method='mapped', seed=s,
                             checkpoint=indomain(pair, 'chat', s), group='A_same_domain'))
        for f in ('original', 'subset43', 'subset44'):
            arms.append(dict(pair=pair, cohort='codealpaca', kind='numina', label=f'numina_{f}', method='mapped', fit=f,
                             checkpoint=NUMINA[pair][f], group='B_paired_code'))
        for s in SEEDS:
            arms.append(dict(pair=pair, cohort='lcb', kind='codefit', label=f'ca{s}', method='mapped', seed=s,
                             checkpoint=indomain(pair, 'codealpaca', s), group='B_paired_code'))
    jobs = HERE / 'jobs'; jobs.mkdir(exist_ok=True)  # re-rendering rewrites the same deterministic scripts
    plan, pf_items, full_items = [], [], []
    for arm in arms:
        rows = json.loads((ROOT / cohorts[arm['pair']][arm['cohort']]).read_text()); assert len(rows) == 128
        tag = f"{arm['pair']}_{arm['cohort']}_{arm['label']}"
        m = est[f"{arm['pair']}/{arm['cohort']}/{arm['kind']}"]
        limit = max(30, math.ceil(2 * m + 10))
        node = NODE[arm['pair']]
        (jobs / f'{tag}_pf.sbatch').write_text(script(f'{tag}-pf', node, command(arm, 0, True), PF_LIMIT))
        for r in (0, 1, 2):
            (jobs / f'{tag}_p{r}.sbatch').write_text(script(f'{tag}-p{r}', node, command(arm, r), limit))
        ref = None if arm['method'] == 'native' else (
            f"{arm['pair']}_{arm['cohort']}_native" if any(x['pair'] == arm['pair'] and x['cohort'] == arm['cohort'] and x['method'] == 'native' for x in arms)
            else f"reused:{arm['pair']}/{arm['cohort']}")
        plan.append(dict(arm, tag=tag, node=node, eval=cohorts[arm['pair']][arm['cohort']],
                         eval_sha256=sha(ROOT / cohorts[arm['pair']][arm['cohort']]),
                         checkpoint_sha256_node=FIT_SHA.get(arm['checkpoint']), passes=[0, 1, 2], native_reference=ref,
                         runner='validation/ops/evaluate_t4_sampled.py (sampled T4 bridge)' if arm['pair'] == 'T4' and arm['method'] == 'mapped'
                         else 'paper_expansion_20260919/evaluate.py',
                         estimate_min=m, time_limit_min=limit,
                         commands={r: command(arm, r) for r in (0, 1, 2)}, preflight=command(arm, 0, True)))
    assert all(p['method'] == 'native' or p['checkpoint_sha256_node'] for p in plan)
    order = {'T1': 0, 'T2': 1, 'T4': 2}
    for p in sorted(plan, key=lambda p: order[p['pair']]):  # stable: keeps natives first inside a pair
        if p['pair'] in pairs: pf_items.append((f"{p['tag']}_pf", pf_est))
    for pair in pairs:
        for r in (0, 1, 2):
            for p in plan:
                if p['pair'] == pair: full_items.append((f"{p['tag']}_p{r}", p['estimate_min']))
    pf_lanes, pf_load, _ = list_schedule(pf_items, a.lanes)
    full_lanes, full_load, timeline = list_schedule(full_items, a.lanes)
    finish = {pair: round(max(t[2] for tag, t in timeline.items() if tag.startswith(pair + '_')) / 60, 2) for pair in pairs}
    per_pair = {}
    for pair in pairs:
        sel = [p for p in plan if p['pair'] == pair]
        per_pair[pair] = dict(arms=len(sel), full_runs=3 * len(sel), preflights=len(sel),
                              full_gpu_h=round(sum(3 * p['estimate_min'] for p in sel) / 60, 2),
                              preflight_gpu_h=round(len(sel) * pf_est / 60, 2),
                              new_native_arms=[p['tag'] for p in sel if p['method'] == 'native'],
                              reused_natives=sorted({p['native_reference'][7:] for p in sel if (p['native_reference'] or '').startswith('reused:')}))
    gpu_h = sum(v['full_gpu_h'] + v['preflight_gpu_h'] for v in per_pair.values())
    schedule = dict(lanes=a.lanes, pairs=pairs, rerun_reused_natives=a.rerun_reused_natives, nodes={p: NODE[p] for p in pairs},
                    preflight=pf_lanes, preflight_lane_minutes=pf_load, full=full_lanes, full_lane_minutes=[round(x, 1) for x in full_load],
                    per_pair=per_pair, preflight_jobs=len(pf_items), full_jobs=len(full_items),
                    estimated_gpu_hours_total=round(gpu_h, 2),
                    estimated_wall_hours_preflight=round(max(pf_load) / 60, 2),
                    estimated_wall_hours_full=round(max(full_load) / 60, 2),
                    estimated_full_finish_hours_by_pair=finish,
                    upper_bound_gpu_hours_at_time_limits=round((sum(3 * p['time_limit_min'] for p in plan) + PF_LIMIT * len(plan)) / 60, 1))
    suffix = '' if pairs == ['T1', 'T2', 'T4'] else '_' + '_'.join(pairs)
    (HERE / 'plan.json').write_text(json.dumps(plan, indent=1) + '\n')
    (HERE / f'schedule{suffix}.json').write_text(json.dumps(schedule, indent=1) + '\n')
    for stage, sched in (('preflight', pf_lanes), ('full', full_lanes)):
        p = HERE / f'submit_{stage}{suffix}.sh'; p.write_text(submit_script(sched, stage + suffix)); p.chmod(0o755)
    print(sum(p['pair'] in pairs for p in plan), 'arms scheduled;', len(pf_items), 'preflights;', len(full_items), 'full runs; GPU-h', schedule['estimated_gpu_hours_total'],
          '; lanes', a.lanes, '; full wall h', schedule['estimated_wall_hours_full'], '; finish by pair (h)', finish,
          '; preflight wall h', schedule['estimated_wall_hours_preflight'])
    for pair, v in per_pair.items():
        print(' ', pair, v)


if __name__ == '__main__':
    main()
