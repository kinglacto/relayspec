#!/usr/bin/env python3
"""Render every Slurm script (jobs/*.sbatch), the per-stage submit scripts (submit_*.sh), plan.json and schedule.json
(expected GPU-hours from recorded wall times; caps = GPUs x time limit). Launches nothing (CPU, local).

Resources copy the paper's jobs for the same code paths (E2b/E3 conventions):
  capture (phase2 capture.py, mse50 capture_phase2.py)   1 GPU, 16 CPUs, 128G
  fits (2-rank torchrun; the loops assert WORLD_SIZE 2)   2 GPUs, 16 CPUs, 128G
  canonical evaluator                                      1 GPU, 8 CPUs, 64G
  CPU-only (node check, audits, manifest copies)           2 CPUs, 15G, no --gres (u22: >2 CPUs on CPU-only is billed a GPU)
At most 4 GPUs at once: fits run in --fit-lanes (default 2 x 2 GPUs), evaluations in --eval-lanes (default 4 x 1 GPU);
lane members are chained with afterany so one failure does not block the lane. Re-render with fewer lanes if other
packages hold node08 GPUs.

  python3 make_jobs.py [--node node08] [--fit-lanes 2] [--eval-lanes 4]
"""
import argparse
import json
import re
import shlex
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402

P = T.REL
LOGS = '/home/yashas.kotre/spec_decode/rebuttal/logs/t1o'
LOCK = f'{T.NODE_ROOT}/.rebuttal-extract.lock'
RES = {
    'gpu16': '#SBATCH --gres=gpu:1\n#SBATCH --cpus-per-task=16\n#SBATCH --mem=128G\n',
    'gpu8': '#SBATCH --gres=gpu:1\n#SBATCH --cpus-per-task=8\n#SBATCH --mem=64G\n',
    'fit': '#SBATCH --gres=gpu:2\n#SBATCH --cpus-per-task=16\n#SBATCH --mem=128G\n',
    'cpu': '#SBATCH --cpus-per-task=2\n#SBATCH --mem=15G\n',
}
GPUS = {'gpu16': 1, 'gpu8': 1, 'fit': 2, 'cpu': 0}
ENV = 'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1\n'
# Expected minutes per evaluation run incl. ~3 min load/warmup, from the paper's T1 per-pass generation seconds
# (canonical harness: native math 408 / gsm 207 / code 490 / chat 1,034 s; good mapped 411 / 210 / 566 / 1,150 s) and,
# for the token-objective checkpoints, the Table 22 TPS ratios (AUF code 0.385x, chat 0.558x).
EVAL_MIN = {
    'native': dict(math=10, gsm=7, code=11, chat=20),
    'good': dict(math=10, gsm=7, code=13, chat=23),
    'token_lr1e-4': dict(math=11, gsm=7, code=24, chat=34),
    'token_lr1e-3': dict(math=10, gsm=7, code=21, chat=29),
    'mse_lr1e-4': dict(math=10, gsm=7, code=15, chat=26),
    't4_mapped': dict(math=14, gsm=8, code=14, chat=22),
    't4_native': dict(math=13, gsm=7, code=10, chat=13),
}


def eval_kind(arm):
    if arm == 'native':
        return 'native'
    if arm == 'native_t4':
        return 't4_native'
    a = T.ARMS[arm]
    if a['pair'] == 'T4':
        return 't4_mapped'
    if a.get('loss') in ('auf', 'decay7') and a['trainer'] == 't1_sweep':
        return 'token_lr1e-4' if a['lr'] == 1e-4 else 'token_lr1e-3'
    if a['lr'] == 1e-4:
        return 'mse_lr1e-4'
    return 'good'


NODE = 'node08'


def script(name, res, minutes, body):
    return (f'#!/bin/bash\n#SBATCH --job-name=t1o-{name}\n#SBATCH --account=priyesh.shukla\n#SBATCH --partition=u22\n'
            f'#SBATCH --qos=high\n#SBATCH --nodelist={NODE}\n{RES[res]}#SBATCH --time={minutes}\n'
            f'#SBATCH --output={LOGS}/%x-%j.out\n#SBATCH --error={LOGS}/%x-%j.err\n'
            f'set -euo pipefail\ncd {T.NODE_ROOT}\nmkdir -p {LOGS}\ndf -h {T.NODE_ROOT} | tail -1\n'
            f'flock {LOCK} tar -xf {T.BUNDLE} -C {T.NODE_ROOT}\n'
            # every hash check after extraction runs under the same lock, with retries (concurrent re-extraction)
            f'for i in 1 2 3 4 5 6; do if flock {LOCK} sha256sum --quiet -c {P}/required_files.sha256; then break; fi; '
            f'if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done\n'
            f'test -f {T.NODE_ROOT}/model_staging/rebuttal_stage_receipt.json\n'
            f'export T1O_BUNDLE_SHA256=$(sha256sum {T.BUNDLE} | cut -c1-64)\n' + ENV + body)


def py(args, minutes=None):
    cmd = shlex.join([T.PY, *args])
    return f'timeout --signal=TERM {minutes * 60 - 60} {cmd}\n' if minutes else f'{cmd}\n'


def torchrun(args, minutes=None):
    cmd = shlex.join([T.PY, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2', *args])
    return f'timeout --signal=TERM {minutes * 60 - 60} {cmd}\n' if minutes else f'{cmd}\n'


def jobs(fit_lanes, eval_lanes):
    J = {}

    def add(tag, stage, res, minutes, est, body, deps=(), lane=None):
        J[tag] = dict(stage=stage, res=res, minutes=minutes, est=est, deps=list(deps), lane=lane,
                      text=script(tag.replace('_', '-'), res, minutes, body))

    # ---- A: S2 data (re-capture from the saved token sequences; no generation)
    add('a0_node_check', 'a1_s2_preflight', 'cpu', 60, 8, py([f'{P}/node_check.py']))
    add('a1_s2_pf', 'a1_s2_preflight', 'gpu16', 40, 10,
        py([f'{P}/s2_dense.py', '--preflight'], 20) + py([f'{P}/s2_half.py', '--preflight'], 15), [('afterok', 'a0_node_check')])
    add('a1_s2_pf_audit', 'a1_s2_preflight', 'cpu', 30, 3, py([f'{P}/audit_s2.py', '--stage', 'preflight']), [('afterok', 'a1_s2_pf')])
    # dense 16,384: paper record 5,010 s prefill+persistence on node08 (results/node08/cache/T1/summary.json)
    add('a2_dense', 'a2_s2_capture', 'gpu16', 240, 90, py([f'{P}/s2_dense.py'], 240))
    # half 16,384: paper record 3,326 s on one GPU; two shards
    for k in range(T.HALF_WORKERS):
        add(f'a2_half_w{k}', 'a2_s2_capture', 'gpu16', 120, 32, py([f'{P}/s2_half.py', '--worker', str(k), '--workers', str(T.HALF_WORKERS)], 120),
            [('afterok', 'a2_dense')])
    add('a2_audit', 'a2_s2_capture', 'cpu', 240, 75, py([f'{P}/audit_s2.py', '--stage', 'full']),
        [('afterok', f'a2_half_w{k}') for k in range(T.HALF_WORKERS)])
    # ---- B: fits
    core = [k for k, v in T.ARMS.items() if v['pair'] == 'T1' and not v.get('optional')]
    body = ''.join(torchrun([f'{P}/fit_phase2.py', '--arm', arm, '--preflight'], 15) for arm in core)
    add('b1_fit_pf', 'b1_fit_preflight', 'fit', 90, 25, body)
    add('b1_fit_pf_audit', 'b1_fit_preflight', 'cpu', 45, 8, py([f'{P}/audit_fit.py', '--stage', 'preflight']), [('afterok', 'b1_fit_pf')])
    order = sorted(core, key=lambda k: -T.ARMS[k]['est_fit'])
    load = [0] * fit_lanes
    lanes = [[] for _ in range(fit_lanes)]
    for arm in order:
        i = load.index(min(load))
        lanes[i].append(arm)
        load[i] += T.ARMS[arm]['est_fit']
    for i, lane in enumerate(lanes):
        prev = None
        for arm in lane:
            est = T.ARMS[arm]['est_fit']
            limit = max(45, int(2.5 * est))
            add(f'b2_fit_{arm}', 'b2_fit', 'fit', limit, est, torchrun([f'{P}/fit_phase2.py', '--arm', arm], limit),
                [('afterany', f'b2_fit_{prev}')] if prev else [], lane=f'fit{i}')
            add(f'b2_audit_{arm}', 'b2_fit', 'cpu', 45, 10, py([f'{P}/audit_fit.py', '--stage', 'full', '--arm', arm]),
                [('afterok', f'b2_fit_{arm}')])
            prev = arm
    # optional fits
    a = 'e10_mse32_lr1e-4'
    add('o1_fit_pf_mse32', 'o1_mse32_lr1e4_fit_preflight', 'fit', 20, 4, torchrun([f'{P}/fit_phase2.py', '--arm', a, '--preflight'], 15))
    add('o1_fit_pf_mse32_audit', 'o1_mse32_lr1e4_fit_preflight', 'cpu', 30, 3, py([f'{P}/audit_fit.py', '--stage', 'preflight', '--set', 'mse32']),
        [('afterok', 'o1_fit_pf_mse32')])
    add('o1_fit_mse32', 'o1_mse32_lr1e4_fit', 'fit', 45, 4, torchrun([f'{P}/fit_phase2.py', '--arm', a], 45))
    add('o1_audit_mse32', 'o1_mse32_lr1e4_fit', 'cpu', 45, 10, py([f'{P}/audit_fit.py', '--stage', 'full', '--arm', a]),
        [('afterok', 'o1_fit_mse32')])
    t4_pf = py([f'{P}/build_t4_manifests.py']) + ''.join(torchrun([f'{P}/fit_t4e6.py', '--arm', arm, '--preflight'], 15) for arm in T.T4_ARMS)
    add('o4_fit_pf_t4', 'o4_t4_fit_preflight', 'fit', 40, 6, t4_pf)
    add('o4_fit_pf_t4_audit', 'o4_t4_fit_preflight', 'cpu', 30, 3,
        py([f'{P}/audit_fit.py', '--stage', 'preflight', '--set', 't4']), [('afterok', 'o4_fit_pf_t4')])
    prev = None
    for arm in T.T4_ARMS:
        add(f'o4_fit_{arm}', 'o4_t4_fit', 'fit', 60, 18, torchrun([f'{P}/fit_t4e6.py', '--arm', arm], 60),
            [('afterany', f'o4_fit_{prev}')] if prev else [])
        add(f'o4_audit_{arm}', 'o4_t4_fit', 'cpu', 30, 5, py([f'{P}/audit_fit.py', '--stage', 'full', '--arm', arm, '--no-diagnostics']),
            [('afterok', f'o4_fit_{arm}')])
        prev = arm
    # ---- C: evaluation
    def eval_args(arm, task, r, preflight=False, dev=False):
        return [f'{P}/t1o_eval.py', '--arm', arm, '--task', task, '--timing-pass', str(r)] + \
               (['--preflight'] if preflight else []) + (['--cohort', 'dev'] if dev else [])

    eval_arms = core + ['native']
    for arm in eval_arms:
        add(f'c1_pf_{arm}', 'c1_eval_preflight', 'gpu8', 45, 9, ''.join(py(eval_args(arm, t, 0, preflight=True), 12) for t in T.TASKS))
    add('o1_pf_eval_mse32', 'o1_mse32_lr1e4_eval_preflight', 'gpu8', 45, 9,
        ''.join(py(eval_args('e10_mse32_lr1e-4', t, 0, preflight=True), 12) for t in T.TASKS))
    for arm in list(T.T4_ARMS) + ['native_t4']:
        add(f'o4_pf_{arm}', 'o4_t4_eval_preflight', 'gpu8', 45, 10, ''.join(py(eval_args(arm, t, 0, preflight=True), 12) for t in T.TASKS))
    for arm in T.E5_ARMS:
        for t in T.TASKS:
            est = max(4, round(EVAL_MIN['good'][t] / 4) + 3)
            add(f'c2_dev_{arm}_{t}', 'c2_eval_dev', 'gpu8', 30, est, py(eval_args(arm, t, 0, dev=True), 30))
    full = []
    for arm in eval_arms:
        passes = [0, 1, 2] if arm == 'native' else [0]
        if arm in T.E5_ARMS:
            continue
        for t in T.TASKS:
            for r in passes:
                full.append((f'c3_{arm}_{t}_p{r}', 'c3_eval_full', arm, t, r))
    for arm in T.E5_ARMS:
        for t in T.TASKS:
            full.append((f'c4_{arm}_{t}_p0', 'c4_e5_confirmation', arm, t, 0))
    for arm in T.E6_ARMS:
        for t in T.TASKS:
            for r in (1, 2):
                full.append((f'o2_{arm}_{t}_p{r}', 'o2_e6_extra_passes', arm, t, r))
    for t in T.TASKS:
        full.append((f'o1_eval_mse32_{t}_p0', 'o1_mse32_lr1e4_eval', 'e10_mse32_lr1e-4', t, 0))
        for arm in list(T.T4_ARMS) + ['native_t4']:
            full.append((f'o4_{arm}_{t}_p0', 'o4_t4_eval', arm, t, 0))
    for tag, stage, arm, t, r in full:
        est = EVAL_MIN[eval_kind(arm)][t]
        limit = max(45, int(2.5 * est))
        add(tag, stage, 'gpu8', limit, est, py(eval_args(arm, t, r), limit))
    # lanes for evaluation stages (computed per stage at submit time)
    for stage in sorted({j['stage'] for j in J.values() if j['res'] == 'gpu8'}):
        tags = sorted((t for t, j in J.items() if j['stage'] == stage), key=lambda t: (-J[t]['est'], t))
        load = [0] * eval_lanes
        last = [None] * eval_lanes
        for tag in tags:
            i = load.index(min(load))
            if last[i]:
                J[tag]['deps'].append(('afterany', last[i]))
            J[tag]['lane'] = f'eval{i}'
            last[i] = tag
            load[i] += J[tag]['est']
    return J


STAGE_DOC = {
    'a1_s2_preflight': ('A1: node check, bounded S2 captures (8 records each), audit.', 's2_preflight_authorized'),
    'a2_s2_capture': ('A2: full dense capture (16,384) -> 2 half-capture shards -> full audit.', 's2_capture_authorized'),
    'b1_fit_preflight': ('B1: 3-update preflight of every core T1 arm (one 2-GPU job) + audit.', 'fit_preflight_authorized'),
    'b2_fit': ('B2: all core fits (2 GPUs each, lanes chained afterany) + per-fit audits.', 'fit_authorized'),
    'c1_eval_preflight': ('C1: 8-prompt bounded evaluation preflights (4 tasks per job).', 'evaluation_preflight_authorized'),
    'c2_eval_dev': ('C2: E5 lambda dev runs (32 dev prompts x 4 tasks x 2 lambdas).', 'evaluation_dev_authorized'),
    'c3_eval_full': ('C3: full confirmation runs: native x3 passes, every core non-E5 arm pass 0.', 'evaluation_authorized'),
    'c4_e5_confirmation': ('C4: E5 confirmation runs; the submit script submits only data/e5_selection.json\'s arm.', 'evaluation_authorized'),
    'o1_mse32_lr1e4_fit_preflight': ('Optional: MSE-32 at LR 1e-4, 3-update preflight + audit (then release.py --stage fit_preflight --set mse32).', 'optional_mse32_lr1e4_authorized'),
    'o1_mse32_lr1e4_fit': ('Optional: MSE-32 at LR 1e-4 full fit + audit (completes the MSE-32 row).', 'optional_mse32_lr1e4_authorized'),
    'o1_mse32_lr1e4_eval_preflight': ('Optional: MSE-32 LR 1e-4 bounded evaluation preflight (then audit_eval.py --mse32-lr1e4).', 'optional_mse32_lr1e4_authorized'),
    'o1_mse32_lr1e4_eval': ('Optional: MSE-32 LR 1e-4 confirmation pass 0.', 'optional_mse32_lr1e4_authorized'),
    'o2_e6_extra_passes': ('Optional: E6 timing passes 1 and 2 (all three arms or none).', 'optional_e6_extra_passes_authorized'),
    'o4_t4_fit_preflight': ('Optional: T4 manifests + 2-update preflights + audit (after E3 B2 is released; then release.py --stage fit_preflight --set t4).', 'optional_t4_e6_authorized'),
    'o4_t4_fit': ('Optional: T4 Eq. 5 single-term full fits + audits.', 'optional_t4_e6_authorized'),
    'o4_t4_eval_preflight': ('Optional: T4 evaluation preflights.', 'optional_t4_e6_authorized'),
    'o4_t4_eval': ('Optional: T4 pass 0 (mapped arms + one native pass).', 'optional_t4_e6_authorized'),
}

HEAD = """#!/bin/bash
# {doc}  Flag(s): {flag}
# Run on the Turing login node from {turing} (holding jobs/ and this script) ONLY after the flag is true in the uploaded
# bundle and the previous gate's receipts are in validation/. Appends "<tag> <jobid>" to submitted_{stage}.txt.
# CHAIN=1 additionally applies dependencies on jobs of earlier stages recorded in submitted_*.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p {logs}
OUT=submitted_{stage}.txt; : >> "$OUT"
sub() {{ local tag=$1; shift; local id; id=$(sbatch --parsable "$@" jobs/$tag.sbatch); echo "$tag $id" | tee -a "$OUT" >&2; echo "$id"; }}
prior() {{ {{ cat submitted_*.txt 2>/dev/null || true; }} | awk -v t="$1" '$1==t{{print $2}}' | tail -1; }}
"""


def var(tag):
    return 'J_' + re.sub(r'\W', '_', tag)


def submit(stage, J):
    doc, flag = STAGE_DOC[stage]
    tags = [t for t in J if J[t]['stage'] == stage]
    done, ordered = set(), []
    while len(ordered) < len(tags):
        for t in tags:
            if t not in done and all(d not in tags or d in done for _, d in J[t]['deps']):
                ordered.append(t)
                done.add(t)
    lines = [HEAD.format(doc=doc, flag=flag, turing=T.TURING_DIR, logs=LOGS, stage=stage)]
    if stage == 'c4_e5_confirmation':
        lines.append(f'SEL=$(tar -xOf {T.BUNDLE} {P}/data/e5_selection.json | python3 -c "import json,sys;print(json.load(sys.stdin)[\'selected_arm\'])")\n'
                     'echo "E5 selected arm (from the uploaded bundle): $SEL" >&2\n')
    for t in ordered:
        inner = [(k, d) for k, d in J[t]['deps'] if d in tags]
        outer = [(k, d) for k, d in J[t]['deps'] if d not in tags]
        dep = ','.join(f'{k}:${{{var(d)}:-}}' for k, d in inner)
        guard = ''
        if stage == 'c4_e5_confirmation':
            arm = '_'.join(t.split('_')[1:-2])
            guard = f'if [ "$SEL" = "{arm}" ] || [ -n "${{SECOND_LAMBDA:-}}" ]; then '
        line = f'D="{dep}"; '
        if outer:
            line += 'if [ -n "${CHAIN:-}" ]; then ' + ' '.join(
                f'X=$(prior {d}); [ -n "$X" ] && D="${{D:+$D,}}{k}:$X";' for k, d in outer) + ' fi; '
        line += f'D=$(echo "$D" | sed -E \'s/(after[a-z]*:)(,|$)//g; s/,+/,/g; s/^,|,$//g\'); '
        line += f'{var(t)}=$(sub {t} ${{D:+--dependency=$D}})'
        lines.append((guard + line + ('; fi' if guard else '')) + '\n')
    return ''.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--node', default='node08')
    ap.add_argument('--fit-lanes', type=int, default=2)
    ap.add_argument('--eval-lanes', type=int, default=4)
    a = ap.parse_args()
    global NODE
    NODE = a.node
    if a.fit_lanes * 2 > 4 or a.eval_lanes > 4:
        raise SystemExit('at most 4 GPUs')
    J = jobs(a.fit_lanes, a.eval_lanes)
    out = PKG / 'jobs'
    out.mkdir(exist_ok=True)
    for old in out.glob('*.sbatch'):
        old.unlink()
    for tag, j in J.items():
        (out / f'{tag}.sbatch').write_text(j['text'])
    for old in PKG.glob('submit_*.sh'):
        old.unlink()
    for stage in STAGE_DOC:
        path = PKG / f'submit_{stage}.sh'
        path.write_text(submit(stage, J))
        path.chmod(0o755)
    plan = {t: {k: v for k, v in j.items() if k != 'text'} for t, j in J.items()}
    T.write(PKG / 'plan.json', plan)
    stages = {}
    for t, j in J.items():
        s = stages.setdefault(j['stage'], dict(jobs=0, gpu_jobs=0, expected_gpu_h=0.0, cap_gpu_h=0.0, flag=STAGE_DOC[j['stage']][1]))
        s['jobs'] += 1
        s['gpu_jobs'] += GPUS[j['res']] > 0
        s['expected_gpu_h'] += GPUS[j['res']] * j['est'] / 60
        s['cap_gpu_h'] += GPUS[j['res']] * j['minutes'] / 60
    core = [s for s in stages if not s.startswith('o')]
    total = dict(core_expected_gpu_h=round(sum(stages[s]['expected_gpu_h'] for s in core), 2),
                 core_cap_gpu_h=round(sum(stages[s]['cap_gpu_h'] for s in core), 2),
                 optional_expected_gpu_h=round(sum(v['expected_gpu_h'] for s, v in stages.items() if s.startswith('o')), 2),
                 optional_cap_gpu_h=round(sum(v['cap_gpu_h'] for s, v in stages.items() if s.startswith('o')), 2),
                 note='c4 counts both lambdas; only the selected one is submitted (subtract ~1 GPU-h). '
                      'Expected = recorded wall times; cap = GPUs x time limit (the reservation).')
    for v in stages.values():
        v['expected_gpu_h'] = round(v['expected_gpu_h'], 2)
        v['cap_gpu_h'] = round(v['cap_gpu_h'], 2)
    T.write(PKG / 'schedule.json', dict(stages=stages, total=total, node=a.node, fit_lanes=a.fit_lanes, eval_lanes=a.eval_lanes))
    print(json.dumps(total, indent=1))
    for s, v in stages.items():
        print(f"{s:<24} jobs={v['jobs']:<3} expected={v['expected_gpu_h']:>6.2f} cap={v['cap_gpu_h']:>6.2f}  {v['flag']}")


if __name__ == '__main__':
    main()
