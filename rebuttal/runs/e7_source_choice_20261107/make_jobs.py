#!/usr/bin/env python3
"""Render Slurm scripts, lane plans and submit scripts for one E7 stage (renders only; submits nothing).

  python3 -B make_jobs.py --stage {stage,a1,a2,a3,a4,a5,b1,b2,p,c1,c2,o1,o2,all} [--lanes 4] [--node node08] [--tasks math,gsm]

  stage  CPU  stage_llama3b.py (only if P-E7-1 finds Llama-3.2-3B missing)                   G0
  a1     GPU  generate preflight (6 prompts) -> capture preflight T3, T5                        G1
  a2     GPU  generate full (16,384 Llama-3.2-3B rollouts) + one resumable second wave         G2
  a3     CPU  T5 alignment preflight (4 records)                                               G3
  a4     CPU  T5 alignment full (16 shards x 2 cores)                                          G4
  a5     GPU  capture T3 (Llama-3.2-3B + Llama-3.1-8B), capture T5 (Llama-3.2-3B + Qwen3-4B)    G5
  b1     GPU  per pair: manifest + 2-update fit preflight + snapshot watcher; then CPU proxy preflight   G6
  b2     GPU  per pair: manifest + full fit (6,144 updates) + snapshot watcher (2 GPUs each)    G7
  p      CPU  e7_proxy.py -> proxy/proxies.json (prediction locked by validation/proxy_release.json)   G8
  c1     GPU  6 bounded evaluator preflights (T5 x 4 workloads, T3 x math/chat)               G9
  c2     GPU  8 full evaluations, one timing pass (needs proxy_release.json)                   G10
  o1     GPU  optional AR Llama-3.2-3B, 4 workloads, 1 pass                                    O1
  o2     GPU  optional passes 1-2 for both pairs on tied workloads (--tasks)                   O2
Resources: fits 2 GPUs/16 CPUs/128G; GPU jobs 1 GPU/8 CPUs/64G; CPU jobs 2 CPUs/16G. Every job extracts the bundle and
runs node_check.py under the shared lock. Limits ~2.5x expected (README section 6).

Amendment A1 (2026-11-11, operational, before any E7 output):
  * bundles: a versioned base bundle (node_stage builder members + import-closure check) and a small versioned state
    bundle (this package's files without data/frozen) in E.BUNDLE_DIR; every job checks both sha256 (pinned in the sbatch),
    extracts base then state under the shared lock, then checks required_files.sha256 (every package file) under the lock
    with retries. --bundle-version NN selects dist/bundle_vNN.json (written by make_bundle.py).
  * CPU jobs 2 CPUs/15G (u22 MaxMemPerCPU 8000M). Logs in E.LOGS (rebuttal/logs/e7).
  * renders into jobs_run/<stage>[_<tag>]/ (never overwrites or removes anything; the original jobs/ stays as prepared).
  * new stages: cfp (closed-form preflight, both pairs), a2 = --gen-shards concurrent generation shards + CPU finalize,
    a4 with --align-shards, a5T3 / a5T5 = --capture-shards concurrent capture shards + the unchanged full capture
    (resume; writes the canonical summary), cfT3 / cfT5 (closed-form proxy, full).
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

P = E.REL
# expected minutes (README 6): mapped generation seconds per 128 prompts -- T3 = paper P2R standalone (363.6/169.6/379.4/594.9),
# T5 = 0.75 x the paper's T4 mapped passes (643/296/619/1,113; smaller target, same bridge) -- + 2.5 min load/warmup;
# AR = paper T3 AR runs (963.6/368.9/706.8/1,031.1 s)
EVAL_EST = {('T3', 'math'): 8.6, ('T3', 'gsm'): 5.3, ('T3', 'code'): 8.8, ('T3', 'chat'): 12.4,
            ('T5', 'math'): 10.5, ('T5', 'gsm'): 6.2, ('T5', 'code'): 10.2, ('T5', 'chat'): 16.4}
AR_EST = {'math': 18.6, 'gsm': 8.6, 'code': 14.3, 'chat': 19.7}
SHARDS = 16


def limit(est, floor=20):
    return max(floor, int(5 * -(-2.5 * est // 5)))


def J(name, cmds, est, lim, gpus, role, pair=None, after=(), online=False, background=None, torchrun=False, pre=()):
    cpus, mem = {0: (2, '15G'), 1: (8, '64G'), 2: (16, '128G')}[gpus]
    return dict(name=name, cmds=cmds, est=est, limit=lim, gpus=gpus, cpus=cpus, mem=mem, role=role, pair=pair, after=list(after),
                online=online, background=background, torchrun=torchrun, pre=list(pre), post=[])


OPTS = dict(gen_shards=4, align_shards=16, capture_shards=2, attempt=1)   # A1 operational knobs (set by main)


def stage_jobs(stage, tasks):
    jobs = []
    if stage == 'stage':
        jobs.append(J('stage_llama3b', [[f'{P}/stage_llama3b.py']], 20, 90, 0, 'stage', online=True))
    elif stage == 'a1':
        jobs.append(J('gen_preflight', [[f'{P}/e7_collect.py', '--stage', 'generate', '--preflight']], 6, 30, 1, 'generate'))
        for p in E.PAIRS:
            jobs.append(J(f'cap_preflight_{p}', [[f'{P}/e7_collect.py', '--stage', 'capture', '--pair', p, '--preflight']], 5, 30, 1,
                          'capture', p, after=['gen_preflight']))
        jobs.append(J('paper_t3_render', [[f'{P}/check_paper_t3_render.py']], 5, 30, 0, 'stage'))   # A1.5 (G1 gate)
    elif stage == 'a2':   # A1: N concurrent shards (staggered 45 s so only one engine compiles/writes the warm cache at a time) + finalize
        n = OPTS['gen_shards']
        names = []
        for k in range(n):
            est = 165 / n + 3
            jobs.append(J(f'gen_s{k:02d}', [[f'{P}/e7_collect.py', '--stage', 'generate', '--shard-index', str(k), '--shard-count', str(n)]], est,
                          limit(est, 60), 1, 'generate', pre=[f'sleep {45 * k}']))
            names.append(f'gen_s{k:02d}')
        jobs.append(J('gen_finalize', [[f'{P}/e7_collect.py', '--stage', 'finalize_generation', '--shard-count', str(n)]], 5, 30, 0, 'stage', after=names))
        jobs.append(J('paper_t3_overlap', [[f'{P}/check_paper_t3_render.py', '--responses']], 5, 30, 0, 'stage', after=['gen_finalize']))   # A1.5 (report)
    elif stage == 'cfp':  # A1: closed-form preflight on each pair's 5 G1 capture-preflight records
        for p in E.PAIRS:
            jobs.append(J(f'cfp_{p}', [[f'{P}/e7_closed_form.py', '--pair', p, '--preflight', '--attempt', str(OPTS['attempt'])]], 4, 30, 1, 'capture', p))
    elif stage in ('cfT3', 'cfT5', 'cfT6'):  # A1: closed-form proxy on the pair's 16,384 fitting records
        p = stage[2:]
        jobs.append(J(f'cf_{p}', [[f'{P}/build_manifest.py', '--pair', p], [f'{P}/e7_closed_form.py', '--pair', p, '--attempt', str(OPTS['attempt'])]],
                      45, 150, 1, 'capture', p))
    elif stage == 'r9T6':   # Amendment A3: relay the shared rollouts + T5 alignment memo node08 -> node09 (CPU)
        jobs.append(J('relay_T6', [[f'{P}/e7b_relay.py']], 15, 60, 0, 'stage'))
    elif stage == 'pT6':    # Amendment A3: T6 proxies (CPU)
        jobs.append(J('proxy_T6', [[f'{P}/e7_proxy.py', '--pair', 'T6']], 20, 90, 0, 'proxy'))
    elif stage in ('c1T6', 'c2T6'):   # Amendment A3: T6 evaluator preflights / full evaluations (pass 0 only)
        for t in E.TASKS:
            args = [f'{P}/e7_eval.py', '--pair', 'T6', '--task', t, '--method', 'mapped', '--checkpoint', E.export_rel('T6'),
                    '--temperature', '0', '--timing-pass', '0'] + (['--preflight'] if stage == 'c1T6' else [])
            est = 3 if stage == 'c1T6' else EVAL_EST[('T5', t)]
            jobs.append(J(f"{'evpf' if stage == 'c1T6' else 'ev'}_T6_{t}_p0", [args], est, 20 if stage == 'c1T6' else limit(est), 1, 'eval', 'T6'))
    elif stage in ('a5T3', 'a5T5', 'a5T6'):  # A1: capture shards + the unchanged full capture (resume) that writes the canonical summary
        p, n = stage[2:], OPTS['capture_shards']
        names = []
        for k in range(n):
            est = {'T3': 93, 'T5': 71, 'T6': 95}[p] / n + 3
            jobs.append(J(f'cap_{p}_s{k:02d}', [[f'{P}/e7_collect.py', '--stage', 'capture', '--pair', p, '--shard-index', str(k), '--shard-count', str(n)]],
                          est, limit(est, 60), 1, 'capture', p))
            names.append(f'cap_{p}_s{k:02d}')
        jobs.append(J(f'cap_{p}_final', [[f'{P}/e7_collect.py', '--stage', 'capture', '--pair', p]], 10, 60, 1, 'capture', p, after=names))
    elif stage == 'a3':
        jobs.append(J('align_preflight', [[f'{P}/e7_align.py', '--stage', 'preflight', '--workers', '2']], 5, 30, 0, 'align', 'T5'))
    elif stage == 'a4x':  # A1 (17:41): selected shards of the SAME --align-shards split, 8 workers in a 1-GPU allocation (CPU only)
        n = OPTS['align_shards']
        for k in OPTS['align_only']:
            est = 90 * 16 / n / 4
            jobs.append(J(f'align8w_s{k:02d}', [[f'{P}/e7_align.py', '--stage', 'full', '--shard-index', str(k), '--shard-count', str(n),
                                                  '--workers', '8']], est, limit(est, 60), 1, 'align', 'T5'))
    elif stage == 'a4':
        n = OPTS['align_shards']
        for k in range(n):
            est = 90 * 16 / n
            jobs.append(J(f'align_s{k:02d}', [[f'{P}/e7_align.py', '--stage', 'full', '--shard-index', str(k), '--shard-count', str(n),
                                                '--workers', '2']], est, limit(est, 120), 0, 'align', 'T5'))
    elif stage == 'a5':
        jobs.append(J('capture_T3', [[f'{P}/e7_collect.py', '--stage', 'capture', '--pair', 'T3']], 93, 240, 1, 'capture', 'T3'))
        jobs.append(J('capture_T5', [[f'{P}/e7_collect.py', '--stage', 'capture', '--pair', 'T5']], 71, 180, 1, 'capture', 'T5'))
    elif stage in ('b1', 'b2'):
        pre = stage == 'b1'
        for p in E.PAIRS:
            man = f'{P}/manifests/{p}_{E.SUBSET}.json'
            fit = [f'{P}/e7_fit.py', '--manifest', man] + (['--preflight'] if pre else [])
            watch = [f'{P}/snapshot_watch.py', '--pair', p] + (['--preflight'] if pre else [])
            est = 3 if pre else {'T3': 23, 'T5': 19}[p]
            jobs.append(J(f"fit_{'preflight_' if pre else ''}{p}", [[f'{P}/build_manifest.py', '--pair', p], fit], est, 30 if pre else 60, 2,
                          'fit', p, background=watch, torchrun=True))
        if pre:
            jobs.append(J('proxy_preflight', [[f'{P}/e7_proxy.py', '--preflight']], 5, 30, 0, 'proxy', after=[f'fit_preflight_{p}' for p in E.PAIRS]))
    elif stage in ('b1T3', 'b1T5', 'b2T3', 'b2T5', 'b1T6', 'b2T6'):   # A1: per-pair fit gates (same jobs as b1/b2, one pair); T6: A3
        pre, p = stage.startswith('b1'), stage[2:]
        man = f'{P}/manifests/{p}_{E.SUBSET}.json'
        fit = [f'{P}/e7_fit.py', '--manifest', man] + (['--preflight'] if pre else [])
        watch = [f'{P}/snapshot_watch.py', '--pair', p] + (['--preflight'] if pre else [])
        est = 3 if pre else {'T3': 23, 'T5': 19, 'T6': 23}[p]
        jobs.append(J(f"fit_{'preflight_' if pre else ''}{p}", [[f'{P}/build_manifest.py', '--pair', p], fit], est, 30 if pre else 60, 2,
                      'fit', p, background=watch, torchrun=True))
    elif stage == 'pp':   # A1: proxy preflight alone (after both per-pair fit preflights and the closed-form preflight)
        jobs.append(J('proxy_preflight', [[f'{P}/e7_proxy.py', '--preflight']], 5, 30, 0, 'proxy'))
    elif stage == 'p':
        jobs.append(J('proxy', [[f'{P}/e7_proxy.py']], 40, 120, 0, 'proxy'))
    elif stage in ('c1', 'c2', 'o2'):
        passes = [0] if stage != 'o2' else [1, 2]
        for p in E.PAIRS:
            # c1: every workload for the new bridge pair T5; T3 (no bridge, the T1/T2 code path) on math and chat
            todo = tasks if stage == 'o2' else (('math', 'chat') if (stage == 'c1' and p == 'T3') else E.TASKS)
            for t in todo:
                for r in passes:
                    args = [f'{P}/e7_eval.py', '--pair', p, '--task', t, '--method', 'mapped', '--checkpoint', E.export_rel(p),
                            '--temperature', '0', '--timing-pass', str(r)] + (['--preflight'] if stage == 'c1' else [])
                    est = 3 if stage == 'c1' else EVAL_EST[(p, t)]
                    jobs.append(J(f"{'evpf' if stage == 'c1' else 'ev'}_{p}_{t}_p{r}", [args], est, 20 if stage == 'c1' else limit(est), 1, 'eval', p))
    elif stage == 'o1':
        for t in E.TASKS:
            args = [f'{P}/e7_eval.py', '--pair', 'T3', '--task', t, '--method', 'ar', '--temperature', '0', '--timing-pass', '0']
            jobs.append(J(f'ar_{t}', [args], AR_EST[t], limit(AR_EST[t]), 1, 'eval', 'T3'))
    else:
        raise SystemExit(stage)
    return jobs


def bundle_lines(bundle):
    """A1: pinned base + state bundles: sha256 checked, extracted under the lock, then every package file checked."""
    if bundle is None:   # legacy single bundle (as prepared)
        return [f'flock {E.LOCK} tar -xf {E.BUNDLE} -C {E.NODE_ROOT}', f'export E7_BUNDLE_SHA256=$(sha256sum {E.BUNDLE} | cut -c1-64)']
    b, st = f"{E.BUNDLE_DIR}/{bundle['base']}", f"{E.BUNDLE_DIR}/{bundle['state']}"
    req = f'{P}/required_files.sha256'
    # extraction of base + state and the required-files check run inside ONE lock hold, so a job using another bundle version
    # cannot interleave (A1, 2026-11-11 17:31); retried as in the X7 pattern
    return [f'echo "{bundle["base_sha256"]}  {b}" | sha256sum --quiet -c -', f'echo "{bundle["state_sha256"]}  {st}" | sha256sum --quiet -c -',
            f'for i in 1 2 3 4 5 6; do if flock {E.LOCK} bash -c "tar -xf {b} -C {E.NODE_ROOT} && tar -xf {st} -C {E.NODE_ROOT} && '
            f'sha256sum --quiet -c {req}"; then break; fi; '
            f'if [ "$i" -eq 6 ]; then echo REQUIRED_FILES_CHECK_FAILED; exit 1; fi; sleep 20; done',
            f'export E7_BUNDLE_SHA256={bundle["base_sha256"]}+{bundle["state_sha256"]} E7_BUNDLE_VERSION={bundle["version"]}',
            'echo "E7 bundle $E7_BUNDLE_VERSION $E7_BUNDLE_SHA256 host $(hostname) job ${SLURM_JOB_ID}"']


def sbatch(j, node, bundle=None):
    lines = ['#!/bin/bash', f"#SBATCH --job-name=e7-{j['name']}", '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
             '#SBATCH --qos=high', f'#SBATCH --nodelist={node}']
    if j['gpus']:
        lines.append(f"#SBATCH --gres=gpu:{j['gpus']}")
    lines += [f"#SBATCH --cpus-per-task={j['cpus']}", f"#SBATCH --mem={j['mem']}", f"#SBATCH --time={j['limit']}",
              '#SBATCH --signal=USR1@120' if j['torchrun'] else '#SBATCH --signal=TERM@60',
              f'#SBATCH --output={E.LOGS}/%x-%j.out', f'#SBATCH --error={E.LOGS}/%x-%j.err',
              'set -euo pipefail'] + list(j.get('pre', [])) + [f'cd {E.NODE_ROOT}'] + bundle_lines(bundle) + [
              'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false',
              f"export OMP_NUM_THREADS={2 if not j['gpus'] else 4} MKL_NUM_THREADS={2 if not j['gpus'] else 4}"]
    if j['gpus']:
        lines.append('nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader || true')
    if j['online']:
        lines.append('unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE')
    if node == 'node09' and j['role'] == 'eval':   # Amendment A2: relay the released export(s) from node08 (sha256-checked, never overwrite)
        lines.append('relay() { f=$1; s=$2; if [ ! -f "$f" ]; then mkdir -p "$(dirname "$f")"; ssh -o BatchMode=yes node08 cat '
                     f'"{E.NODE_ROOT}/$f" > "$f.relay.$SLURM_JOB_ID"; echo "$s  $f.relay.$SLURM_JOB_ID" | sha256sum -c - && mv -n "$f.relay.$SLURM_JOB_ID" "$f"; fi; '
                     'echo "$s  $f" | sha256sum -c -; }')
        for p in E.PAIRS:
            rel = HERE / 'validation' / f'export_{p}_release.json'
            if rel.exists():
                lines.append(f"relay {E.export_rel(p)} {json.loads(rel.read_text())['export_sha256']}")
    check = [E.PY, f'{P}/node_check.py', '--role', j['role']] + (['--pair', j['pair']] if j['pair'] else [])
    lines.append(f'flock {E.LOCK} {shlex.join(check)}')
    budget = max(60, j['limit'] * 60 - 150)
    if j['background']:
        lines.append(f"{shlex.join([E.PY] + j['background'])} > {E.LOGS}/{j['name']}-watch-$SLURM_JOB_ID.log 2>&1 &")
        lines.append('WATCH=$!')
    for k, args in enumerate(j['cmds']):
        cmd = [E.PY] + (['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2'] if j['torchrun'] and k == len(j['cmds']) - 1 else []) + args
        lines.append(f'timeout --signal=TERM {budget} {shlex.join(cmd)}')
    if j['background']:
        lines.append('wait $WATCH')
    return '\n'.join(lines) + '\n'


def plan(jobs, lanes):
    out = []
    for gpus, n in ((2, max(1, lanes // 2)), (1, lanes), (0, OPTS.get('cpu_lanes', 24))):   # A1: CPU shards all concurrent (was 8)
        group = [j for j in jobs if j['gpus'] == gpus and not j['after']]
        chains, load = [[] for _ in range(n)], [0.0] * n
        for j in sorted(group, key=lambda x: (-x['est'], x['name'])):
            i = load.index(min(load)); chains[i].append(j['name']); load[i] += j['est']
        out.append(dict(gpus_per_job=gpus, lanes=[c for c in chains if c], wall_minutes=max(load) if group else 0.0))
    return out


def submit_script(tag, jobs, lanes_plan):
    lines = ['#!/bin/bash', f'# Submit E7 {tag} from the Turing login node. Renders only; check the README gate first.',
             '# AFTER=<jobid> makes the first job of every lane wait for that job (afterok).',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {E.LOGS}',
             f'OUT=submitted_{tag}.txt; if [ -e "$OUT" ]; then echo "$OUT exists: already submitted"; exit 1; fi; : > "$OUT"', 'declare -A ID']
    done = set()
    for group in lanes_plan:
        for i, lane in enumerate(group['lanes']):
            lines.append(f"prev=\"\"  # lane {i} ({group['gpus_per_job']}-GPU jobs)")
            for k, name in enumerate(lane):
                lines.append('dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"' if k == 0 else 'dep="--dependency=afterany:$prev"')
                lines.append(f'prev=$(sbatch --parsable $dep {tag}/{name}.sbatch); ID[{name}]=$prev; echo "{name} $prev" | tee -a "$OUT"')
                done.add(name)
    rest = [j for j in jobs if j['name'] not in done]
    while rest:
        progressed = False
        for j in list(rest):
            if all(d in done for d in j['after']):
                kind = j.get('dep', 'afterok')
                dep = (f' --dependency={kind}:' + ':'.join('${ID[%s]}' % d for d in j['after'])) if j['after'] else ''
                lines.append(f'id=$(sbatch --parsable{dep} {tag}/{j["name"]}.sbatch); ID[{j["name"]}]=$id; echo "{j["name"]} $id" | tee -a "$OUT"')
                done.add(j['name']); rest.remove(j); progressed = True
        assert progressed, [j['name'] for j in rest]
    return '\n'.join(lines) + '\n'


def render(stage, node, lanes, tasks, bundle=None, tag=''):
    """A1: renders into jobs_run/<stage>[_<tag>]/ and refuses an existing folder (nothing is overwritten or removed)."""
    jobs = stage_jobs(stage, tasks)
    names = [j['name'] for j in jobs]
    assert len(names) == len(set(names))
    name = stage + (f'_{tag}' if tag else '')
    root = HERE / 'jobs_run' / name
    if root.exists():
        raise SystemExit(f'{root} exists; choose a new --tag')
    out = root / stage
    out.mkdir(parents=True)
    for j in jobs:
        assert j['gpus'] or (j['cpus'] <= 2 and j['mem'] == '15G')
        (out / f"{j['name']}.sbatch").write_text(sbatch(j, node, bundle))
    lp = plan(jobs, lanes)
    sub = root / f'submit_{stage}.sh'
    sub.write_text(submit_script(stage, jobs, lp)); sub.chmod(0o755)
    sched = dict(stage=stage, node=node, lanes=lanes, tasks=tasks, jobs=len(jobs), gpu_jobs=sum(1 for j in jobs if j['gpus']),
                 cpu_jobs=sum(1 for j in jobs if not j['gpus']), estimated_gpu_hours=round(sum(j['est'] * j['gpus'] for j in jobs) / 60, 2),
                 time_limit_envelope_gpu_hours=round(sum(j['limit'] * j['gpus'] for j in jobs) / 60, 2),
                 cpu_core_hours=round(sum(j['est'] * j['cpus'] for j in jobs if not j['gpus']) / 60, 1),
                 lane_plan=lp, job_table=[{k: j[k] for k in ('name', 'est', 'limit', 'gpus', 'cpus', 'mem', 'after')} for j in jobs])
    sched['bundle'] = bundle
    (root / f'schedule_{stage}.json').write_text(json.dumps(sched, indent=1) + '\n')
    return sched


STAGES = ['r9T6', 'a5T6', 'cfT6', 'b1T6', 'b2T6', 'pT6', 'c1T6', 'c2T6', 'stage', 'a1', 'cfp', 'a2', 'a3', 'a4', 'a4x', 'a5', 'a5T3', 'a5T5', 'cfT3', 'cfT5', 'b1', 'b2', 'b1T3', 'b1T5', 'b2T3', 'b2T5', 'pp', 'p', 'c1', 'c2', 'o1', 'o2']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=STAGES)
    ap.add_argument('--node', default='node08')
    ap.add_argument('--lanes', type=int, default=4)
    ap.add_argument('--tasks', default='math,gsm,code,chat', help='o2 only: workloads within the tie band after pass 0')
    ap.add_argument('--bundle-version', required=True, help='A1: NN of dist/bundle_vNN.json (make_bundle.py)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--gen-shards', type=int, default=4)
    ap.add_argument('--align-shards', type=int, default=16)
    ap.add_argument('--capture-shards', type=int, default=2)
    ap.add_argument('--attempt', type=int, default=1)
    ap.add_argument('--align-only', default='')
    a = ap.parse_args()
    assert 1 <= a.lanes <= 4 and 1 <= a.gen_shards <= 4 and 1 <= a.capture_shards <= 4 and 1 <= a.align_shards <= 24
    OPTS.update(gen_shards=a.gen_shards, align_shards=a.align_shards, capture_shards=a.capture_shards, attempt=a.attempt,
                align_only=[int(x) for x in a.align_only.split(',') if x])
    bundle = json.loads((HERE / 'dist' / f'bundle_v{int(a.bundle_version):02d}.json').read_text())
    tasks = [t for t in a.tasks.split(',') if t]
    assert set(tasks) <= set(E.TASKS)
    stages = [a.stage]
    core = 0.0
    for s in stages:
        sched = render(s, a.node, a.lanes, tasks, bundle, a.tag)
        if s not in ('o1', 'o2', 'stage'):
            core += sched['estimated_gpu_hours']
        print(f"{s:6s} jobs={sched['jobs']:3d} est={sched['estimated_gpu_hours']:5.2f} GPU-h  limits={sched['time_limit_envelope_gpu_hours']:6.2f}"
              f"  cpu={sched['cpu_core_hours']} core-h")


if __name__ == '__main__':
    main()
