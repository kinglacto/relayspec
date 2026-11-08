#!/usr/bin/env python3
"""Render Slurm scripts, lane plans and submit scripts for ONE L7 stage and part (renders only; submits nothing).

  python3 -B make_jobs.py --stage {stage,gate1,capture,fitgate,fit,eval,o3_kicad_passes,all} --part {A,B} [--lanes 4]
                          [--o1] [--o2]

Parts: A = GSM8K (math) + NanoCoder; B = KiCad (flag kicad_authorized). Stages (README section 6):
  stage     CPU: l7_stage.py (EAGLE venv from the original wheels, EAGLE-3 weights @ fd331e59, gate ids, Table 13 seed-42
            exports; part A only) and l7_sources.py per domain
  gate1     part A: repro job (l7_loadcheck + Table 13 math/NanoCoder exports re-evaluated, pass 0) + capture gates;
            part B: KiCad capture gate
  capture   full EAGLE capture per domain (1 GPU, main venv)
  fitgate   per domain: maps gate fit + evaluator preflight, LoRA gate fit + evaluator preflight (1 GPU, EAGLE venv),
            then CPU export audits of both gate exports
  fit       per arm x domain (2 GPUs, EAGLE venv) + CPU export audit
  eval      per arm x domain x pass x worker (1 GPU, EAGLE venv): math/NanoCoder passes 0-2 (Table 13), KiCad pass 0
  o3_kicad_passes  KiCad passes 1-2 per arm (optional O3)
Arms: maps, lora_r128 (+ --o1 lora_r302; --o2 arms bound in validation/o2_lr_binding.json).
Resources: fits 2 GPUs/16 CPUs/128G; GPU jobs 1 GPU/8 CPUs/64G; CPU jobs 2 CPUs/16G (u22 bills >2 CPUs as a GPU).
Every job extracts the bundle and runs node_check.py under the extraction lock. Limits ~2.5x expected (resumable).
"""
import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l7 as C  # noqa: E402

P = C.REL
EAGLE_ENV = 'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1'
MAIN_ENV = 'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1'
# expected minutes (README section 7): paper seed-42 fits 164/184/1,149 s (+3 min load/export); paper generation seconds
# per 128 prompts maps 162/234/4,187 (math/NanoCoder/KiCad, cap 8,192 for KiCad), unadapted 269/336/8,518; +2 min load
FIT_EST = {'maps': {'math': 6.5, 'nanocoder': 7, 'kicad': 22}, 'lora_r128': {'math': 7, 'nanocoder': 8, 'kicad': 24},
           'lora_r302': {'math': 8, 'nanocoder': 9, 'kicad': 27}}
FIT_LIMIT = {'math': 20, 'nanocoder': 25, 'kicad': 60}
EVAL_EST = {'maps': {'math': 5, 'nanocoder': 6, 'kicad': 37}, 'lora': {'math': 5.5, 'nanocoder': 6.5, 'kicad': 45}}
EVAL_LIMIT = {'math': 20, 'nanocoder': 20, 'kicad': 180}   # KiCad worker at unadapted speed: 8,518 s / 2 = 71 min


def sbatch(j, node):
    lines = ['#!/bin/bash', f"#SBATCH --job-name=l7-{j['name']}", '#SBATCH --account=priyesh.shukla', '#SBATCH --partition=u22',
             '#SBATCH --qos=high', f'#SBATCH --nodelist={node}']
    if j['gpus']:
        lines.append(f"#SBATCH --gres=gpu:{j['gpus']}")
    lines += [f"#SBATCH --cpus-per-task={j['cpus']}", f"#SBATCH --mem={j['mem']}", f"#SBATCH --time={j['limit']}",
              f'#SBATCH --output={C.LOGS}/%x-%j.out', f'#SBATCH --error={C.LOGS}/%x-%j.err']
    check = [C.PY, f'{P}/node_check.py', '--role', j['role']] + (['--domain', j['domain']] if j['domain'] else [])
    lines += ['set -euo pipefail', f'cd {C.NODE_ROOT}', f'flock {C.LOCK} tar -xf {C.BUNDLE} -C {C.NODE_ROOT}',
              f'test -f {C.NODE_ROOT}/model_staging/rebuttal_stage_receipt.json',
              f'test -f {C.NODE_ROOT}/model_staging/l1_stage_receipt.json',
              f'export L7_BUNDLE_SHA256=$(sha256sum {C.BUNDLE} | cut -c1-64)',
              EAGLE_ENV if j['env'] == 'eagle' else MAIN_ENV]
    if j['online']:
        lines.append('unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE')
    lines.append(f'flock {C.LOCK} {shlex.join(check)}')
    budget = max(60, j['limit'] * 60 - 90)
    for k, (env, args) in enumerate(j['cmds']):
        py = C.EAGLE_PY if env == 'eagle' else C.PY
        cmd = [py] + (['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2'] if j['gpus'] == 2 else []) + args
        lines.append(('exec ' if k == len(j['cmds']) - 1 else '') + f'timeout --signal=TERM {budget} {shlex.join(cmd)}')
    return '\n'.join(lines) + '\n'


def J(name, cmds, est, limit, gpus, role, domain=None, after=(), online=False):
    cpus, mem = {0: (2, '16G'), 1: (8, '64G'), 2: (16, '128G')}[gpus]
    env = 'eagle' if any(e == 'eagle' for e, _ in cmds) else 'main'
    return dict(name=name, cmds=cmds, est=est, limit=limit, gpus=gpus, cpus=cpus, mem=mem, role=role, domain=domain,
                after=list(after), online=online, env=env)


def pairs(doms, o1, o2):
    """(arm id, domain) pairs of a part: core maps + lora_r128; O1 lora_r302; O2 pairs bound from L1's selection."""
    out = [(aid, d) for aid in ['maps', 'lora_r128'] + (['lora_r302'] if o1 else []) for d in doms]
    if o2:
        f = HERE / 'validation/o2_lr_binding.json'
        if not f.exists():
            raise SystemExit('validation/o2_lr_binding.json missing: run audit.py --stage bind_o2 after L1 selection')
        out += [tuple(x) for x in C.read(f)['pairs'] if x[1] in doms]
    return out


def eval_jobs(aid, d, passes):
    kind = 'maps' if C.base_arm(aid) == 'maps' else 'lora'
    out = []
    for p in passes:
        for w in range(C.WORKERS[d]):
            args = [f'{P}/l7_evaluate.py', '--arm', aid, '--domain', d, '--timing-pass', str(p), '--worker', str(w),
                    '--workers', str(C.WORKERS[d])]
            out.append(J(f'ev_{aid}_{d}_p{p}_w{w}', [('eagle', args)], EVAL_EST[kind][d], EVAL_LIMIT[d], 1, 'eval', d))
    return out


def stage_jobs(stage, part, o1, o2):
    doms = C.STAGE_A if part == 'A' else C.STAGE_B
    jobs = []
    if stage == 'stage':
        if part == 'A':
            jobs.append(J('stage_env', [('main', [f'{P}/l7_stage.py'])], 20, 60, 0, 'stage', online=True))
        for d in doms:
            jobs.append(J(f'sources_{d}', [('main', [f'{P}/l7_sources.py', '--domain', d])], 30 if d == 'kicad' else 10,
                          90 if d == 'kicad' else 45, 0, 'sources', d))
    elif stage == 'gate1':
        if part == 'A':
            cmds = [('eagle', [f'{P}/l7_loadcheck.py'])] + [('eagle', [f'{P}/l7_evaluate.py', '--arm', 'seed42', '--domain', d,
                                                                       '--timing-pass', '0', '--worker', '0', '--workers', '1'])
                                                             for d in ('math', 'nanocoder')]
            jobs.append(J('repro', cmds, 17, 45, 1, 'eval', 'math'))
        for d in doms:
            jobs.append(J(f'capgate_{d}', [('main', [f'{P}/l7_capture.py', '--domain', d, '--gate'])], 8, 25, 1, 'capture', d))
    elif stage == 'capture':
        for d in doms:
            jobs.append(J(f'capture_{d}', [('main', [f'{P}/l7_capture.py', '--domain', d])], {'math': 11, 'nanocoder': 12, 'kicad': 70}[d],
                          {'math': 45, 'nanocoder': 45, 'kicad': 180}[d], 1, 'capture', d))
    elif stage == 'fitgate':
        for d in doms:
            cmds = []
            for aid in ('maps', 'lora_r128'):
                cmds += [('eagle', [f'{P}/l7_train.py', '--arm', aid, '--domain', d, '--gate']),
                         ('eagle', [f'{P}/l7_evaluate.py', '--arm', aid, '--domain', d, '--preflight'])]
            jobs.append(J(f'fitgate_{d}', cmds, 18 if d == 'kicad' else 16, 50 if d == 'kicad' else 45, 1, 'train', d))
            for aid in ('maps', 'lora_r128'):
                jobs.append(J(f'auditgate_{aid}_{d}', [('main', [f'{P}/l7_export_audit.py', '--arm', aid, '--domain', d, '--gate'])],
                              4, 20, 0, 'export', d, after=[f'fitgate_{d}']))
    elif stage == 'fit':
        for aid, d in pairs(doms, o1, o2):
            est = FIT_EST.get(C.base_arm(aid), FIT_EST['lora_r128'])[d]
            jobs.append(J(f'fit_{aid}_{d}', [('eagle', [f'{P}/l7_train.py', '--arm', aid, '--domain', d])], est, FIT_LIMIT[d], 2, 'train', d))
            jobs.append(J(f'audit_{aid}_{d}', [('main', [f'{P}/l7_export_audit.py', '--arm', aid, '--domain', d])], 6, 30, 0,
                          'export', d, after=[f'fit_{aid}_{d}']))
    elif stage == 'eval':
        for aid, d in pairs(doms, o1, o2):
            jobs += eval_jobs(aid, d, C.PASSES[d])
    elif stage == 'o3_kicad_passes':
        assert part == 'B'
        for aid, d in pairs(doms, o1, o2):
            jobs += eval_jobs(aid, d, C.O3_PASSES['kicad'])
    else:
        raise SystemExit(stage)
    return jobs


def plan(jobs, lanes):
    out = []
    for gpus, n in ((2, max(1, lanes // 2)), (1, lanes)):
        group = [j for j in jobs if j['gpus'] == gpus and not j['after']]
        chains, load = [[] for _ in range(n)], [0.0] * n
        for j in sorted(group, key=lambda x: (-x['est'], x['name'])):
            i = load.index(min(load)); chains[i].append(j['name']); load[i] += j['est']
        out.append(dict(gpus_per_job=gpus, lanes=[c for c in chains if c], wall_minutes=max(load) if group else 0.0))
    return out


def submit_script(tag, jobs, lanes_plan):
    lines = ['#!/bin/bash', f'# Submit L7 {tag} from the Turing login node. Renders only; check the README gate first.',
             '# AFTER=<jobid> makes the first job of every lane wait for that job (afterok), e.g. other packages\' GPU jobs.',
             'set -euo pipefail', 'cd "$(dirname "$0")"', f'mkdir -p {C.LOGS}', f'OUT=submitted_{tag}.txt; : > "$OUT"', 'declare -A ID']
    for group in lanes_plan:
        for i, lane in enumerate(group['lanes']):
            lines.append(f"prev=\"\"  # lane {i} ({group['gpus_per_job']}-GPU jobs)")
            for k, name in enumerate(lane):
                lines.append('dep=""; [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER"' if k == 0 else 'dep="--dependency=afterany:$prev"')
                lines.append(f'prev=$(sbatch --parsable $dep {tag}/{name}.sbatch); ID[{name}]=$prev; echo "{name} $prev" | tee -a "$OUT"')
    done = {n for g in lanes_plan for lane in g['lanes'] for n in lane}
    rest = [j for j in jobs if j['name'] not in done]
    while rest:
        progressed = False
        for j in list(rest):
            if all(d in done for d in j['after']):
                dep = (' --dependency=afterok:' + ':'.join('${ID[%s]}' % d for d in j['after'])) if j['after'] else ''
                lines.append(f'id=$(sbatch --parsable{dep} {tag}/{j["name"]}.sbatch); ID[{j["name"]}]=$id; echo "{j["name"]} $id" | tee -a "$OUT"')
                done.add(j['name']); rest.remove(j); progressed = True
        assert progressed, [j['name'] for j in rest]
    return '\n'.join(lines) + '\n'


def render(stage, part, node, lanes, o1, o2):
    jobs = stage_jobs(stage, part, o1, o2)
    if not jobs:
        return None
    tag = f'{stage}_{part}'
    names = [j['name'] for j in jobs]
    assert len(names) == len(set(names))
    out = HERE / 'jobs' / tag
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('*.sbatch'):
        old.unlink()
    for j in jobs:
        assert j['gpus'] or (j['cpus'] <= 2 and j['mem'] == '16G')
        (out / f"{j['name']}.sbatch").write_text(sbatch(j, node))
    lp = plan(jobs, lanes)
    sub = HERE / 'jobs' / f'submit_{tag}.sh'
    sub.write_text(submit_script(tag, jobs, lp)); sub.chmod(0o755)
    sched = dict(stage=stage, part=part, node=node, lanes=lanes, o1=o1, o2=o2, jobs=len(jobs),
                 gpu_jobs=sum(1 for j in jobs if j['gpus']), cpu_jobs=sum(1 for j in jobs if not j['gpus']),
                 estimated_gpu_hours=round(sum(j['est'] * j['gpus'] for j in jobs) / 60, 2),
                 time_limit_envelope_gpu_hours=round(sum(j['limit'] * j['gpus'] for j in jobs) / 60, 2),
                 estimated_wall_hours_laned=round(sum(g['wall_minutes'] for g in lp) / 60, 2), plan=lp,
                 commands={j['name']: dict(cmds=j['cmds'], gpus=j['gpus'], cpus=j['cpus'], mem=j['mem'], limit=j['limit'],
                                           est=j['est'], after=j['after']) for j in jobs})
    (HERE / 'jobs' / f'schedule_{tag}.json').write_text(json.dumps(sched, indent=1) + '\n')
    return sched


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True); ap.add_argument('--part', choices=['A', 'B', 'AB'], default='AB')
    ap.add_argument('--node', default='node08'); ap.add_argument('--lanes', type=int, default=4)
    ap.add_argument('--o1', action='store_true'); ap.add_argument('--o2', action='store_true')
    a = ap.parse_args(); assert 1 <= a.lanes <= 4
    stages = ['stage', 'gate1', 'capture', 'fitgate', 'fit', 'eval', 'o3_kicad_passes'] if a.stage == 'all' else [a.stage]
    for s in stages:
        for part in (['A', 'B'] if a.part == 'AB' else [a.part]):
            if s == 'o3_kicad_passes' and part == 'A':
                continue
            sched = render(s, part, a.node, a.lanes, a.o1, a.o2)
            if sched:
                print(json.dumps({k: v for k, v in sched.items() if k not in ('plan', 'commands')}))


if __name__ == '__main__':
    main()
