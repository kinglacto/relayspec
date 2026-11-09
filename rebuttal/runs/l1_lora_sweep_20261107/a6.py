#!/usr/bin/env python3
"""Amendment A6 (2026-11-10, user-requested): timing passes 1 and 2 for the tuned drafter-LoRA r128 (`body_r128`) test
checkpoints, so that body_r128 is a 3-pass mean like maps_full (paper convention) and fusion_delta (A4). Evaluation only.
Same construction as A4 (audit_evals.py --stage a4), applied to body_r128; every A6 file is separate from A4/A5.

  python3 a6.py release <node package copy>   -> audit/a6_release_audit.json, validation/a6_test_plan.json, releases
  python3 a6.py jobs                          -> jobs/a6_test/*.sbatch, jobs/submit_a6_test.sh
  python3 a6.py results <node package copy>   -> results_a6.md / results_a6.json
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import audit_evals as AE  # noqa: E402
from common_l1 import DOMAINS, FINAL_SUBSET, SWEEP_SUBSET, digest, read, run_id, sha  # noqa: E402

KIND = 'body_r128'
PASSES = [1, 2]
FLAG = 'a6_test_authorized'
PREFIX = 'L1 A6 '


def cells():
    chosen = read(HERE / 'selection_a3.json')['chosen_extended'][KIND]
    assert read(HERE / 'selection.json')['chosen'][KIND] == chosen, 'A3 changed body_r128; A6 assumes original-campaign cells'
    return [('original', d, chosen[d], run_id(d, s, KIND, chosen[d])) for d in DOMAINS for s in (SWEEP_SUBSET, FINAL_SUBSET)]


def existing_keys():
    keys = set()
    for name in ('dev_plan.json', 'test_plan.json', 'a3_dev_plan.json', 'a3_test_plan.json', 'a4_test_plan.json', 'a5_test_plan.json'):
        f = HERE / 'validation' / name
        if f.exists():
            for v in read(f).values():
                if isinstance(v, dict):
                    keys |= set(v.get('keys', []))
    return keys


def release_stage(src):
    import verify_contracts
    flat = verify_contracts.flat
    wrapper = sha(HERE / 'l1_eval.py'); old = existing_keys()
    report, plan, ok = [], {}, True
    for camp, d, lr, rid in cells():
        p0 = read(HERE / 'validation' / 'test_plan.json').get(rid, {})
        tmpl = read(HERE / 'validation' / 'eval_templates.json')[f'{d}/test/mapped']
        item = dict(run=rid, problems=[]); report.append(item)
        if p0.get('passes') != [0] or len(p0.get('keys', [])) != 1:
            item['problems'].append('test_plan entry is not a single pass-0 run'); ok = False; continue
        k0 = p0['keys'][0]
        f0 = src / 'evaluations' / k0 / 'part0.json'
        if not f0.exists():
            item['problems'].append('pass-0 evaluation missing from the copy'); ok = False; continue
        j0 = read(f0); c0 = j0['contract']
        if not (j0['key'] == k0 == digest(c0) and j0['complete'] and not j0['preflight'] and len(j0['rows']) == 128):
            item['problems'].append('pass-0 evaluation incomplete or key mismatch')
        t0 = copy.deepcopy(tmpl); t0['checkpoint_sha'] = p0['export_sha256']; t0['timing_pass'] = 0
        if t0 != c0:
            item['problems'].append('pass-0 contract differs from the audited template with the checkpoint')
        keys = []
        for p in PASSES:
            c = AE.a4_expected(c0, p); k = digest(c); a, b = flat(c), flat(c0)
            diff = sorted(x for x in set(a) | set(b) if a.get(x) != b.get(x))
            if diff not in (['timing_pass'], ['code.l1/l1_eval.py', 'timing_pass']):
                item['problems'].append(f'pass {p}: unexpected diff vs pass 0 {diff}')
            if k in old:
                item['problems'].append(f'pass {p}: key collides with an existing plan key')
            rel = HERE / 'validation' / f'eval_{k}_release.json'
            if rel.exists() and not read(rel)['review'].startswith(PREFIX):
                item['problems'].append(f'pass {p}: a non-A6 release exists for this key')
            if (src / 'evaluations' / k).exists():
                item['problems'].append(f'pass {p}: output already exists')
            keys.append(k); item[f'diff_p{p}'] = diff
        ok &= not item['problems']
        plan[rid] = dict(domain=d, lr=lr, export_sha256=p0['export_sha256'], pass0_key=k0, pass0_job_id=j0.get('job_id'),
                         keys=keys, passes=list(PASSES), l1_eval_sha=dict(pass0=c0['code']['l1/l1_eval.py'], a6=wrapper))
    AE.write(HERE / 'audit/a6_release_audit.json', dict(stage='a6', passed=ok, cases=report, timestamp=AE.now()))
    for i in report:
        print(f"{i['run']:<46} {'PASS' if not i['problems'] else 'FAIL'} diff={i.get('diff_p1')} {i['problems']}")
    if not ok:
        print('NOT RELEASED'); return
    for rid, v in plan.items():
        for p, k in zip(v['passes'], v['keys']):
            AE.release(k, f'{PREFIX}test {rid} pass {p}: the completed pass-0 contract of this checkpoint ({v["pass0_key"][:12]}, '
                          f'export {v["export_sha256"][:12]}) with timing_pass={p} and the current wrapper hash.')
    AE.write(HERE / 'validation/a6_test_plan.json', plan)
    print('RELEASED', 2 * len(plan), 'A6 evaluations for', len(plan), 'checkpoints -> validation/a6_test_plan.json')


MIN = {'math': 10, 'kicad': 30, 'nanocoder': 12}


def jobs():
    plan = read(HERE / 'validation/a6_test_plan.json')
    out = HERE / 'jobs/a6_test'; out.mkdir(parents=True, exist_ok=True)
    tmpl = (HERE / 'jobs/a4_test/a4test_kicad_subset44_fusion_delta_lr1e-3_p2.sbatch').read_text()
    names = []
    for rid, v in plan.items():
        for p in v['passes']:
            name = f'a6test_{rid.replace("4b_", "")}_p{p}'
            t = tmpl.replace('l1-a4test_kicad_subset44_fusion_delta_lr1e-3_p2', 'l1-' + name)
            t = t.replace('a4_test_authorized', FLAG)
            t = t.replace('--domain kicad', f'--domain {v["domain"]}').replace('--timing-pass 2', f'--timing-pass {p}')
            t = t.replace('fits/4b_kicad_subset44_fusion_delta_lr1e-3/', f'fits/{rid}/')
            t = t.replace('#SBATCH --time=50', f'#SBATCH --time={MIN[v["domain"]] + 20}')
            t = t.replace('timeout --signal=TERM 2940', f'timeout --signal=TERM {60 * (MIN[v["domain"]] + 15)}')
            assert t.count(rid) == 1 and FLAG in t, name
            (out / f'{name}.sbatch').write_text(t); names.append((name, v['domain']))
    lanes = {'kicad': [], 'other': []}
    for n, d in names:
        lanes['kicad' if d == 'kicad' else 'other'].append(n)
    sub = ['#!/bin/bash', '# L1 A6: drafter-LoRA r128 passes 1-2. Lanes: kicad 2 lanes, math+nanocoder 1 lane (3 GPUs max).',
           'set -euo pipefail', 'cd "$(dirname "$0")"', 'mkdir -p /home/yashas.kotre/spec_decode/rebuttal/logs_l1',
           'OUT=submitted_a6_test.txt; : >> "$OUT"']
    k = lanes['kicad']
    for lane in (k[0::2], k[1::2], lanes['other']):
        sub.append('prev=""')
        for n in lane:
            sub.append('dep=""; [ -n "$prev" ] && dep="--dependency=afterany:$prev"')
            sub.append(f'prev=$(sbatch --parsable $dep a6_test/{n}.sbatch); echo "{n} $prev" | tee -a "$OUT"')
    (HERE / 'jobs/submit_a6_test.sh').write_text('\n'.join(sub) + '\n')
    print(len(names), 'jobs ->', out)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'release':
        release_stage(Path(sys.argv[2]))
    elif cmd == 'jobs':
        jobs()
    else:
        raise SystemExit('usage: a6.py release <copy> | jobs')
