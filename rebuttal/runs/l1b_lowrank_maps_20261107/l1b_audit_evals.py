#!/usr/bin/env python3
"""Evaluation gates (CPU, local): audit the 6 bounded evaluation preflights, then derive and stage releases.

  python3 -B l1b_audit_evals.py --stage preflight <copy>  -> validation/eval_templates.json + 9 native test releases (G2)
  python3 -B l1b_audit_evals.py --stage dev <copy>        -> dev releases for every audited stage-1 sweep export (G3)
  python3 -B l1b_audit_evals.py --stage test <copy>       -> test releases, selected configs x subsets 43/44 (G5)
  python3 -B l1b_audit_evals.py --stage ref               -> 7 default-LR readout releases (L1 fits at LR 1e-4) (any time after G2)
  python3 -B l1b_audit_evals.py --stage s2 <copy>         -> test releases for every audited stage-2 export (G8)

A canonical evaluation contract has no preflight flag, so a full run's contract is the audited preflight contract
of the same (target, method) with only checkpoint_sha and timing_pass replaced (L1's rule); a dev contract also
replaces case.eval, case.l1_split and eval_sha with L1's dev split (L1 audit_evals.dev_template, unchanged).
Preflight checks (all must hold), on top of L1's checks (complete bounded run of 8 prompts, timing pass 0, prompt token
IDs equal to the paper's Table-2 inputs, artifact/sampler/timer/version/evaluator-code fields equal to the paper's 4B
contract): EXACT PREDICTION - the contract equals L1's audited template (L1 validation/eval_templates.json) of the same
(target, test, method) with code['l1b/l1b_eval.py'] added (and, for mapped, the preflight checkpoint's SHA-256).
"""
import argparse
import copy
import datetime
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import (L1, DOMAINS, S1_KINDS, LRS, SWEEP_SUBSET, FINAL_SUBSET, TEST_PASSES, NATIVE_TEST_PASSES,  # noqa: E402
                        REF_CELLS, S2_CELLS, run_id, s2_run, digest, read, sha, write, verify_pins, load_l1, require)

verify_pins(('l1_node', 'l1_local'))
l1_audit = load_l1('audit_evals', 'l1_audit_evals')   # paper_refs, SAME, CRITICAL, domain_of, dev_template (unchanged)
L1_TEMPLATES = read(L1 / 'validation/eval_templates.json')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def release(key, review):
    write(PKG / 'validation' / f'eval_{key}_release.json', dict(passed=True, manual_audit=True, contract=key, timestamp=now(), review=review))


def predicted(d, split, method, checkpoint_sha=None):
    c = copy.deepcopy(L1_TEMPLATES[f'{d}/{split}/{method}'])
    c['code']['l1b/l1b_eval.py'] = sha(PKG / 'l1b_eval.py')
    c['checkpoint_sha'] = checkpoint_sha
    c['timing_pass'] = 0
    return c


def preflight(src):
    refs = l1_audit.paper_refs()
    found = {}
    for f in sorted(src.glob('preflight_eval/*/part0.json')):
        j = read(f); c = j['contract']
        assert 'l1_split' not in c['case'], 'no bounded preflight may run on the dev file'
        found.setdefault((l1_audit.domain_of(c), c['method']), []).append(j)
    report, ok, templates = [], True, {}
    for d in DOMAINS:
        for method in ('native', 'mapped'):
            item = dict(cell=f'{d}/test/{method}', problems=[])
            runs = found.get((d, method), [])
            if len(runs) != 1:
                item['problems'].append(f'{len(runs)} preflights'); ok = False; report.append(item); continue
            j = runs[0]; c = j['contract']; rows = j['rows']
            pf, pc, pin = refs[(d, method)][0]
            if not (j['complete'] and j['preflight'] and len(rows) == 8):
                item['problems'].append('incomplete bounded run')
            if c['timing_pass'] != 0 or not all(r['seconds'] > 0 for r in rows):
                item['problems'].append('timing pass / timings')
            if c['eval_sha'] != pc['eval_sha'] or c['case'] != pc['case']:
                item['problems'].append('test case/eval differs from the paper')
            item['inputs_equal'] = sum(pin.get(r['id']) == r['input_ids'] for r in rows)
            if item['inputs_equal'] != len(rows):
                item['problems'].append('prompt token mismatch with the paper evaluation inputs')
            for k in l1_audit.SAME:
                if c.get(k) != pc.get(k):
                    item['problems'].append(f'{k} differs from paper')
            for k in l1_audit.CRITICAL:
                if c['code'].get(k) != pc['code'].get(k):
                    item['problems'].append(f'evaluator code {k} differs')
            if (method == 'mapped') != bool(c['checkpoint_sha']):
                item['problems'].append('checkpoint presence')
            pred = predicted(d, 'test', method, c['checkpoint_sha'])
            item['exact_prediction_from_L1_template'] = c == pred
            if c != pred:
                item['problems'].append('contract differs from L1 template + l1b/l1b_eval.py: '
                                        + str(sorted(k for k in set(c) | set(pred) if c.get(k) != pred.get(k))))
            item['passed'] = not item['problems']; ok &= item['passed']
            base = copy.deepcopy(c); base['checkpoint_sha'] = None if method == 'native' else c['checkpoint_sha']
            templates[f'{d}/test/{method}'] = base
            dev = l1_audit.dev_template(base, d)
            dev_pred = predicted(d, 'dev', method, base['checkpoint_sha'])
            if dev != dev_pred:
                item['problems'].append('dev template differs from L1 dev template + l1b entry'); ok = False
            templates[f'{d}/dev/{method}'] = dev
            report.append(item)
    write(PKG / 'audit/eval_preflight_audit.json', dict(passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(f"{i['cell']:<24} {'PASS' if i.get('passed') and not i['problems'] else 'FAIL'} inputs={i.get('inputs_equal')} {i['problems']}")
    if not ok:
        print('NOT RELEASED'); return
    write(PKG / 'validation/eval_templates.json', templates)
    plan = {}
    for d in DOMAINS:
        for p in NATIVE_TEST_PASSES:
            c = copy.deepcopy(templates[f'{d}/test/native']); c['timing_pass'] = p
            k = digest(c); plan[f'native_{d}_p{p}'] = dict(keys=[k], passes=[p])
            release(k, f'L1b native {d} test pass {p}: audited bounded test preflight contract (= L1 template + l1b/l1b_eval.py) '
                       f'with timing_pass={p}.')
    write(PKG / 'validation/native_plan.json', plan)
    print('RELEASED 9 native test evaluations; test and derived dev templates staged')


def derive(src, split, runs, plan_name, label):
    templates = require(PKG / 'validation/eval_templates.json', 'gate G2 first')
    plan = {}
    for rid, passes in runs.items():
        d = rid.split('_')[1]
        idx = src / 'fits_index' / f'{rid}.json'
        if not idx.exists():
            plan[rid] = dict(skipped='no export index (fit missing or diverged)'); continue
        e = read(idx)
        if not e['passed']:
            plan[rid] = dict(skipped='export audit failed'); continue
        keys = []
        for p in passes:
            c = copy.deepcopy(templates[f'{d}/{split}/mapped']); c['checkpoint_sha'] = e['export_sha256']; c['timing_pass'] = p
            k = digest(c); keys.append(k)
            release(k, f'L1b {label} {rid} pass {p}: audited {split} template with checkpoint_sha of the independently audited '
                       f'export ({e["export_sha256"][:12]}) and timing_pass={p}.')
        plan[rid] = dict(export_sha256=e['export_sha256'], keys=keys, passes=passes)
    write(PKG / f'validation/{plan_name}', plan)
    print(label, 'releases staged for', sum('keys' in v for v in plan.values()), 'checkpoints; skipped',
          [k for k, v in plan.items() if 'skipped' in v])


def ref():
    """Default-LR readout: L1's subset-43 sweep fits at LR 1e-4 (export SHA-256 from L1's audited dev plan)."""
    templates = require(PKG / 'validation/eval_templates.json', 'gate G2 first')
    l1_dev = read(L1 / 'validation/dev_plan.json')
    plan = {}
    for d, kind in REF_CELLS:
        rid = run_id(d, SWEEP_SUBSET, kind, '1e-4')
        e = l1_dev[rid]
        c = copy.deepcopy(templates[f'{d}/test/mapped']); c['checkpoint_sha'] = e['export_sha256']; c['timing_pass'] = 0
        k = digest(c)
        release(k, f'L1b default-LR readout {rid} pass 0: L1 sweep fit at the paper LR 1e-4; export SHA-256 from L1\'s '
                   f'independent export audit (L1 validation/dev_plan.json).')
        plan[rid] = dict(export_sha256=e['export_sha256'], keys=[k], passes=[0],
                         checkpoint=f'rebuttal/runs/l1_lora_sweep_20261107/fits/{rid}/export/model.safetensors')
    write(PKG / 'validation/ref_plan.json', plan)
    print('RELEASED', len(plan), 'default-LR readout evaluations')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'dev', 'test', 'ref', 's2'], required=True)
    ap.add_argument('src', nargs='?')
    a = ap.parse_args(); src = Path(a.src) if a.src else None
    if a.stage == 'preflight':
        preflight(src)
    elif a.stage == 'dev':
        derive(src, 'dev', {run_id(d, SWEEP_SUBSET, k, lr): [0] for d in DOMAINS for k in S1_KINDS for lr in LRS}, 'dev_plan.json', 'dev')
    elif a.stage == 'test':
        chosen = require(PKG / 'selection.json', 'gate G4 first')['chosen']
        derive(src, 'test', {run_id(d, s, k, chosen[k][d]): TEST_PASSES for d in DOMAINS for k in S1_KINDS if chosen[k][d]
                             for s in (SWEEP_SUBSET, FINAL_SUBSET)}, 'test_plan.json', 'test')
    elif a.stage == 'ref':
        ref()
    else:
        b = require(PKG / 'validation/s2_binding.json', 'gate G7 first')
        derive(src, 'test', {s2_run(d, k, b['lr'][k][d], n): [0] for d, k, n in S2_CELLS if b['lr'][k][d]}, 's2_plan.json', 'stage-2 test')


if __name__ == '__main__':
    main()
