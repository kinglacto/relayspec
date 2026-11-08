#!/usr/bin/env python3
"""Evaluation gates (CPU, local): audit the 12 bounded evaluation preflights, then derive and stage releases.

  python3 audit_evals.py --stage preflight <node package copy>   -> native dev/test releases + validation/eval_templates.json
  python3 audit_evals.py --stage dev <node package copy>         -> one dev release per audited subset-43 export
  python3 audit_evals.py --stage test <node package copy>        -> test releases for the selected configs (both subsets)
  Amendment A3 (2026-11-08, README):
  python3 audit_evals.py --stage a3_preflight <copy>  -> audits the 6 bounded A3 test preflights (--campaign a3), writes
                                                         validation/eval_templates_a3.json + A3 native releases
  python3 audit_evals.py --stage a3_dev <copy>        -> A3 dev releases: 3e-3 export + re-measured incumbent export per
                                                         (A3 arm, target), pass 0 -> validation/a3_dev_plan.json
  python3 audit_evals.py --stage a3_test <copy>       -> A3 test releases for the changed cells (selection_a3.json)

A canonical evaluation contract contains no preflight flag, so a full run's contract is the audited preflight
contract of the same (target, method) with only `checkpoint_sha` and `timing_pass` replaced (the e2a audit did the
same for timing_pass); a dev contract additionally replaces case.eval, case.l1_split and eval_sha (no bounded run is
made on the dev file because the evaluator's preflight samples all 128 rows, including the sealed reserve). checkpoint_sha comes from fits_index/<run>.json (export_index.py: independent export
audit + SHA-256). Preflight checks on the 6 test preflights (all must hold):
  bounded run complete (8 length-stratified prompts), positive timings, timing pass 0; prompt token IDs equal to the
  paper's Table-2 inputs (from the paper's own evaluation records); eval file hash; and
  case/target/draft/adapter/tokenizer artifact hashes, warmup, cap 2048, temperature 0, seed, precision, attention,
  timer contract, upstream hash, library versions and the evaluator's own code (evaluate.py, common.py) identical to
  the paper's 4B evaluation contract of the same target.
A3 preflight checks: the same bounded-run and prompt checks, and the contract must equal the ORIGINAL audited test
template of the same (target, method) (validation/eval_templates.json) with exactly case.l1_campaign = 'a3',
code['l1/l1_eval.py'] = the current wrapper hash and (mapped) checkpoint_sha replaced; the digest of that
reconstruction must equal the run's key. A3 dev templates are derived from the A3 test templates by dev_template().
"""
import argparse
import copy
import datetime
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import (ROOT, X, DOMAINS, ARMS, SWEEP_SUBSET, FINAL_SUBSET, TEST_PASSES, NATIVE_TEST_PASSES, run_id,  # noqa: E402
                       digest, read, sha, write, A3_KINDS, A3_CAMPAIGN)

ADAPTER = {'model_staging/qwen3_4b_math_lora_20260906/math_grpo': 'math', 'experiments/dflash_kicad_mechanism_20260908/adapter': 'kicad',
           'experiments/dflash_nanocoder_20260909/adapter': 'nanocoder'}
SAME = ['cap', 'temperature', 'seed', 'sampling_seed_policy', 'timing_smoke', 'timer_contract', 'top_p', 'top_k', 'precision',
        'attention', 'target_config_sha', 'draft_config_sha', 'upstream_sha', 'profile_bridge', 'trace_prompts', 'trace_only',
        'bridge_generator_sha', 'warmup_sha', 'engine', 'artifact_sha256', 'versions']
CRITICAL = ['evaluate.py', 'common.py']
KINDS = [a['kind'] for a in ARMS]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def paper_refs():
    refs = {}
    for f in glob.glob(str(X / 'evaluations/*/part0.json')):
        j = json.loads(Path(f).read_text()); c = j['contract']
        d = ADAPTER.get(c['case'].get('adapter') or '')
        if d and c['temperature'] == 0 and not j.get('preflight') and len(j['rows']) == 128:
            refs.setdefault((d, c['method']), []).append((f, c, {r['id']: r['input_ids'] for r in j['rows']}))
    return refs


def domain_of(c):
    return ADAPTER[c['case']['adapter']]


def release(key, review):
    write(HERE / 'validation' / f'eval_{key}_release.json', dict(passed=True, manual_audit=True, contract=key, timestamp=now(), review=review))


def dev_template(test_contract, d):
    """The dev contract = the audited test contract with exactly case.eval, case.l1_split and eval_sha replaced
    (evaluate.py builds the contract from the case and sha(case['eval']); nothing else depends on the prompt file)."""
    c = copy.deepcopy(test_contract)
    c['case']['eval'] = f'rebuttal/runs/l1_lora_sweep_20261107/data/dev/{d}_dev.json'
    c['case']['l1_split'] = 'dev'
    c['eval_sha'] = sha(HERE / f'data/dev/{d}_dev.json')
    return c


def preflight(src):
    refs = paper_refs()
    found = {}
    for f in sorted(src.glob('preflight_eval/*/part0.json')):
        j = read(f); c = j['contract']
        if c['case'].get('l1_campaign'):   # Amendment A3 preflights are audited by a3_preflight()
            continue
        assert 'l1_split' not in c['case'], 'no bounded preflight may run on the dev file'
        found.setdefault((domain_of(c), c['method']), []).append(j)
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
            for k in SAME:
                if c.get(k) != pc.get(k):
                    item['problems'].append(f'{k} differs from paper ({Path(pf).parent.name[:12]})')
            for k in CRITICAL:
                if c['code'].get(k) != pc['code'].get(k):
                    item['problems'].append(f'evaluator code {k} differs')
            if not all(k in c['code'] for k in [f'l1/data/dev/{x}_dev.json' for x in DOMAINS] + ['l1/l1_eval.py']):
                item['problems'].append('wrapper/dev-file hashes missing from the code map')
            if (method == 'mapped') != bool(c['checkpoint_sha']):
                item['problems'].append('checkpoint presence')
            if method == 'mapped':
                ref = {r['id']: r['output_ids'] for r in found.get((d, 'native'), [{'rows': []}])[0]['rows']}
                item['info_output_prefix_equal_vs_native'] = sum(ref[r['id']][:len(r['output_ids'])] == r['output_ids'][:len(ref[r['id']])]
                                                                 for r in rows if r['id'] in ref)
            item['passed'] = not item['problems']; ok &= item['passed']
            templates[f'{d}/test/{method}'] = c
            templates[f'{d}/dev/{method}'] = dev_template(c, d)
            report.append(item)
    write(HERE / 'audit/eval_preflight_audit.json', dict(passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(f"{i['cell']:<24} {'PASS' if i.get('passed') else 'FAIL'} inputs={i.get('inputs_equal')} {i['problems']}")
    if not ok:
        print('NOT RELEASED'); return
    write(HERE / 'validation/eval_templates.json', templates)
    n = 0
    for d in DOMAINS:
        for split, passes in (('dev', [0]), ('test', NATIVE_TEST_PASSES)):
            for p in passes:
                c = copy.deepcopy(templates[f'{d}/{split}/native']); c['timing_pass'] = p
                release(digest(c), f'L1 native {d} {split} pass {p}: audited bounded test preflight contract'
                                   + (' with the dev prompt file substituted (case.eval, case.l1_split, eval_sha)' if split == 'dev' else '')
                                   + f' and timing_pass={p}.'); n += 1
    print('RELEASED', n, 'native evaluations; test and derived dev templates staged')


def a3_expected(template, checkpoint_sha=None):
    """Amendment A3 contract = the audited original contract with exactly case.l1_campaign, the wrapper hash and the
    checkpoint replaced (l1_eval.py changed only by --campaign; nothing else in the contract depends on it)."""
    c = copy.deepcopy(template)
    c['case']['l1_campaign'] = A3_CAMPAIGN
    c['code']['l1/l1_eval.py'] = sha(HERE / 'l1_eval.py')
    if checkpoint_sha is not None:
        c['checkpoint_sha'] = checkpoint_sha
    return c


def a3_preflight(src):
    refs = paper_refs(); original = read(HERE / 'validation/eval_templates.json')
    found = {}
    for f in sorted(src.glob('preflight_eval/*/part0.json')):
        j = read(f); c = j['contract']
        if c['case'].get('l1_campaign') == A3_CAMPAIGN:
            assert 'l1_split' not in c['case'], 'no bounded preflight may run on the dev file'
            found.setdefault((domain_of(c), c['method']), []).append(j)
    report, ok, templates = [], True, {}
    for d in DOMAINS:
        for method in ('native', 'mapped'):
            item = dict(cell=f'{d}/test/{method}/a3', problems=[])
            runs = found.get((d, method), [])
            if len(runs) != 1:
                item['problems'].append(f'{len(runs)} A3 preflights'); ok = False; report.append(item); continue
            j = runs[0]; c = j['contract']; rows = j['rows']
            _, _, pin = refs[(d, method)][0]
            if not (j['complete'] and j['preflight'] and len(rows) == 8):
                item['problems'].append('incomplete bounded run')
            if c['timing_pass'] != 0 or not all(r['seconds'] > 0 for r in rows):
                item['problems'].append('timing pass / timings')
            item['inputs_equal'] = sum(pin.get(r['id']) == r['input_ids'] for r in rows)
            if item['inputs_equal'] != len(rows):
                item['problems'].append('prompt token mismatch with the paper evaluation inputs')
            if (method == 'mapped') != bool(c['checkpoint_sha']):
                item['problems'].append('checkpoint presence')
            ref = original[f'{d}/test/{method}']
            import verify_contracts
            a, b = verify_contracts.flat(c), verify_contracts.flat(ref)
            item['diff_vs_original_template'] = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
            allowed = {'case.l1_campaign', 'code.l1/l1_eval.py'} | ({'checkpoint_sha'} if method == 'mapped' else set())
            if set(item['diff_vs_original_template']) - allowed:
                item['problems'].append(f"unexpected fields {sorted(set(item['diff_vs_original_template']) - allowed)}")
            if digest(a3_expected(ref, c['checkpoint_sha'])) != j['key']:
                item['problems'].append('A3 contract reconstruction differs from the run key')
            item['passed'] = not item['problems']; ok &= item['passed']
            templates[f'{d}/test/{method}'] = c
            templates[f'{d}/dev/{method}'] = dev_template(c, d)
            report.append(item)
    write(HERE / 'audit/a3_eval_preflight_audit.json', dict(passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(f"{i['cell']:<28} {'PASS' if i.get('passed') else 'FAIL'} inputs={i.get('inputs_equal')} diff={i.get('diff_vs_original_template')} {i['problems']}")
    if not ok:
        print('NOT RELEASED'); return
    write(HERE / 'validation/eval_templates_a3.json', templates)
    n = 0
    for d in DOMAINS:
        for split, passes in (('dev', [0]), ('test', NATIVE_TEST_PASSES)):
            for p in passes:
                c = copy.deepcopy(templates[f'{d}/{split}/native']); c['timing_pass'] = p
                release(digest(c), f'L1 A3 native {d} {split} pass {p}: audited A3 bounded test preflight contract'
                                   + (' with the dev prompt file substituted (case.eval, case.l1_split, eval_sha)' if split == 'dev' else '')
                                   + f' and timing_pass={p}.'); n += 1
    print('RELEASED', n, 'A3 native evaluations; A3 test and derived dev templates staged')


def derive(src, split, runs, templates='eval_templates.json', plan_name=None, label='L1'):
    templates = read(HERE / 'validation' / templates); plan = {}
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
            release(k, f'{label} {split} {rid} pass {p}: audited {split} preflight contract with checkpoint_sha of the independently '
                       f'audited export ({e["export_sha256"][:12]}) and timing_pass={p}.')
        plan[rid] = dict(export_sha256=e['export_sha256'], keys=keys, passes=passes)
    for d in DOMAINS:
        for p in ([0] if split == 'dev' else NATIVE_TEST_PASSES):
            c = copy.deepcopy(templates[f'{d}/{split}/native']); c['timing_pass'] = p
            plan[f'native_{d}_p{p}'] = dict(keys=[digest(c)], passes=[p])
    write(HERE / 'validation' / (plan_name or f'{split}_plan.json'), plan)
    print(split, 'releases staged for', sum('keys' in v for k, v in plan.items() if not k.startswith('native')), 'checkpoints;',
          'skipped', [k for k, v in plan.items() if 'skipped' in v])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'dev', 'test', 'a3_preflight', 'a3_dev', 'a3_test'], required=True)
    ap.add_argument('src')
    a = ap.parse_args(); src = Path(a.src)
    if a.stage == 'preflight':
        preflight(src)
    elif a.stage == 'a3_preflight':
        a3_preflight(src)
    elif a.stage == 'a3_dev':   # same campaign: the new 3e-3 fit and the re-measured incumbent export of every A3 cell
        chosen = read(HERE / 'selection.json')['chosen']
        runs = {}
        for d in DOMAINS:
            for k in A3_KINDS:
                runs[run_id(d, SWEEP_SUBSET, k, '3e-3')] = [0]
                runs[run_id(d, SWEEP_SUBSET, k, chosen[k][d])] = [0]
        derive(src, 'dev', runs, 'eval_templates_a3.json', 'a3_dev_plan.json', 'L1 A3')
    elif a.stage == 'a3_test':
        changed = read(HERE / 'selection_a3.json')['changed']
        derive(src, 'test', {run_id(d, s, k, '3e-3'): TEST_PASSES[k] for k, d in changed for s in (SWEEP_SUBSET, FINAL_SUBSET)},
               'eval_templates_a3.json', 'a3_test_plan.json', 'L1 A3')
    elif a.stage == 'dev':
        derive(src, 'dev', {run_id(d, SWEEP_SUBSET, k, lr): [0] for d in DOMAINS for k in KINDS for lr in ('3e-5', '1e-4', '3e-4', '1e-3')})
    else:
        chosen = read(HERE / 'selection.json')['chosen']
        derive(src, 'test', {run_id(d, s, k, chosen[k][d]): TEST_PASSES[k] for d in DOMAINS for k in KINDS if chosen[k][d]
                             for s in (SWEEP_SUBSET, FINAL_SUBSET)})


if __name__ == '__main__':
    main()
