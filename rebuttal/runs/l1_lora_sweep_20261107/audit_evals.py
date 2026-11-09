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
  Amendment A4 (2026-11-09, README):
  python3 audit_evals.py --stage a4 <copy>            -> releases for fusion_delta test passes 1 and 2 on its 8 selected
                                                         test checkpoints (original campaign + the A3 KiCad 3e-3 cell)
                                                         -> validation/a4_test_plan.json, audit/a4_release_audit.json
  python3 audit_evals.py --stage a4_check <copy>      -> audits the 16 completed A4 evaluations -> audit/a4_check.json
  Amendment A5 (2026-11-09, README):
  python3 audit_evals.py --stage a5 <copy>            -> releases for the same-GPU re-measurement: the tuned maps_full and
                                                         fusion_delta checkpoints (selection_a3.json chosen_extended, both
                                                         subsets) + the native of each target, timing passes 0, 1, 2
                                                         -> validation/a5_test_plan.json, audit/a5_release_audit.json
  python3 audit_evals.py --stage a5_check <copy>      -> audits the 45 completed A5 evaluations -> audit/a5_check.json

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
A4: an A4 contract is the completed pass-0 contract of the same checkpoint with timing_pass = 1 or 2 and
code['l1/l1_eval.py'] = the current wrapper hash. That is a no-op for the A3 cell; for the original campaign it is
the pre-A3 -> A3 wrapper change, which is unused without --campaign. The pass list is A4_PASSES here, not
common_l1.TEST_PASSES: common_l1.py's hash is part of every fit contract, so that file is not edited.
A5: an A5 contract is the completed pass-0 contract of the same checkpoint/native with case.l1_campaign = 'a5',
code['l1/l1_eval.py'] = the A5 wrapper hash and timing_pass = 0, 1 or 2 (every A5 key is new). Since the A5 wrapper
changed l1_eval.py, a3_expected/a4_expected (current wrapper hash) no longer reproduce the A3/A4 keys; those stages
are complete and are not re-run (pre-A5 wrapper: audit/pre_a5/l1_eval.py).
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
# Amendment A4 (2026-11-09, user-approved): fusion_delta gets test passes 1 and 2 on its selected test checkpoints, so
# that it and maps_full are both 3-pass means. Cells: (campaign, target, LR), each on subsets 43 and 44.
A4_KIND = 'fusion_delta'
A4_PASSES = [1, 2]
A4_CELLS = [('original', 'math', '1e-3'), ('original', 'kicad', '1e-3'), ('original', 'nanocoder', '3e-4'), ('a3', 'kicad', '3e-3')]
A4_SOURCES = {'original': ('test_plan.json', 'eval_templates.json'), 'a3': ('a3_test_plan.json', 'eval_templates_a3.json')}
# Amendment A5 (2026-11-09, user request via the lead): same-GPU re-measurement of the tuned comparison. Cells = the
# extended-grid selection of the two arms (both subsets) + the native of each target; 3 timing passes each.
A5_CAMPAIGN = 'a5'
A5_KINDS = ['maps_full', 'fusion_delta']
A5_PASSES = [0, 1, 2]
A5_CELLS = {'maps_full': {'math': '1e-4', 'kicad': '3e-3', 'nanocoder': '1e-4'},
            'fusion_delta': {'math': '1e-3', 'kicad': '3e-3', 'nanocoder': '3e-4'}}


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


def a4_cells():
    """Amendment A4 checkpoints [(campaign, domain, lr, run id)], re-derived from selection.json / selection_a3.json;
    refuses unless they are exactly the approved A4_CELLS."""
    chosen = read(HERE / 'selection.json')['chosen'][A4_KIND]
    changed = {d for k, d in read(HERE / 'selection_a3.json')['changed'] if k == A4_KIND}
    cells = [('original', d, chosen[d]) for d in DOMAINS if chosen[d]] + [('a3', d, '3e-3') for d in DOMAINS if d in changed]
    assert cells == A4_CELLS, f'A4 cells {cells} differ from the approved {A4_CELLS}'
    return [(c, d, lr, run_id(d, s, A4_KIND, lr)) for c, d, lr in cells for s in (SWEEP_SUBSET, FINAL_SUBSET)]


def a4_expected(pass0_contract, p):
    """A4 contract: the completed pass-0 contract with timing_pass = p and the current wrapper hash."""
    c = copy.deepcopy(pass0_contract)
    c['timing_pass'] = p
    c['code']['l1/l1_eval.py'] = sha(HERE / 'l1_eval.py')
    return c


def existing_keys():
    keys = set()
    for name in ('dev_plan.json', 'test_plan.json', 'a3_dev_plan.json', 'a3_test_plan.json'):
        for v in read(HERE / 'validation' / name).values():
            keys |= set(v.get('keys', []))
    return keys


def a4(src):
    import verify_contracts
    flat = verify_contracts.flat
    xcode = {p.name: sha(p) for p in sorted(X.glob('*.py'))}   # the evaluator directory as the bundle carries it
    devs = {f'l1/data/dev/{d}_dev.json': sha(HERE / f'data/dev/{d}_dev.json') for d in DOMAINS}
    wrapper = sha(HERE / 'l1_eval.py'); old = existing_keys()
    report, plan, ok = [], {}, True
    for camp, d, lr, rid in a4_cells():
        pname, tname = A4_SOURCES[camp]
        p0 = read(HERE / 'validation' / pname).get(rid, {}); tmpl = read(HERE / 'validation' / tname)[f'{d}/test/mapped']
        item = dict(run=rid, campaign=camp, problems=[]); report.append(item)
        if p0.get('passes') != [0] or len(p0.get('keys', [])) != 1:
            item['problems'].append(f'{pname} entry is not a single pass-0 run'); ok = False; continue
        k0 = p0['keys'][0]
        idx = src / 'fits_index' / f'{rid}.json'
        e = read(idx) if idx.exists() else {}
        if not (e.get('passed') and e.get('export_sha256') == p0['export_sha256']):
            item['problems'].append('export index missing, failed or different from the pass-0 checkpoint')
        f0 = src / 'evaluations' / k0 / 'part0.json'
        if not f0.exists():
            item['problems'].append('pass-0 evaluation missing from the copy'); ok = False; continue
        j0 = read(f0); c0 = j0['contract']
        if not (j0['key'] == k0 == digest(c0) and j0['complete'] and not j0['preflight'] and len(j0['rows']) == 128 and j0['workers'] == 1):
            item['problems'].append('pass-0 evaluation incomplete or key mismatch')
        t0 = copy.deepcopy(tmpl); t0['checkpoint_sha'] = p0['export_sha256']; t0['timing_pass'] = 0
        if t0 != c0 or c0['method'] != 'mapped':
            item['problems'].append('pass-0 contract differs from the audited template with the checkpoint')
        if c0['case'].get('l1_campaign') != (A3_CAMPAIGN if camp == 'a3' else None):
            item['problems'].append('pass-0 campaign')
        if {k: v for k, v in c0['code'].items() if not k.startswith('l1/')} != xcode or any(c0['code'].get(k) != v for k, v in devs.items()):
            item['problems'].append('evaluator directory or dev-file hashes differ from the bundle sources (the run key would differ)')
        if camp == 'a3' and c0['code']['l1/l1_eval.py'] != wrapper:
            item['problems'].append('A3 pass 0 ran another wrapper')
        keys = []
        for p in A4_PASSES:
            c = a4_expected(c0, p); k = digest(c); a, b = flat(c), flat(c0)
            diff = sorted(x for x in set(a) | set(b) if a.get(x) != b.get(x))
            if diff != (['timing_pass'] if camp == 'a3' else ['code.l1/l1_eval.py', 'timing_pass']):
                item['problems'].append(f'pass {p}: unexpected diff vs pass 0 {diff}')
            if k in old:
                item['problems'].append(f'pass {p}: key collides with an existing plan key')
            rel = HERE / 'validation' / f'eval_{k}_release.json'
            if rel.exists() and not read(rel)['review'].startswith('L1 A4 '):
                item['problems'].append(f'pass {p}: a non-A4 release exists for this key')
            if (src / 'evaluations' / k).exists():
                item.setdefault('outputs_already_present', []).append(p)
            keys.append(k); item[f'diff_vs_pass0_p{p}'] = diff
        ok &= not item['problems']
        plan[rid] = dict(campaign=camp, domain=d, lr=lr, export_sha256=p0['export_sha256'], pass0_key=k0,
                         pass0_job_id=j0.get('job_id'), keys=keys, passes=list(A4_PASSES),
                         l1_eval_sha=dict(pass0=c0['code']['l1/l1_eval.py'], a4=wrapper))
    write(HERE / 'audit/a4_release_audit.json', dict(stage='a4', passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(f"{i['run']:<46} {i['campaign']:<8} {'PASS' if not i['problems'] else 'FAIL'} diff={i.get('diff_vs_pass0_p1')} {i['problems']}"
              + (f" outputs already present for passes {i['outputs_already_present']}" if i.get('outputs_already_present') else ''))
    if not ok:
        print('NOT RELEASED'); return
    n = 0
    for rid, v in plan.items():
        for p, k in zip(v['passes'], v['keys']):
            release(k, f'L1 A4 test {rid} pass {p} ({v["campaign"]} campaign): the completed pass-0 contract of this checkpoint '
                       f'({v["pass0_key"][:12]}, export {v["export_sha256"][:12]}) with timing_pass={p}'
                       + (' and code[l1/l1_eval.py] = the current wrapper (pre-A3 -> A3; --campaign unused).' if v['campaign'] == 'original' else '.'))
            n += 1
    write(HERE / 'validation/a4_test_plan.json', plan)
    print('RELEASED', n, 'A4 evaluations for', len(plan), 'checkpoints -> validation/a4_test_plan.json')


def a4_check(src):
    """After the A4 runs: every A4 evaluation is complete, has the released key and contract, and evaluated exactly
    the prompts of its pass 0. Output-token and acceptance identity with pass 0 are reported (greedy decoding)."""
    plan = read(HERE / 'validation/a4_test_plan.json')
    report, ok = [], True
    for rid, v in sorted(plan.items()):
        j0 = read(src / 'evaluations' / v['pass0_key'] / 'part0.json')
        for p, k in zip(v['passes'], v['keys']):
            item = dict(run=rid, campaign=v['campaign'], timing_pass=p, key=k, problems=[]); report.append(item)
            f = src / 'evaluations' / k / 'part0.json'
            if not f.exists():
                item['problems'].append('missing'); ok = False; continue
            j = read(f); c = j['contract']
            if not (j['key'] == k == digest(c) == digest(a4_expected(j0['contract'], p))):
                item['problems'].append('contract/key differs from the A4 release')
            if not (j['complete'] and not j['preflight'] and j['workers'] == 1 and len(j['rows']) == 128):
                item['problems'].append(f"incomplete ({len(j['rows'])}/128 rows)")
            if [(r['id'], r['input_ids']) for r in j['rows']] != [(r['id'], r['input_ids']) for r in j0['rows']]:
                item['problems'].append('prompts differ from pass 0')
            if not all(r['seconds'] > 0 for r in j['rows']):
                item['problems'].append('non-positive timings')
            o0 = {r['id']: r for r in j0['rows']}
            item.update(job_id=j.get('job_id'), gpu_name=j.get('gpu_name'),
                        info_output_ids_equal_pass0=sum(r['output_ids'] == o0[r['id']]['output_ids'] for r in j['rows'] if r['id'] in o0),
                        info_acceptance_equal_pass0=sum(r['acceptance_lengths'] == o0[r['id']]['acceptance_lengths'] for r in j['rows'] if r['id'] in o0))
            ok &= not item['problems']
    write(HERE / 'audit/a4_check.json', dict(stage='a4_check', passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(f"{i['run']:<46} p{i['timing_pass']} {'PASS' if not i['problems'] else 'FAIL'} job={i.get('job_id')} "
              f"outputs==p0 {i.get('info_output_ids_equal_pass0')}/128 {i['problems']}")
    print(f"A4 CHECK {'PASSED' if ok else 'FAILED'} ({sum(not i['problems'] for i in report)}/{len(report)})")


def a5_sources():
    """Amendment A5 contract sources, in job order per target: native, maps_full s43/s44, fusion_delta s43/s44.
    Re-derived from selection_a3.json (chosen_extended, changed); refuses unless they are exactly A5_CELLS."""
    sel = read(HERE / 'selection_a3.json'); changed = {tuple(c) for c in sel['changed']}
    cells = {k: {d: sel['chosen_extended'][k][d] for d in DOMAINS} for k in A5_KINDS}
    assert cells == A5_CELLS, f'A5 cells {cells} differ from the approved {A5_CELLS}'
    out = []
    for d in DOMAINS:
        camps = {'a3' if (k, d) in changed else 'original' for k in A5_KINDS}
        assert len(camps) == 1, f'{d}: the two arms come from different campaigns {camps}'
        camp = camps.pop()
        out.append(dict(name=f'native_{d}', domain=d, method='native', campaign=camp, entry=f'native_{d}_p0'))
        for k in A5_KINDS:
            for s in (SWEEP_SUBSET, FINAL_SUBSET):
                rid = run_id(d, s, k, cells[k][d])
                out.append(dict(name=rid, domain=d, method='mapped', campaign=camp, entry=rid, kind=k, subset=s, lr=cells[k][d]))
    return out


def a5_expected(pass0_contract, p, wrapper=None):
    """A5 contract: the completed pass-0 contract with case.l1_campaign = 'a5', the A5 wrapper hash and timing_pass = p."""
    c = copy.deepcopy(pass0_contract)
    c['case']['l1_campaign'] = A5_CAMPAIGN
    c['code']['l1/l1_eval.py'] = wrapper or sha(HERE / 'l1_eval.py')
    c['timing_pass'] = p
    return c


def a5_earlier_keys(src_name, d, method, camp):
    """Every earlier evaluation of the same checkpoint/native (tau parity reference): its campaign's plan keys, the A4
    passes, and for a native also the other campaign's native passes (same target and contract up to the campaign)."""
    out = []
    plans = {'original': read(HERE / 'validation/test_plan.json'), 'a3': read(HERE / 'validation/a3_test_plan.json')}
    if method == 'native':
        for c, plan in plans.items():
            for p in NATIVE_TEST_PASSES:
                for k in plan.get(f'native_{d}_p{p}', {}).get('keys', []):
                    out.append(dict(source=f'{c} native pass {p}', key=k))
        return out
    for i, k in enumerate(plans[camp][src_name]['keys']):
        out.append(dict(source=f'{camp} pass {plans[camp][src_name]["passes"][i]}', key=k))
    a4 = HERE / 'validation/a4_test_plan.json'
    v = read(a4).get(src_name) if a4.exists() else None
    if v:
        out += [dict(source=f'A4 pass {p}', key=k) for p, k in zip(v['passes'], v['keys'])]
    return out


def a5(src):
    import verify_contracts
    flat = verify_contracts.flat
    xcode = {p.name: sha(p) for p in sorted(X.glob('*.py'))}
    devs = {f'l1/data/dev/{d}_dev.json': sha(HERE / f'data/dev/{d}_dev.json') for d in DOMAINS}
    wrapper = sha(HERE / 'l1_eval.py')
    old = existing_keys()
    a4f = HERE / 'validation/a4_test_plan.json'
    if a4f.exists():
        old |= {k for v in read(a4f).values() for k in v['keys']}
    report, plan, ok = [], {}, True
    for e in a5_sources():
        d, camp, method = e['domain'], e['campaign'], e['method']
        pname, tname = A4_SOURCES[camp]
        p0 = read(HERE / 'validation' / pname).get(e['entry'], {})
        tmpl = read(HERE / 'validation' / tname)[f'{d}/test/{method}']
        item = dict(source=e['name'], campaign=camp, problems=[]); report.append(item)
        if not p0.get('keys') or p0.get('passes', [None])[0] != 0:
            item['problems'].append(f'{pname} has no pass-0 entry {e["entry"]}'); ok = False; continue
        k0 = p0['keys'][0]
        f0 = src / 'evaluations' / k0 / 'part0.json'
        if not f0.exists():
            item['problems'].append('pass-0 evaluation missing from the copy'); ok = False; continue
        j0 = read(f0); c0 = j0['contract']
        if not (j0['key'] == k0 == digest(c0) and j0['complete'] and not j0['preflight'] and len(j0['rows']) == 128 and j0['workers'] == 1):
            item['problems'].append('pass-0 evaluation incomplete or key mismatch')
        t0 = copy.deepcopy(tmpl); t0['timing_pass'] = 0
        if method == 'mapped':
            idx = src / 'fits_index' / f'{e["entry"]}.json'
            ix = read(idx) if idx.exists() else {}
            if not (ix.get('passed') and ix.get('export_sha256') == p0.get('export_sha256') == c0['checkpoint_sha']):
                item['problems'].append('export index missing, failed or different from the pass-0 checkpoint')
            t0['checkpoint_sha'] = p0.get('export_sha256')
        if t0 != c0 or c0['method'] != method:
            item['problems'].append('pass-0 contract differs from the audited template (+ checkpoint)')
        if c0['case'].get('l1_campaign') != (A3_CAMPAIGN if camp == 'a3' else None):
            item['problems'].append('pass-0 campaign')
        if {k: v for k, v in c0['code'].items() if not k.startswith('l1/')} != xcode or any(c0['code'].get(k) != v for k, v in devs.items()):
            item['problems'].append('evaluator directory or dev-file hashes differ from the bundle sources (the run key would differ)')
        keys = []
        for p in A5_PASSES:
            c = a5_expected(c0, p, wrapper); k = digest(c); a, b = flat(c), flat(c0)
            diff = sorted(x for x in set(a) | set(b) if a.get(x) != b.get(x))
            want = ['case.l1_campaign', 'code.l1/l1_eval.py'] + (['timing_pass'] if p else [])
            if diff != want:
                item['problems'].append(f'pass {p}: unexpected diff vs pass 0 {diff}')
            if k in old or k in keys:
                item['problems'].append(f'pass {p}: key collides with an existing key')
            rel = HERE / 'validation' / f'eval_{k}_release.json'
            if rel.exists() and not read(rel)['review'].startswith('L1 A5 '):
                item['problems'].append(f'pass {p}: a non-A5 release exists for this key')
            if (src / 'evaluations' / k).exists():
                item.setdefault('outputs_already_present', []).append(p)
            keys.append(k); item[f'diff_vs_pass0_p{p}'] = diff
        ok &= not item['problems']
        plan[e['name']] = dict(e, pass0_key=k0, pass0_job_id=j0.get('job_id'), export_sha256=p0.get('export_sha256'),
                               keys=keys, passes=list(A5_PASSES), wrapper_sha=dict(pass0=c0['code']['l1/l1_eval.py'], a5=wrapper),
                               earlier_keys=a5_earlier_keys(e['entry'], d, method, camp))
    # info: the A5 native contract does not depend on which campaign's native pass 0 it is derived from
    for d in DOMAINS:
        other = 'original' if plan[f'native_{d}']['campaign'] == 'a3' else 'a3'
        pname, _ = A4_SOURCES[other]
        k = read(HERE / 'validation' / pname).get(f'native_{d}_p0', {}).get('keys', [None])[0]
        f = src / 'evaluations' / str(k) / 'part0.json'
        if k and f.exists():
            same = digest(a5_expected(read(f)['contract'], 0, wrapper)) == plan[f'native_{d}']['keys'][0]
            plan[f'native_{d}']['info_same_key_from_other_campaign_native'] = same
            if not same:
                report.append(dict(source=f'native_{d}', problems=[f'A5 native key differs when derived from the {other} native']))
                ok = False
    write(HERE / 'audit/a5_release_audit.json', dict(stage='a5', passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(f"{i['source']:<46} {i.get('campaign', ''):<8} {'PASS' if not i['problems'] else 'FAIL'} diff p1={i.get('diff_vs_pass0_p1')} {i['problems']}"
              + (f" outputs already present for passes {i['outputs_already_present']}" if i.get('outputs_already_present') else ''))
    if not ok:
        print('NOT RELEASED'); return
    n = 0
    for name, v in plan.items():
        for p, k in zip(v['passes'], v['keys']):
            release(k, f'L1 A5 test {name} pass {p} ({v["campaign"]} pass-0 source): the completed pass-0 contract '
                       f'({v["pass0_key"][:12]}' + (f', export {v["export_sha256"][:12]}' if v['export_sha256'] else '')
                       + f') with case.l1_campaign=a5, code[l1/l1_eval.py] = the A5 wrapper and timing_pass={p}.')
            n += 1
    write(HERE / 'validation/a5_test_plan.json', plan)
    print('RELEASED', n, 'A5 evaluations for', len(plan), 'contract sources -> validation/a5_test_plan.json')


def a5_check(src):
    """After the A5 runs: every A5 evaluation is complete, has its released key and contract, evaluated exactly the
    prompts of its pass 0; all evaluations of a target ran in one Slurm job. Output-token and acceptance identity with
    pass 0 are reported (greedy decoding)."""
    plan = read(HERE / 'validation/a5_test_plan.json')
    report, ok, jobs = [], True, {}
    for name, v in plan.items():
        j0 = read(src / 'evaluations' / v['pass0_key'] / 'part0.json')
        for p, k in zip(v['passes'], v['keys']):
            item = dict(source=name, domain=v['domain'], timing_pass=p, key=k, problems=[]); report.append(item)
            f = src / 'evaluations' / k / 'part0.json'
            if not f.exists():
                item['problems'].append('missing'); ok = False; continue
            j = read(f); c = j['contract']
            if not (j['key'] == k == digest(c) == digest(a5_expected(j0['contract'], p, v['wrapper_sha']['a5']))):
                item['problems'].append('contract/key differs from the A5 release')
            if not (j['complete'] and not j['preflight'] and j['workers'] == 1 and len(j['rows']) == 128):
                item['problems'].append(f"incomplete ({len(j['rows'])}/128 rows)")
            if [(r['id'], r['input_ids']) for r in j['rows']] != [(r['id'], r['input_ids']) for r in j0['rows']]:
                item['problems'].append('prompts differ from pass 0')
            if not all(r['seconds'] > 0 for r in j['rows']):
                item['problems'].append('non-positive timings')
            o0 = {r['id']: r for r in j0['rows']}
            item.update(job_id=j.get('job_id'), gpu_name=j.get('gpu_name'),
                        info_output_ids_equal_pass0=sum(r['output_ids'] == o0[r['id']]['output_ids'] for r in j['rows'] if r['id'] in o0),
                        info_acceptance_equal_pass0=sum(r['acceptance_lengths'] == o0[r['id']]['acceptance_lengths'] for r in j['rows'] if r['id'] in o0))
            jobs.setdefault(v['domain'], set()).add(j.get('job_id'))
            ok &= not item['problems']
    one_job = {d: sorted(map(str, js)) for d, js in jobs.items()}
    for d, js in one_job.items():
        if len(js) != 1:
            report.append(dict(source=f'{d} (all)', problems=[f'evaluations of {d} ran in several jobs {js}'])); ok = False
    write(HERE / 'audit/a5_check.json', dict(stage='a5_check', passed=ok, jobs_per_target=one_job, cases=report, timestamp=now()))
    for i in report:
        print(f"{i['source']:<46} p{i.get('timing_pass')} {'PASS' if not i['problems'] else 'FAIL'} job={i.get('job_id')} "
              f"outputs==p0 {i.get('info_output_ids_equal_pass0')}/128 acc==p0 {i.get('info_acceptance_equal_pass0')}/128 {i['problems']}")
    print('jobs per target', one_job)
    print(f"A5 CHECK {'PASSED' if ok else 'FAILED'} ({sum(not i['problems'] for i in report)}/{len(report)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['preflight', 'dev', 'test', 'a3_preflight', 'a3_dev', 'a3_test', 'a4', 'a4_check', 'a5', 'a5_check'], required=True)
    ap.add_argument('src')
    a = ap.parse_args(); src = Path(a.src)
    if a.stage == 'preflight':
        preflight(src)
    elif a.stage == 'a3_preflight':
        a3_preflight(src)
    elif a.stage == 'a4':
        a4(src)
    elif a.stage == 'a4_check':
        a4_check(src)
    elif a.stage == 'a5':
        a5(src)
    elif a.stage == 'a5_check':
        a5_check(src)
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
