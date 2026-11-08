#!/usr/bin/env python3
"""Evaluation gates (CPU, local): audit bounded evaluation preflights, then derive and stage the releases.

  python3 audit_evals.py --stage preflight <node package copy>   -> templates + native test releases (3 passes per target)
  python3 audit_evals.py --stage test <node package copy> [--o1]  -> mapped test releases for every audited export
  python3 audit_evals.py --stage headroom <node package copy>     -> base-target headroom releases (1 pass per target)

A canonical evaluation contract has no preflight flag, so a full run's contract is the audited bounded preflight's
contract of the same (target, method) with only `checkpoint_sha` (from fits_index/<run>.json, export_index.py's
independent audit) and `timing_pass` replaced. Preflight checks (new targets, native and mapped):
  complete bounded run (8 length-stratified prompts), positive timings, timing pass 0; case == common_e9.e9_case(d);
  eval_sha/warmup_sha == the package files; every other field equal to the paper's 4B math evaluation contract of the
  same method (cap 2048, greedy, seed, timer, precision, attention, target/draft config, upstream, versions, engine,
  evaluate.py/common.py code) except artifact pins of the adapter (= the pinned Hub files), checkpoint_sha and the
  e9/* code-map entries; the 8 prompts' input IDs equal the local rendering of the evaluation file (base tokenizer).
Identity (evpf_identity_math_native): the wrapper's contract for the paper math cell equals L1's audited math
template except the wrapper entries of the code map (l1/* -> e9/*); its outputs are compared (info) with the paper's
own Table-2 math native outputs.
"""
import argparse
import copy
import datetime
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_e9 import (ROOT, DOMAINS, SCOPE, TARGETS, ADAPTER, EVAL, WARMUP, NODE_ROOT, SUBSETS, PRIMARY_KINDS, OPTIONAL_KINDS,  # noqa: E402
                       TEST_PASSES, NATIVE_PASSES, O1_BODY_PASSES, HEADROOM_TARGETS, e9_case, run_id, digest, read, sha, write)

PAPER = read(HERE / 'data/reference/paper_eval_contracts.json')
L1REF = read(HERE / 'data/reference/l1_reference.json')
AUX = {'monitor_e2.py', 'restore_t4_native.py', 'restore_t4_target.py', 'test_timing.py', 'timing_matrix.py'}
SAME = ['cap', 'temperature', 'seed', 'sampling_seed_policy', 'timing_smoke', 'timer_contract', 'top_p', 'top_k', 'precision', 'attention',
        'target_config_sha', 'draft_config_sha', 'upstream_sha', 'profile_bridge', 'trace_prompts', 'trace_only', 'bridge_generator_sha',
        'engine', 'versions']
CRITICAL = ['evaluate.py', 'common.py']


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def release(key, review):
    write(HERE / 'validation' / f'eval_{key}_release.json', dict(passed=True, manual_audit=True, contract=key, timestamp=now(), review=review))


def domain_of(c):
    for d in DOMAINS:
        if c['case'].get('adapter') == ADAPTER[d] or c['case'].get('eval') == EVAL[d]:
            return d
    return 'math' if c['case'].get('adapter') == 'model_staging/qwen3_4b_math_lora_20260906/math_grpo' else None


def expected_artifacts(d, paper_c):
    out = {k: v for k, v in paper_c['artifact_sha256'].items() if 'math_lora' not in k}
    for name, want in TARGETS[d]['files'].items():
        out[f'{NODE_ROOT}/{ADAPTER[d]}/{name}'] = want
    return out


def rendered_inputs(d):
    sys.path.insert(0, str(HERE))
    import prompt_sources
    tok = prompt_sources.tokenizer()
    return {r['group_id']: tok.apply_chat_template(r['messages'], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)
            for r in read(ROOT / EVAL[d])}


def preflight(src):
    found = {}
    for f in sorted(src.glob('preflight_eval/*/part0.json')):
        j = read(f); c = j['contract']
        if c['case'].get('e9_headroom'):
            continue
        found.setdefault((domain_of(c), c['method']), []).append(j)
    report, ok, templates = [], True, {}
    for d in DOMAINS:
        inputs = rendered_inputs(d)
        for method in ('native', 'mapped'):
            item = dict(cell=f'{d}/{method}', problems=[])
            runs = found.get((d, method), [])
            if len(runs) != 1:
                item['problems'].append(f'{len(runs)} preflights'); ok = False; report.append(item); continue
            j = runs[0]; c = j['contract']; rows = j['rows']; pc = PAPER['contracts'][f'4b_math/{method}']['contract']
            if not (j['complete'] and j['preflight'] and len(rows) == 8) or c['timing_pass'] != 0 or not all(r['seconds'] > 0 for r in rows):
                item['problems'].append('incomplete bounded run / timings')
            if c['case'] != e9_case(d) or c['eval_sha'] != sha(ROOT / EVAL[d]) or c['warmup_sha'] != sha(ROOT / WARMUP[d]):
                item['problems'].append('case / evaluation or warmup file')
            for k in SAME:
                if c.get(k) != pc.get(k):
                    item['problems'].append(f'{k} differs from the paper 4B contract')
            for k in CRITICAL:
                if c['code'].get(k) != pc['code'].get(k):
                    item['problems'].append(f'evaluator code {k} differs')
            extra = sorted(k for k in set(c['code']) ^ set(pc['code']) if not (k.startswith('e9/') or k in AUX))
            if extra:
                item['problems'].append(f'unexpected code-map entries {extra}')
            if c['artifact_sha256'] != expected_artifacts(d, pc):
                item['problems'].append('artifact pins (target/draft/tokenizer must be the paper\'s; adapter = pinned Hub files)')
            if (method == 'mapped') != bool(c['checkpoint_sha']):
                item['problems'].append('checkpoint presence')
            item['inputs_equal_local_rendering'] = sum(inputs.get(r['id']) == r['input_ids'] for r in rows)
            if item['inputs_equal_local_rendering'] != len(rows):
                item['problems'].append('prompt token IDs differ from the local rendering (check transformers versions)')
            item['caps'] = [r['cap'] for r in rows]
            item['passed'] = not item['problems']; ok &= item['passed']
            templates[f'{d}/{method}'] = c
            report.append(item)
    # identity cell: the paper's math native preflight through this wrapper vs L1's audited template
    item = dict(cell='identity math/native', problems=[])
    runs = found.get(('math', 'native'), [])
    if len(runs) != 1:
        item['problems'].append(f'{len(runs)} identity preflights')
    else:
        c = runs[0]['contract']; t = L1REF['eval_templates']['math/test/native']
        a = {k: v for k, v in c.items() if k != 'code'}; b = {k: v for k, v in t.items() if k != 'code'}
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        code_diff = sorted(k for k in set(c['code']) | set(t['code']) if c['code'].get(k) != t['code'].get(k))
        bad_code = [k for k in code_diff if not (k.startswith('e9/') or k.startswith('l1/') or k in AUX)]
        item.update(fields_differing_from_l1=diff, code_entries_differing=code_diff)
        if diff or bad_code:
            item['problems'].append(f'identity contract differs from L1 outside the wrapper code entries: {diff} {bad_code}')
        ref = PAPER['math_native_rows']
        item['info_inputs_equal_paper'] = sum(ref.get(r['id'], {}).get('input') == digest(r['input_ids']) for r in runs[0]['rows'])
        item['info_outputs_prefix_equal_paper'] = sum(ref.get(r['id'], {}).get('output', [])[:len(r['output_ids'])] == r['output_ids'] for r in runs[0]['rows'])
    item['passed'] = not item['problems']; ok &= item['passed']; report.append(item)
    write(HERE / 'audit/eval_preflight_audit.json', dict(passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(f"{i['cell']:<24} {'PASS' if i.get('passed') else 'FAIL'} {i['problems']}")
    if not ok:
        print('NOT RELEASED'); return
    write(HERE / 'validation/eval_templates.json', templates)
    n = 0
    for d in DOMAINS:
        for p in NATIVE_PASSES:
            c = copy.deepcopy(templates[f'{d}/native']); c['timing_pass'] = p
            release(digest(c), f'E9 native {d} pass {p}: audited bounded preflight contract with timing_pass={p}.'); n += 1
    print('RELEASED', n, 'native evaluations; templates staged')


def test(src, o1):
    templates = read(HERE / 'validation/eval_templates.json'); plan = {}
    kinds = PRIMARY_KINDS + OPTIONAL_KINDS
    for d in DOMAINS:
        for k in kinds:
            passes = TEST_PASSES[k] + (O1_BODY_PASSES if (o1 and k == 'body_r128') else [])
            for s in SUBSETS:
                rid = run_id(d, s, k); idx = src / 'fits_index' / f'{rid}.json'
                if not idx.exists():
                    if k in PRIMARY_KINDS:
                        plan[rid] = dict(skipped='no export index (fit missing or diverged)')
                    continue
                e = read(idx)
                if not e['passed']:
                    plan[rid] = dict(skipped='export audit failed'); continue
                keys = []
                for p in passes:
                    c = copy.deepcopy(templates[f'{d}/mapped']); c['checkpoint_sha'] = e['export_sha256']; c['timing_pass'] = p
                    keys.append(digest(c))
                    release(keys[-1], f'E9 test {rid} pass {p}: audited preflight contract with checkpoint_sha of the independently '
                                      f'audited export ({e["export_sha256"][:12]}) and timing_pass={p}.')
                plan[rid] = dict(export_sha256=e['export_sha256'], keys=keys, passes=passes)
    write(HERE / 'validation/test_plan.json', plan)
    print('test releases staged for', sum('keys' in v for v in plan.values()), 'checkpoints; skipped', [k for k, v in plan.items() if 'skipped' in v])


def headroom(src):
    """Base-target preflights: the LoRA-target native contract of the same target with adapter=None and the marker."""
    report, ok = [], True
    found = {}
    for f in sorted(src.glob('preflight_eval/*/part0.json')):
        j = read(f); c = j['contract']
        if c['case'].get('e9_headroom') == 'base_target':
            found.setdefault(c['case']['eval'], []).append(j)
    for name, (size, d) in HEADROOM_TARGETS.items():
        lora_case = e9_case(d) if d in DOMAINS else PAPER['contracts'][f'{name}/native']['contract']['case']
        want_case = dict(lora_case, adapter=None, e9_headroom='base_target')
        item = dict(target=name, problems=[])
        runs = found.get(lora_case['eval'], [])
        if not runs:
            item['problems'].append('no base-target preflight (8B runs need --headroom8b staging)'); report.append(item); continue
        j = runs[0]; c = j['contract']
        if c['case'] != want_case or not j['complete'] or c['method'] != 'native' or c['timing_pass'] != 0:
            item['problems'].append('case / completeness')
        if any(ADAPTER.get(d, '\0') in k for k in c['artifact_sha256']) and c['case']['tokenizer'] != c['case'].get('adapter'):
            item['problems'].append('adapter weights hashed although adapter=None')
        item['passed'] = not item['problems']; ok &= item['passed']
        if item['passed']:
            release(digest(c), f'E9 headroom base-target {name}: audited bounded base-target preflight contract, timing_pass 0.')
        report.append(item)
    write(HERE / 'audit/headroom_preflight_audit.json', dict(passed=ok, cases=report, timestamp=now()))
    for i in report:
        print(i['target'], 'PASS' if i.get('passed') else 'FAIL', i['problems'])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=['preflight', 'test', 'headroom'], required=True); ap.add_argument('src')
    ap.add_argument('--o1', action='store_true')
    a = ap.parse_args(); src = Path(a.src)
    if a.stage == 'preflight':
        preflight(src)
    elif a.stage == 'test':
        test(src, a.o1)
    else:
        headroom(src)


if __name__ == '__main__':
    main()
