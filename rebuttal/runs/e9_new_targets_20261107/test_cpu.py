#!/usr/bin/env python3
"""CPU tests for the E9/L8 package (local; no GPU, no network, no Turing). Writes audit/cpu_tests.json.

  python3 test_cpu.py
"""
import importlib.util
import json
import os
import random
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e9 as C  # noqa: E402

RESULTS = {}


def test(fn):
    try:
        fn(); RESULTS[fn.__name__] = 'PASS'
    except Exception:  # noqa: BLE001
        RESULTS[fn.__name__] = 'FAIL: ' + traceback.format_exc()[-1500:]
    print(fn.__name__, RESULTS[fn.__name__][:300], flush=True)
    return fn


def paper_ppp():
    sys.path.insert(0, str(C.X)); sys.modules.pop('common', None)
    spec = importlib.util.spec_from_file_location('ppp', C.X / 'prepare_prompt_pools.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


@test
def t01_selection_record():
    import select_targets
    cand = select_targets.check()
    acc = {a['id']: a for a in cand['accepted']}
    for d, t in C.TARGETS.items():
        a = acc[t['repo']]
        assert a['sha'] == t['revision'] and a['rank'] == t['rank'] and a['downloads'] == t['downloads'] and a['domain'] == t['domain']
        assert a['config']['r'] == t['r'] and a['config']['lora_alpha'] == t['alpha'] and a['licence'] == [t['licence']]
        assert a['dataset_sha'][t['dataset']] == t['dataset_revision']
    assert [a['id'] for a in cand['accepted']] == [C.TARGETS['nacha']['repo'], C.TARGETS['medical']['repo']]


@test
def t02_prompt_data_integrity():
    prov = C.read(HERE / 'data/prompts_provenance.json')
    for d in C.DOMAINS:
        p = prov['targets'][d]
        for rel, want in p['files'].items():
            assert C.sha(HERE / rel) == want, rel
        subs = {s: C.read(HERE / f'data/prompt_data/4b_{d}_subset{s}.json') for s in C.SUBSETS}
        ev = C.read(HERE / f'data/eval/4b_{d}_eval.json'); warm = C.read(HERE / f'data/eval/4b_{d}_warmup.json')
        assert len(ev) == C.EVAL_N and len({r['group_id'] for r in ev}) == C.EVAL_N
        fit_ids = set()
        for s, sub in subs.items():
            ids = [r['group_id'] for r in sub['rows']]
            assert len(ids) == len(set(ids)) == C.FIT_EXAMPLES == sub['examples'] and sub['subset_seed'] == s and sub['pool_unique'] > C.FIT_EXAMPLES
            assert C.digest({k: v for k, v in sub.items() if k != 'contract'}) == sub['contract'] == p['subset_contracts'][str(s)]
            inv = C.read(HERE / f'data/cache_inventory/4b_{d}_subset{s}.json')
            assert inv['selection_contract'] == sub['contract'] and sorted(inv['missing_ids']) == sorted(ids)
            fit_ids |= set(ids)
        reuse = C.read(HERE / f'data/reuse/4b_{d}_empty_reuse.json')
        assert reuse['approved_records'] == {} and reuse['passed'] and reuse['manual_audit'] and reuse['scope'] == f'4b_{d}'
        assert all(reuse['inventory_sha256'][str(s)] == C.sha(HERE / f'data/cache_inventory/4b_{d}_subset{s}.json') for s in C.SUBSETS)
        assert not fit_ids & {r['group_id'] for r in ev}
        assert [r['group_id'] for r in warm] == [r['group_id'] for r in subs[43]['rows'][:8]]
        assert p['checks']['question_key_overlap'] == p['checks']['token_overlap'] == p['checks']['alnum_text_overlap'] == 0


@test
def t03_key_functions_are_the_papers():
    import prompt_sources as ps
    m = paper_ppp()
    rng = random.Random(0)
    for _ in range(200):
        s = ''.join(rng.choice('ab c\n\t1.') for _ in range(rng.randint(0, 30)))
        assert m.text_key(s) == ps.text_key(s)
        row = dict(messages=[dict(role='system', content=s), dict(role='user', content=s[::-1]), dict(role='user', content=s)])
        assert m.user_text(row) == ps.user_text(row) and m.question_key(row) == ps.question_key(row)
    for d in C.DOMAINS:
        ev = C.read(HERE / f'data/eval/4b_{d}_eval.json')
        assert all(r['group_id'] == f'{d}/{m.question_key(r)}' for r in ev)


@test
def t04_store_scope_reproduces_subsets():
    """The paper's store_scope on the saved pool and evaluation rows reproduces both subset contracts (needs sources/)."""
    m = paper_ppp()
    prov = C.read(HERE / 'data/prompts_provenance.json')
    for d in C.DOMAINS:
        pool_file = HERE / prov['targets'][d]['pool_file']['path']
        if not pool_file.exists():
            print('  skip (sources/ absent)', d); continue
        assert C.sha(pool_file) == prov['targets'][d]['pool_file']['sha256']
        pool = C.read(pool_file)
        with tempfile.TemporaryDirectory() as tmp:
            m.OUT = Path(tmp)
            m.store_scope(f'4b_{d}', pool['rows'], [], C.read(HERE / f'data/eval/4b_{d}_eval.json'), C.FIT_EXAMPLES, pool['provenance'])
            for s in C.SUBSETS:
                assert C.read(Path(tmp) / f'4b_{d}_subset{s}.json')['contract'] == prov['targets'][d]['subset_contracts'][str(s)]


@test
def t05_static_transformations():
    import verify_contracts
    assert verify_contracts.static()


@test
def t06_collector_wrapper_setup():
    import e9_s1
    mod = e9_s1.install(e9_s1.build_module(HERE / 'data', e9_s1.SCOPES))
    for d in C.DOMAINS:
        case, rows, sel = mod.setup(f'4b_{d}')
        union = {r['group_id'] for s in C.SUBSETS for r in C.read(HERE / f'data/prompt_data/4b_{d}_subset{s}.json')['rows']}
        assert case == C.e9_case(d) and [r['group_id'] for r in rows] == sorted(union) and len(sel) == 2
    ident = e9_s1.install(e9_s1.build_module(C.X, e9_s1.PAPER_SCOPES))
    case, rows, _ = ident.setup('4b_math')
    assert len(rows) == 2705 and case['adapter'] == 'model_staging/qwen3_4b_math_lora_20260906/math_grpo'   # = L1's regenerated math records
    for k in ('common', 'evaluate'):
        sys.modules.pop(k, None)


@test
def t07_evaluator_wrapper_cases():
    import e9_eval
    for base in (False, True):
        mod = e9_eval.install(e9_eval.build_module(), base)
        for d in C.DOMAINS:
            c = mod.resolve_case(SimpleNamespace(pair=None, size='4b', domain=d, method='native', temperature=0.0))
            assert c == (dict(C.e9_case(d), adapter=None, e9_headroom='base_target') if base else C.e9_case(d))
        c = mod.resolve_case(SimpleNamespace(pair=None, size='4b', domain='math', method='native', temperature=0.0))
        paper = C.read(HERE / 'data/reference/paper_eval_contracts.json')['contracts']['4b_math/native']['contract']['case']
        assert c == (dict(paper, adapter=None, e9_headroom='base_target') if base else paper)
    for k in ('common', 'evaluate'):
        sys.modules.pop(k, None)


@test
def t08_historical_common_transformation():
    import e9_fit
    src = (e9_fit.HIST / 'common.py').read_text()
    _, tree = e9_fit.common_tree()

    def run(code, domain, extra):
        os.environ['SD_DOMAIN'] = domain
        ns = dict(__name__='common', __file__=str(e9_fit.HIST / 'common.py'), **extra)
        exec(compile(code, str(e9_fit.HIST / 'common.py'), 'exec'), ns)
        return {k: v for k, v in ns.items() if isinstance(v, (str, int, float)) or type(v).__name__.endswith('Path')}
    try:
        a = run(src, 'math', {}); b = run(tree, 'math', dict(DOMAINS=e9_fit.PAPER_DOMAINS + C.DOMAINS))
        b.pop('DOMAINS', None)
        assert {k: str(v) for k, v in a.items() if k != '__builtins__'} == {k: str(v) for k, v in b.items() if k != '__builtins__'}
        for d in C.DOMAINS:
            assert run(tree, d, dict(DOMAINS=e9_fit.PAPER_DOMAINS + C.DOMAINS))['DOMAIN'] == d
            try:
                run(src, d, {})
            except AssertionError:
                pass
            else:
                raise AssertionError('original common.py should reject the new domain')
    finally:
        os.environ.pop('SD_DOMAIN', None)


@test
def t09_parameter_counts_match_l1():
    spec = importlib.util.spec_from_file_location('common_l1', C.ROOT / 'rebuttal/runs/l1_lora_sweep_20261107/common_l1.py')
    l1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(l1)
    for k, v in C.KIND_PARAMS.items():
        assert l1.KIND_PARAMS[k] == v, k     # verified on the meta device by L1 test_cpu.py T3


@test
def t10_jobs_render():
    import make_jobs
    for st in make_jobs.STAGES:
        for opt in (False, True):
            jobs = make_jobs.stage_jobs(st, opt, opt, opt)
            for j in jobs:
                assert j['gpus'] in (0, 1, 2) and j['limit'] >= j['est']
                if not j['gpus']:
                    assert j['cpus'] <= 2 and int(j['mem'][:-1]) <= 16
                script = j['args'][0]
                assert (C.ROOT / script).is_file(), script
    assert len(make_jobs.stage_jobs('test', False, False, False)) == 2 * (3 + 2 * 3 + 2 * 1)


@test
def t11_policy_all_false():
    pol = C.read(HERE / 'execution_policy.json')
    assert all(v is False for k, v in pol.items() if k != 'note') and len(pol) >= 13


@test
def t12_pinned_sources():
    import pinned
    assert len(pinned.verify()) == len(pinned.PINNED)


@test
def t13_contract_formulas():
    import audit_fits
    import audit_s1
    import audit_evals
    ref = C.read(HERE / 'data/reference/paper_fit_contracts.json')['4b_math_subset43_maps_full']['contract']
    ours = audit_fits.contract(ref['manifest'], 'maps_full', ref['pins'])
    assert set(ours) == set(ref) and all(ours[k] == ref[k] for k in ref if k != 'implementation')
    assert C.digest(dict(ours, implementation=ref['implementation'])) == C.read(HERE / 'data/reference/paper_fit_contracts.json')['4b_math_subset43_maps_full']['key']
    for d in C.DOMAINS:
        art = audit_s1.expected_artifacts(d)
        assert len(art) == 16 and sum(C.ADAPTER[d] in k for k in art) == 2 and not any('math_lora' in k for k in art)
        pc = C.read(HERE / 'data/reference/paper_eval_contracts.json')['contracts']['4b_math/native']['contract']
        ea = audit_evals.expected_artifacts(d, pc)
        math_files = sum('math_lora' in k for k in pc['artifact_sha256'])        # 4: the paper adapter dir also holds 2 bookkeeping JSONs
        assert sum(C.ADAPTER[d] in k for k in ea) == 2 and len(ea) == len(pc['artifact_sha256']) - math_files + 2


@test
def t14_bind_selected_preconditions():
    for d in C.DOMAINS:
        for s in C.SUBSETS:
            sub = C.read(HERE / f'data/prompt_data/4b_{d}_subset{s}.json')
            assert sub['pool_unique'] > sub['examples'] and sub['new_vs_original'] > 0 and sub['previous_subset_overlap'] is None or s == 44


@test
def t15_bundle_excludes_sources():
    spec = importlib.util.spec_from_file_location('bcb', C.ROOT / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py')
    b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    import check_bundle
    b.TREES = b.TREES + check_bundle.EXTRA_TREES
    files = b.members([C.PKG_REL])
    assert not any('/sources/' in f for f in files if f.startswith(C.PKG_REL))
    assert f'{C.PKG_REL}/data/prompt_data/4b_nacha_subset43.json' in files


if __name__ == '__main__':
    ok = all(v == 'PASS' for v in RESULTS.values())
    C.write(HERE / 'audit/cpu_tests.json', dict(passed=ok, results=RESULTS))
    print(f'{sum(v == "PASS" for v in RESULTS.values())}/{len(RESULTS)} tests pass')
    sys.exit(0 if ok else 1)
