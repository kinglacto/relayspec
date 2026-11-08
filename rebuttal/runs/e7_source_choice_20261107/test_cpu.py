#!/usr/bin/env python3
"""E7 CPU tests (local; temporary files only under this package's .test_tmp/, removed at the end).

  python3 -B test_cpu.py            -> audit/cpu_tests.json

T1  pins; verify_contracts static: inverse bridge transform == original AST (evaluate.py, collect_missing.py); every
    T5 config field equals its T3/T4 origin; e7_fit rebinds exactly HERE/execution_guard/source_hashes/read.
T2  bridge semantics: the transformed evaluate resolves T1/T2/T4 cases exactly like the original; T5 resolves to the
    Qwen3-4B DFlash drafter + Llama-3.2-3B target; T3 to the Llama-3.1-8B DFlash drafter; capture module for T5 sees BRIDGE.
T3  e7_collect.prepare == run_pair_collection.prepare except the rendering (contract identical up to 'e7_rendering';
    prepared rows identical; preflight selection identical); rendering passes date_string '11 Sep 2026' + enable_thinking False.
T4  e7_align: the unchanged t4_alignment_cache memo and build_t4_alignment_cache.work() write/read under the T5 capture
    folder; second call is a cache hit; descriptor has the original's fields (+ pair).
T5  proxy probe = first 256 manifest indices not presented in updates 1..512 of fit_cross's seed-42 order.
T6  proxy errors(): feature + context error == interfaces.Reconstruction.forward on one record (the paper's objective);
    a perfect map gives zero error.
T7  aggregate decision rule on synthetic evaluation files: CONFIRMED / REFUTED / INCONCLUSIVE; replication column.
T8  release eval_preflight derives 28 evaluation keys (2 pairs x 4 workloads x passes 0-2 + 4 AR) from 6 audited
    preflight contracts; substituted T3 gsm/code contracts carry the pinned eval sha.
T9  make_jobs: all stages render, bash -n, CPU jobs <= 2 CPUs/16G, fits 2 GPUs, core <= 9.05 GPU-h, no scancel.
T10 execution_policy all false; guards refuse; e7_eval.check_argv refuses wrong pair/checkpoint/temperature/method.
T11 node_check 'stage' role passes locally; expected model hashes cover both source drafters and the Llama-3.2-3B pins.
"""
import copy
import json
import random
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

TMP = HERE / '.test_tmp'
RESULTS = {}


def test(fn):
    def run():
        try:
            fn()
            RESULTS[fn.__name__] = 'PASS'
        except (Exception, SystemExit):
            RESULTS[fn.__name__] = 'FAIL\n' + traceback.format_exc()
    return run


@test
def T1_static():
    import verify_contracts as V
    s = V.static()
    assert s['transforms_identity'] and s['paper_t4_refs'] == 4


@test
def T2_bridge_semantics():
    import paper_bridge as B
    sys.path.insert(0, str(E.EXPANSION))
    import evaluate as original
    ev = B.load('evaluate.py', 'e7_test_eval')
    for pair in ('T1', 'T2', 'T4'):
        for method in ('mapped', 'native'):
            a = SimpleNamespace(pair=pair, task='math', method=method)
            assert ev.resolve_case(a) == original.resolve_case(a), (pair, method)
    t5 = ev.resolve_case(SimpleNamespace(pair='T5', task='code', method='mapped'))
    assert t5['draft'] == 'model_staging/dflash_qwen3_4b/draft' and t5['target'] == E.LLAMA3B and t5['source_model'] == 'model_staging/dflash_qwen3_4b/target'
    t3 = ev.resolve_case(SimpleNamespace(pair='T3', task='code', method='mapped'))
    assert t3['draft'] == 'model_staging/phase2_llama/llama8-draft' and t3['layers'] == t5['layers'] == [1, 7, 13, 19, 25]
    assert 'T5' in ev.BRIDGE and 'T3' not in ev.BRIDGE and 'T4' in ev.BRIDGE
    cm = B.load('collect_missing.py', 'e7_test_cm')
    assert cm.read(cm.ROOT / 'experiments/dflash_phase2_20260913/configs/T5.json')['tokenizer_contract'] == 'sequence_bridge_source_labels'
    assert cm.read(cm.ROOT / 'experiments/dflash_phase2_20260913/configs/T3.json')['pair'] == 'T3'


class FakeTok:
    calls = []

    def apply_chat_template(self, messages, **kw):
        FakeTok.calls.append(kw)
        text = json.dumps(messages, sort_keys=True) + str(sorted(kw.items()))
        return [len(text) % 1000] + [ord(c) % 251 for c in messages[0]['content'][:40]]


@test
def T3_prepare_equivalence():
    import ast
    import importlib.metadata
    import transformers
    import e7_collect as C
    rpc = C.rpc
    saved = dict(version=importlib.metadata.version, tok=transformers.AutoTokenizer.from_pretrained, here=rpc.HERE, base=rpc.BASE, ap=rpc.artifact_paths,
                 rows=rpc.released_rows, chat=rpc.chat_ids, cap=C._paper_artifact_paths, out=C.OUT)
    try:
        transformers.AutoTokenizer.from_pretrained = lambda *a, **k: FakeTok()
        real_version = importlib.metadata.version
        importlib.metadata.version = lambda name: 'not-installed-locally' if name == 'vllm' else real_version(name)
        stub = lambda case, pair: [HERE / 'common_e7.py', E.EXPANSION / 'collect_missing.py']   # no model files locally
        rpc.artifact_paths = stub
        C._paper_artifact_paths = stub
        rpc.BASE = HERE                      # both contracts hash this package's frozen cohort
        rpc.HERE = TMP / 'rpc'
        C.OUT = TMP / 'e7'
        rows = C.frozen_rows()
        rpc.released_rows = lambda domain: [dict(r, prompt_token_ids_by_family={'qwen': C.render(FakeTok(), r['messages'])}) for r in rows]
        rpc.chat_ids = lambda tokenizer, messages, pair: C.render(tokenizer, messages)
        # the ORIGINAL rpc.prepare function, compiled from the pinned file into rpc's namespace
        tree = ast.parse(Path(rpc.__file__).read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'prepare')
        ns = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), rpc.__file__, 'exec'), rpc.__dict__, ns)
        orig_prepare = ns['prepare']
        for pre in (False, True):
            case_a, _, prep_a, con_a, key_a, _ = orig_prepare(E.GEN_PAIR, E.DOMAIN, pre)
            case_b, _, prep_b, con_b, key_b, folder_b = C.prepare(E.GEN_PAIR, E.DOMAIN, pre)
            assert case_a == case_b and prep_a == prep_b, 'prepared rows differ'
            con_b = dict(con_b)
            extra = con_b.pop('e7_rendering')
            assert con_a == con_b, 'contract differs beyond e7_rendering'
            assert extra['date_string'] == '11 Sep 2026' and key_b == E.digest(dict(con_b, e7_rendering=extra))
            assert folder_b.name == key_b and folder_b.parents[2].name == ('preflight_pair_collection' if pre else 'pair_collection')
        assert FakeTok.calls and all(c.get('date_string') == '11 Sep 2026' and c.get('enable_thinking') is False for c in FakeTok.calls)
    finally:
        transformers.AutoTokenizer.from_pretrained = saved['tok']
        importlib.metadata.version = saved['version']
        rpc.HERE, rpc.BASE, rpc.artifact_paths, rpc.released_rows, rpc.chat_ids = saved['here'], saved['base'], saved['ap'], saved['rows'], saved['chat']
        C._paper_artifact_paths = saved['cap']
        C.OUT = saved['out']


@test
def T4_alignment_memo():
    import e7_align as A
    gen = TMP / 'gen' / 'abc123'
    (gen / 'rollouts').mkdir(parents=True)
    old = A.generation_folder
    A.generation_folder = lambda: gen
    try:
        A.rebind()
        assert A.t4c.folder is A.t5_folder
        ids = [1, 2, 3, 4, 5, 6]
        f = gen / 'rollouts' / 'x.json'
        f.write_text(json.dumps(dict(id='r1', full_ids=ids, prompt_token_ids=ids[:2], output_ids=ids[2:])))
        calls = []

        def fake_align(i, pl, s, t, candidate_positions=None):
            calls.append(1)
            return dict(blocks=[dict(target_anchor=1, source_anchor=1)], source_ids=list(i))
        A.builder.SOURCE = A.builder.TARGET = None
        A.builder.ALIGN, A.builder.PIN, A.builder.DOMAIN = fake_align, 'pin0', 'math'
        r1 = A.builder.work(str(f)); r2 = A.builder.work(str(f))
        assert r1['cached'] is False and r2['cached'] is True and len(calls) == 1
        p = A.t4c.path_for('math', ids, 'pin0')
        assert str(p).startswith(str(gen / 'capture_T5' / 'alignment_cache')) and A.t4c.read_cache('math', ids, 'pin0')['source_ids'] == ids
        import inspect
        src = inspect.getsource(A.t4c.descriptor)
        for field in ('domain', 'collection_contract', 'tokenizer_files', 'alignment_sha', 'versions', 'prompt_length', 'block_size', 'candidate_positions'):
            assert field in src and field in inspect.getsource(A.descriptor_t5)
    finally:
        A.generation_folder = old


@test
def T5_probe():
    import e7_proxy as P
    idx = P.probe_indices()
    order = list(range(E.COUNT)); random.Random(42).shuffle(order)
    assert len(idx) == 256 == len(set(idx)) and not set(idx) & set(order[:4096]) and idx == sorted(idx)
    assert P.probe_indices() == idx


@test
def T6_proxy_matches_objective():
    import torch
    import e7_proxy as P
    sys.path.insert(0, str(E.PHASE2))
    from interfaces import Interface, Reconstruction
    torch.manual_seed(0)
    ds, dt, n = 8, 6, 11
    fusion = torch.randn(ds, 5 * ds)
    gain = torch.rand(ds) + 0.5
    itf = Interface(fusion, dt, 'fivew')
    rec = Reconstruction(itf, gain, 1e-6)
    x, y = torch.randn(n, 5 * dt), torch.randn(n, 5 * ds)
    e = P.errors(itf.maps().detach(), fusion, gain, 1e-6, [(x, y)], dt, ds)
    ref = float(rec(x[None], y[None], torch.ones(1, n)).detach())
    assert abs(e['feature_error'] + e['context_error'] - ref) < 1e-4, (e, ref)
    y_perfect = itf.map_features(x).detach()
    e0 = P.errors(itf.maps().detach(), fusion, gain, 1e-6, [(x, y_perfect)], dt, ds)
    assert e0['feature_error'] < 1e-6 and e0['context_error'] < 1e-6


def synth_copy(root, tps, taus, pred):
    for pair in E.PAIRS:
        for t in E.TASKS:
            rows = [dict(id=i, output_ids=[0] * 100, seconds=100 / tps[pair][t], finish_reason='stop', acceptance_lengths=[taus[pair][t]] * 10) for i in range(128)]
            c = dict(case=dict(pair=pair, eval=f'experiments/dflash_phase2_20260913/data/workloads/llama/{t}_confirmation.json'), method='mapped', timing_pass=0)
            d = root / 'evaluations' / f'{pair}_{t}'
            d.mkdir(parents=True, exist_ok=True)
            (d / 'part0.json').write_text(json.dumps(dict(contract=c, rows=rows, complete=True, key=f'{pair}_{t}')))
    (root / 'validation').mkdir(parents=True, exist_ok=True)
    (root / 'validation/proxy_release.json').write_text(json.dumps(dict(prediction=dict(predicted_winner=pred), proxies={}, timestamp='t')))


@test
def T7_aggregate_decision():
    base = {t: 100.0 for t in E.TASKS}
    cases = [('CONFIRMED', {'T3': {t: 120.0 for t in E.TASKS}, 'T5': base}, 'T3'),
             ('REFUTED', {'T3': {t: 120.0 for t in E.TASKS}, 'T5': base}, 'T5'),
             ('INCONCLUSIVE', {'T3': {t: 101.0 for t in E.TASKS}, 'T5': base}, 'T3'),
             ('INCONCLUSIVE', {'T3': dict(math=200.0, gsm=200.0, code=90.0, chat=90.0), 'T5': base}, 'T3')]
    for i, (want, tps, pred) in enumerate(cases):
        root = TMP / f'agg{i}'
        synth_copy(root, tps, {p: {t: 4.0 for t in E.TASKS} for p in E.PAIRS}, pred)
        p = subprocess.run([sys.executable, '-B', str(HERE / 'aggregate.py'), str(root), str(root)], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-2000:]
        r = json.loads((root / 'results.json').read_text())
        assert r['decision']['throughput_verdict'] == want, (i, r['decision'])
        assert r['decision']['acceptance_verdict'] == 'INCONCLUSIVE'
        assert abs(r['replication_T3']['math']['paper_tau'] - 4.780) < 1e-3


@test
def T8_release_derivation():
    import release as R
    ref = next(c for k, c in __import__('verify_contracts').paper_refs().items() if k.endswith('math_confirmation.json'))
    copy_root = TMP / 'relcopy' / 'preflight_eval'
    made = []
    for pair, tasks in (('T5', E.TASKS), ('T3', ('math', 'chat'))):
        for t in tasks:
            c = copy.deepcopy(ref)
            rel = f'experiments/dflash_phase2_20260913/data/workloads/llama/{t}_confirmation.json'
            c['case'].update(pair=pair, eval=rel); c['eval_sha'] = E.PINS[rel]; c['timing_pass'] = 0
            if pair == 'T3':
                c['bridge_generator_sha'] = None
            d = copy_root / f'{pair}_{t}'
            d.mkdir(parents=True, exist_ok=True)
            (d / 'part0.json').write_text(json.dumps(dict(contract=c)))
            made.append(c)
    old_here = R.HERE
    R.HERE = TMP / 'relhere'
    (R.HERE / 'audit').mkdir(parents=True, exist_ok=True)
    (R.HERE / 'validation').mkdir(parents=True, exist_ok=True)
    (R.HERE / 'audit/eval_preflight_audit.json').write_text(json.dumps(dict(passed=True)))
    argv = sys.argv
    try:
        sys.argv = ['release.py', '--stage', 'eval_preflight', '--auditor', 't', '--note', 'n', '--confirm-zero-unresolved-disagreements', '--copy', str(TMP / 'relcopy')]
        R.main()
    finally:
        sys.argv = argv
        R.HERE = old_here
    files = sorted((TMP / 'relhere/validation').glob('eval_*_release.json'))
    assert len(files) == 28, len(files)
    fields = [json.loads(f.read_text())['fields'] for f in files]
    gsm3 = [x for x in fields if x['pair'] == 'T3' and x['eval'].endswith('gsm_confirmation.json')]
    assert len(gsm3) == 4 and {x['method'] for x in gsm3} == {'mapped', 'ar'}
    keys = {json.loads(f.read_text())['contract'] for f in files}
    assert E.digest(made[0]) in keys


@test
def T9_make_jobs():
    import make_jobs as M
    core = 0.0
    for stage in ('stage', 'a1', 'a2', 'a3', 'a4', 'a5', 'b1', 'b2', 'p', 'c1', 'c2', 'o1', 'o2'):
        jobs = M.stage_jobs(stage, list(E.TASKS))
        for j in jobs:
            f = TMP / 'sb' / f"{stage}_{j['name']}.sbatch"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(M.sbatch(j, 'node08'))
            assert subprocess.run(['bash', '-n', str(f)]).returncode == 0
            assert j['gpus'] or (j['cpus'] <= 2 and j['mem'] == '16G')
            if j['name'].startswith('fit_'):
                assert j['gpus'] == 2 and j['torchrun'] and j['background']
        if stage not in ('stage', 'o1', 'o2'):
            core += sum(j['est'] * j['gpus'] for j in jobs) / 60
        sub = M.submit_script(stage, jobs, M.plan(jobs, 4))
        assert 'scancel' not in sub and sub.count('sbatch --parsable') == len(jobs)
    assert core <= 9.05, core


@test
def T10_policy_guards_argv():
    pol = E.read(HERE / 'execution_policy.json')
    assert all(v is False for k, v in pol.items() if k != 'note')
    for flag in [k for k in pol if k != 'note']:
        try:
            E.guard(flag); raise RuntimeError('guard allowed ' + flag)
        except RuntimeError as e:
            assert 'is false' in str(e)
    import e7_eval as V
    good = ['x', '--pair', 'T5', '--task', 'math', '--method', 'mapped', '--checkpoint', E.export_rel('T5'), '--temperature', '0', '--timing-pass', '0']
    V.check_argv(good)
    for bad in (dict(i=2, v='T4'), dict(i=8, v=E.export_rel('T3')), dict(i=10, v='1'), dict(i=6, v='native')):
        argv = list(good); argv[bad['i']] = bad['v']
        try:
            V.check_argv(argv); raise RuntimeError(f'accepted {bad}')
        except SystemExit:
            pass


@test
def T11_node_check_local():
    import node_check
    node_check.check('stage', None)
    h = E.read(HERE / 'data/reference/expected_model_hashes.json')['hashes']
    assert 'phase2_llama/llama8-draft/model.safetensors' in h and 'dflash_qwen3_4b/draft/model.safetensors' in h
    assert all(h[f'phase2_llama/llama3-target/{k}'] == v for k, v in E.LLAMA3B_PINS.items())


def main():
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir()
    try:
        for t in [T1_static, T2_bridge_semantics, T3_prepare_equivalence, T4_alignment_memo, T5_probe, T6_proxy_matches_objective,
                  T7_aggregate_decision, T8_release_derivation, T9_make_jobs, T10_policy_guards_argv, T11_node_check_local]:
            t()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
        shutil.rmtree(HERE / '__pycache__', ignore_errors=True)
    passed = sum(v == 'PASS' for v in RESULTS.values())
    E.write(HERE / 'audit/cpu_tests.json', dict(passed=passed, total=len(RESULTS), results=RESULTS))
    for k, v in RESULTS.items():
        print(k, v if v == 'PASS' else v[:3000])
    print(f'{passed}/{len(RESULTS)} PASS')
    return 0 if passed == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
