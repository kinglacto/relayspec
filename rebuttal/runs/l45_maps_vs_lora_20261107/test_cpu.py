#!/usr/bin/env python3
"""CPU-only checks of the package (no CUDA, no Turing access, no job submission). Writes audit/cpu_tests.json.

  python3 -B test_cpu.py

T1  static contract identity (verify_contracts.static): fit_lora AST = L1's + STEPS/EXAMPLES only (back-substitution
    gives L1's tree and the paper's tree); evaluation case swap; schedule and batch count equal the small-data rule.
T2  fit wrapper: compiled module per N carries LR/KINDS/STEPS=N/8/EXAMPLES=N; identity appends _lr<tag>_n<N>; HERE is
    this package; the guard refuses while the policy flags are false; source hashes extend L1's map; the prefix check
    accepts this package's manifests against L1's node manifests (local copy) and rejects a tampered one.
T3  the paper's small-data manifests are exact prefixes of its 4,096-example manifests and worker.sh trains N/8
    updates; this package's manifests are nested prefixes with the fields fit_lora.py asserts.
T4  evaluation wrapper: workload/checkpoint argument rules; guard refuses; on-task case = canonical.
T5  off-task rendering evidence (data/offtask_rendering.json): all 9 (target, workload) renderings = paper inputs.
T6  job rendering for every stage (synthetic L1 binding/plans for the later stages; nothing written for those):
    job counts, <= 4 concurrent GPUs, node08/account/partition/qos, CPU jobs <= 2 CPUs and 16G, lock-guarded node
    check in every job; no Python file submits jobs.
T7  release-contract derivation: L4/L5 contracts predicted from L1's audited templates differ from the paper's
    contracts only in the pre-registered fields; schedule values at the edges (N = 16: [0.541 LR, 0]).
T8  L1 bindings: pinned L1 files, LR grid, manifest contracts, PCA record and parameter counts equal L1's.
"""
import copy
import json
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l45 import (ROOT, X, L1, DOMAINS, SIZES, FULL, PRIMARY, O1, L5_CELLS, KIND_PARAMS, LRS, L1_MANIFEST,  # noqa: E402
                        EVAL_FILE, EVAL_SHA, digest, read, sha, write, verify_l1, load_l1)

RESULTS = []
L1_COPY = Path(os.environ.get('L45_L1_COPY', '/tmp/claude-1000/-home-yashas-spec-decode/21fb1e72-e09d-480d-94b9-cfda34abfae5/scratchpad/l1_copy'))


def test(fn):
    try:
        info = fn(); RESULTS.append(dict(test=fn.__name__, passed=True, info=info)); print('PASS', fn.__name__, info if info else '')
    except Exception:  # noqa: BLE001
        RESULTS.append(dict(test=fn.__name__, passed=False, error=traceback.format_exc())); print('FAIL', fn.__name__); traceback.print_exc()
    return fn


@test
def t1_static_contracts():
    import verify_contracts
    assert verify_contracts.static()


@test
def t2_fit_wrapper():
    import l4_fit
    os.environ.pop('SLURM_JOB_ID', None)
    l1_fit = l4_fit.l1_modules()
    info = {}
    for n in SIZES + [FULL]:
        mod = l4_fit.build_module(l1_fit, 3e-4, n)
        assert (mod.LR, mod.STEPS, mod.EXAMPLES) == (3e-4, n // 8, n) and mod.__file__ == str(X / 'fit_lora.py')
        l4_fit.install(l1_fit, mod, 3e-4, n)
        assert mod.identity('math', 43, 'body_r128') == f'math_subset43_body_r128_lr3e-4_n{n}'
        assert mod.HERE == HERE
        for pf in (True, False):
            try:
                mod.execution_guard(preflight=pf); raise AssertionError('guard did not refuse')
            except RuntimeError as e:
                assert 'execution_policy.json' in str(e)
        try:   # L1's PCA bases live on node08 only; locally source_hashes() must refuse rather than hash a partial map
            h = mod.source_hashes(); assert {'l45/l4_fit.py', 'l45/common_l45.py', 'l1/l1_fit.py'} <= set(h); info['source_hashes'] = 'computed'
        except RuntimeError as e:
            assert 'PCA basis missing' in str(e); info['source_hashes'] = 'refused without node PCA files (expected locally)'
    if (L1_COPY / 'manifests').is_dir():
        saved = l4_fit.L1; l4_fit.L1 = L1_COPY
        try:
            for d in DOMAINS:
                for n in SIZES:
                    l4_fit.check_prefix(read(HERE / f'manifests/4b_{d}_subset43_n{n}.json'))
            bad = read(HERE / 'manifests/4b_math_subset43_n128.json'); bad['items'] = bad['items'][1:] + bad['items'][:1]
            bad['contract'] = digest({k: v for k, v in bad.items() if k != 'contract'})
            try:
                l4_fit.check_prefix(bad); raise AssertionError('tampered manifest accepted')
            except AssertionError as e:
                assert 'tampered' not in str(e)
        finally:
            l4_fit.L1 = saved
        info['prefix_check'] = 'all 12 manifests are prefixes of the L1 node manifests (local copy); tampered order rejected'
    else:
        info['prefix_check'] = 'skipped (no local copy of the L1 node manifests)'
    return info


@test
def t3_small_data_rule_and_manifests():
    small = ROOT / 'experiments/dflash_small_scaling_20260916'
    big = ROOT / 'experiments/dflash_auf_scaling_20260912/setup'
    for d in DOMAINS:
        full = read(big / f'{d}_4096.json')['items']
        for n in (16, 128, 512, 1024, 2048):
            m = read(small / f'p1/setup/{d}_{n}.json')
            assert [e['id'] for e in m['items']] == [e['id'] for e in full[:n]] and m['presentations'] == m['unique_examples'] == n
    assert '--epochs 1 --max-steps "$((n/8))"' in (small / 'worker.sh').read_text()
    idx = read(HERE / 'data/manifest_index.json')['manifests']
    for d in DOMAINS:
        prev = None
        for n in SIZES:
            p = HERE / f'manifests/4b_{d}_subset43_n{n}.json'; m = read(p)
            assert m['contract'] == digest({k: v for k, v in m.items() if k != 'contract'}) == idx[f'{d}_n{n}']['contract']
            assert sha(p) == idx[f'{d}_n{n}']['file_sha256']
            assert (m['size'], m['domain'], m['response_cap'], m['presentations'], m['unique_examples'], m['preflight_only'], m['subset_seed']) == \
                   ('4b', d, 4096, n, n, False, 43)
            assert m['l45_source_manifest_contract'] == L1_MANIFEST[d] and len({e['id'] for e in m['items']}) == n
            if prev:
                assert m['items'][:len(prev)] == prev
            prev = m['items']
            if (L1_COPY / 'manifests').is_dir():
                assert m['items'] == read(L1_COPY / f'manifests/4b_{d}_subset43.json')['items'][:n]
    return dict(paper_small_manifests='prefixes of the 4,096 manifests; worker.sh --epochs 1 --max-steps N/8',
                ours='12 nested prefix manifests verified')


@test
def t4_eval_wrapper():
    for k in ('common', 'evaluate'):
        sys.modules.pop(k, None)
    import l45_eval
    os.environ.pop('SLURM_JOB_ID', None)
    saved = list(sys.argv)
    try:
        base = ['l45_eval.py', '--domain', 'math', '--method', 'mapped', '--temperature', '0']
        cases = {
            ('--workload', 'kicad', '--checkpoint', 'rebuttal/runs/l1_lora_sweep_20261107/fits/x/export/model.safetensors'): True,
            ('--workload', 'kicad', '--checkpoint', 'rebuttal/runs/l45_maps_vs_lora_20261107/fits/x/export/model.safetensors'): False,
            ('--workload', 'math', '--checkpoint', 'rebuttal/runs/l45_maps_vs_lora_20261107/fits/x/export/model.safetensors'): True,
            ('--workload', 'math', '--checkpoint', 'rebuttal/runs/l1_lora_sweep_20261107/fits/x/export/model.safetensors'): False,
            ('--workload', 'math', '--checkpoint', 'rebuttal/runs/l1_lora_sweep_20261107/preflight/x/export/model.safetensors'): False,
            ('--workload', 'math', '--checkpoint', 'rebuttal/runs/l1_lora_sweep_20261107/preflight/x/export/model.safetensors', '--preflight'): True,
            ('--workload', 'chat',): False,
            ('--workload', 'kicad', '--workers', '2'): False,
        }
        for extra, ok in cases.items():
            sys.argv = base + list(extra)
            try:
                w, d = l45_eval._pop_workload(); got = True
                assert '--workload' not in sys.argv and w == extra[1] and d == 'math'
            except SystemExit:
                got = False
            assert got == ok, (extra, got)
    finally:
        sys.argv = saved
    for w in DOMAINS:
        l45_eval.WORKLOAD, l45_eval.DOMAIN = w, 'nanocoder'
        for pf in (True, False):
            try:
                l45_eval.execution_guard(preflight=pf); raise AssertionError('guard did not refuse')
            except RuntimeError:
                pass
    l45_eval.verify_pins()
    return dict(argument_rules=len(cases))


@test
def t5_offtask_rendering():
    r = read(HERE / 'data/offtask_rendering.json')
    assert r['passed'] and len(r['cells']) == 9 and all(c['equal_to_workload_paper_inputs'] == 128 for c in r['cells'].values())
    return {k: c['mean_prompt_tokens'] for k, c in r['cells'].items() if not c['on_task']}


def _synthetic_binding():
    lr = {k: {d: '1e-4' for d in DOMAINS} for k in PRIMARY + O1}
    l5 = {t: {k: {s: dict(run=f'4b_{t}_subset{s}_{k}_lr1e-4', lr='1e-4', checkpoint=f'rebuttal/runs/l1_lora_sweep_20261107/fits/4b_{t}_subset{s}_{k}_lr1e-4/export/model.safetensors',
                          export_sha256='0' * 64) for s in ('43', '44')} for k in ('maps_full', 'body_r128')} for t in DOMAINS}
    return dict(lr=lr, l5=l5)


@test
def t6_jobs():
    import make_jobs
    out = {}
    for stage in ('fit_preflight', 'eval_preflight'):
        s = make_jobs.render(stage, 'node08', 4)
        out[stage] = dict(jobs=s['jobs'], gpu_h=s['estimated_gpu_hours'], envelope=s['time_limit_envelope_gpu_hours'])
        for f in (HERE / 'jobs' / stage).glob('*.sbatch'):
            t = f.read_text()
            assert '--nodelist=node08' in t and '--account=priyesh.shukla' in t and '--partition=u22' in t and '--qos=high' in t
            assert 'flock /tmp/yashas.kotre/spec_decode/.rebuttal-extract.lock tar -xf /home/yashas.kotre/spec_decode/rebuttal/l45_code_bundle.tar' in t
            assert re.search(r'flock \S+\.rebuttal-extract\.lock \S+python \S+/node_check\.py --role', t)
        for g in s['plan']:
            assert len(g['lanes']) * max(1, g['gpus_per_job']) <= 4
    assert out['fit_preflight']['jobs'] == 9 and out['eval_preflight']['jobs'] == 18
    b = _synthetic_binding()
    plans = {}
    real_read, real_plan = make_jobs.read, make_jobs.plan_file
    try:
        make_jobs.read = lambda p: b if str(p).endswith('l1_binding.json') else real_read(p)
        l4 = {f'l4_{d}_native_p0': dict(domain=d, method='native', timing_pass=0, key='k') for d in DOMAINS}
        for d in DOMAINS:
            for k in PRIMARY + O1:
                for n in SIZES:
                    l4[f'l4_{d}_{k}_n{n}_p0'] = dict(domain=d, kind=k, n=n, method='mapped', timing_pass=0, key='k',
                                                     checkpoint=f'rebuttal/runs/l45_maps_vs_lora_20261107/fits/4b_{d}_subset43_{k}_lr1e-4_n{n}/export/model.safetensors')
        l5 = {}
        for t, w in L5_CELLS:
            for p in (0, 1, 2):
                l5[f'l5_{t}_{w}_native_p{p}'] = dict(target=t, workload=w, method='native', timing_pass=p, key='k')
            for k in ('maps_full', 'body_r128'):
                for s in ('43', '44'):
                    l5[f'l5_{t}_{w}_{k}_s{s}_p0'] = dict(target=t, workload=w, method='mapped', timing_pass=0, key='k',
                                                        checkpoint=b['l5'][t][k][s]['checkpoint'])
        make_jobs.plan_file = lambda name: dict(jobs=l4) if name.startswith('l4') else dict(jobs=l5, limits={})
        for stage, o1, n_expected in (('l4_fit', False, 27), ('l4_fit', True, 51), ('l4_eval', False, 27), ('l4_eval', True, 51), ('l5_eval', False, 42)):
            jobs = make_jobs.stage_jobs(stage, o1)
            assert len(jobs) == n_expected, (stage, o1, len(jobs))
            plan = make_jobs.schedule(jobs, 4)
            for g in plan:
                assert len(g['lanes']) * max(1, g['gpus_per_job']) <= 4
            for j in jobs:
                assert j['gpus'] or (j['cpus'] <= 2 and j['mem'] == '16G')
                text = make_jobs.sbatch(j['name'], j['args'], j['limit'], 'node08', j['gpus'], j['cpus'], j['mem'], j['role'], j['checkpoint'], **j['kw'])
                assert 'node_check.py' in text and ('--nproc_per_node=2' in text) == (j['gpus'] == 2)
            script = make_jobs.submit(stage, jobs, plan)
            assert script.count('sbatch --parsable') == len(jobs)
            plans[f'{stage}{"+o1" if o1 else ""}'] = dict(jobs=len(jobs), gpu_h=round(sum(j['est'] * j['gpus'] for j in jobs) / 60, 2),
                                                          envelope=round(sum(j['limit'] * j['gpus'] for j in jobs) / 60, 1),
                                                          wall_h=round(sum(g['wall_minutes'] for g in plan) / 60, 2))
    finally:
        make_jobs.read, make_jobs.plan_file = real_read, real_plan
    for f in HERE.glob('*.py'):
        if f.name == 'test_cpu.py':
            continue
        assert not re.search(r"\b(subprocess|os\.system)\b.*\b(sbatch|scancel|srun)\b", f.read_text()), f.name
    out.update(plans)
    return out


@test
def t7_release_derivation_and_schedule():
    import audit_evals
    import verify_contracts
    import glob
    refs = {}
    for f in sorted(glob.glob(str(X / 'evaluations/*/part0.json'))):
        j = json.loads(Path(f).read_text()); c = j['contract']; d = audit_evals.ADAPTER.get(c['case'].get('adapter') or '')
        if d and c['temperature'] == 0 and not j.get('preflight') and len(j['rows']) == 128:
            refs.setdefault((d, c['method']), c)
    diffs = {}
    for t in DOMAINS:
        for w in DOMAINS:
            for method in ('native', 'mapped'):
                p = audit_evals.predicted(t, w, method)
                a, b = verify_contracts.flat(p), verify_contracts.flat(refs[(t, method)])
                diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and not k[len('code.'):] in verify_contracts.AUX)
                allowed = {'checkpoint_sha', 'timing_pass', 'code.l45/l45_eval.py'} | ({'case.eval', 'case.l5_workload', 'eval_sha'} if w != t else set())
                assert set(diff) <= allowed, (t, w, method, diff)
                assert p['eval_sha'] == EVAL_SHA[w] and p['case']['eval'] == EVAL_FILE[w]
                diffs[f'{t}->{w}/{method}'] = diff
    import audit_fits
    lr = 1e-3
    assert [audit_fits.schedule_lr(lr, k, 2) for k in (1, 2)][1] == 0.0
    assert abs(audit_fits.schedule_lr(lr, 1, 2) / lr - 0.5412896727361662) < 1e-12
    assert audit_fits.schedule_lr(lr, 1, 256) == lr / 12.8 and audit_fits.schedule_lr(lr, 1, 512) == 3.90625e-05   # L1 preflight log
    return dict(example_offtask_diff=diffs['math->kicad/mapped'], example_ontask_diff=diffs['kicad->kicad/native'])


@test
def t8_l1_bindings():
    verify_l1()
    c1 = load_l1('common_l1')
    assert c1.LRS == LRS and c1.SWEEP_SUBSET == 43 and c1.TIE_BAND == 0.02
    for k in PRIMARY + O1:
        assert c1.KIND_PARAMS[k] == KIND_PARAMS[k], k
    rec = read(L1 / 'validation/s1_receipt.json')
    assert {d: rec['manifests'][f'4b_{d}_subset43'] for d in DOMAINS} == L1_MANIFEST
    import node_check
    assert rec['pca'] == node_check.L1_PCA == read(L1 / 'validation/pca_sha256.json')
    return dict(l1_files=len(verify_l1()))


if __name__ == '__main__':
    ok = all(r['passed'] for r in RESULTS)
    write(HERE / 'audit/cpu_tests.json', dict(passed=ok, results=RESULTS))
    print('ALL CPU TESTS PASSED' if ok else 'CPU TESTS FAILED')
    sys.exit(0 if ok else 1)
