#!/usr/bin/env python3
"""L9 CPU tests (local; temporary files only under this package's .test_tmp/, removed at the end).

  python3 -B test_cpu.py            -> audit/cpu_tests.json

T1  paper_exec: head+tail == original body (server/benchmark/report); report.py executed through paper_exec on the
    paper's 15 preserved measurements reproduces paper/data/sweep/evidence.json (Figure 4) exactly.
T2  benchmark.py == archived client-sweep benchmark (31eb8333) minus two env-gated statements.
T3  l9_body_runtime.py differs from the fivew runtime only in pre-registered lines; sitecustomize; vLLM 0.28.0 check.
T4  bind math on synthetic tensors: maps reconstruction rule; LoRA factor extraction (real shapes); LS-scale check
    catches a missing alpha/r factor; frozen-tensor check catches a changed tensor; SVD factors of a rank-r delta.
T5  l9_serve helpers: flag mapping, KiCad gate request file (3 gate / 128 full KiCad rows), runtime PYTHONPATH order,
    forbidden switches removed, free port.
T6  audit_l9 on synthetic node copies built from the paper's own measurements: gate pass; mixing deviation, missing
    negative-control sensitivity and a configuration change fail; full pass; a JIT event fails.
T7  aggregate.py on paper measurements relabelled as L9 cells reproduces the paper's c32 mapped TPS; body==mapped ->
    parity; native c1 falls back to the paper record.
T8  make_jobs: every stage renders, bash -n passes, CPU jobs <= 2 CPUs/16G, 1 GPU per serving job, core <= 6 GPU-h.
T9  execution_policy.json all false; guard() refuses without the flag and without a Slurm allocation.
T10 node_check reads L1's adapter pins without importing stage_assets.py; l9_bind --plan logic on a synthetic L1 copy.
T11 (2026-11-07, P-L9-5) dry sources = Sep-12 trained-tensor assets: native + asset composition and its refusals; the raw
    bank-storage sha256 comparator; validation/dry_sources.json names the six assets with their manifest sha256.
Amendments A1/A2 (2026-11-08, README section 11):
T3  also: S4 admits exactly the A1 fix lines (all present).
T5  also: body cells get their own compile-cache root keyed by runtime + bank (changes with the bank, differs from the
    mapped/native root); gate cells set SD_L9_REQUEST_RECORDER, full cells do not; G3b trial = l9_main_a1;
    oracle_sources (merged-export file per bank slot, rotated for the permuted control, sha256-checked).
T6  gate audit now reads runs/l9_main_a1, needs a passing A1 oracle record in body kernel checks and evaluates mixing,
    negative control and equivalence per request on matched output prefixes (A2); failures: mixing, insensitive
    control, equivalence, missing records, failed oracle, configuration change.
T9  flags of stages not yet released stay false; guard() refuses every flag without a Slurm allocation.
T12 body runtime on a CPU stand-in of the vLLM 0.28 interfaces it touches (cpu_mock_vllm.py: Punica no-adapter
    early return, CUDA-graph capture/replay, compile cache without the hooks): the pinned fivew runtime (pre-A1
    behaviour) captures 0 LoRA kernels and its replayed output equals the NATIVE drafter while its eager math is
    right (the 2026-11-07 signature; A1 oracle O2 fails it); the A1 runtime's replayed output equals the merged
    export; a stale compile cache trips the first-proposal guard and O2/O3; a wrong alpha/r scale fails O1.

Temporary files go to $L9_TEST_TMP if set (else .test_tmp/ in this folder) and are removed at the end.
"""
import copy
import json
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l9 as C  # noqa: E402

import os  # noqa: E402
TMP = Path(os.environ['L9_TEST_TMP']) if os.environ.get('L9_TEST_TMP') else HERE / '.test_tmp'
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
def T1_paper_exec_and_report():
    import verify_contracts as V
    import stage_reference
    s2 = V.s2_split_identity()
    assert s2['server.py']['split_after'] < s2['server.py']['statements']
    cells, checks = stage_reference.paper_cells()
    assert len(cells) == len(checks) == 15
    ref = C.read(HERE / 'data/reference/paper_serving_cells.json')['cells']
    assert sorted((c['method'], c['concurrency'], c['aggregate_serving_tps']) for c in cells) == \
        sorted((c['method'], c['concurrency'], c['aggregate_serving_tps']) for c in ref)


@test
def T2_benchmark_archived():
    import verify_contracts as V
    r = V.s3_benchmark()
    assert len(r['dropped_guards']) == 2 and len(r['added_lines']) == 9


@test
def T3_body_runtime_and_vllm():
    import verify_contracts as V
    r = V.s4_body_runtime()
    assert r['removed'] and r['added']
    assert r['amendment_a1_lines'] == len(V.ALLOWED_BODY_DIFF_A1['removed']) + len(V.ALLOWED_BODY_DIFF_A1['added']) > 0
    assert V.s5_sitecustomize() is True
    assert V.s6_vllm()['sources'] == 7


@test
def T4_bind_math():
    import torch
    import l9_bind as B
    g = torch.Generator().manual_seed(0)
    F = (torch.randn(2560, 12800, generator=g) * 0.02).bfloat16()
    W = {f'fc.A.{i}': torch.eye(2560) + 0.01 * torch.randn(2560, 2560, generator=g) for i in range(5)}
    export_fc = torch.cat([F.float()[:, i * 2560:(i + 1) * 2560] @ W[f'fc.A.{i}'] for i in range(5)], 1).bfloat16()
    assert B.maps_check({'fc.weight': F}, {'fc.weight': export_fc}, W) < 1e-4
    try:
        B.maps_check({'fc.weight': F}, {'fc.weight': F}, W); raise AssertionError('wrong export accepted')
    except AssertionError as e:
        assert 'reconstruction' in str(e)
    dims = {'q_proj': (4096, 2560), 'k_proj': (1024, 2560), 'v_proj': (1024, 2560), 'o_proj': (2560, 4096),
            'gate_proj': (9728, 2560), 'up_proj': (9728, 2560), 'down_proj': (2560, 9728)}
    params = {}
    for i in range(5):
        for group, n in B.PROJ:
            o, k = dims[n]
            params[f'layers.{i}.{group}.{n}.lora_A.default.weight'] = torch.randn(1, k, generator=g)
            params[f'layers.{i}.{group}.{n}.lora_B.default.weight'] = torch.randn(o, 1, generator=g)
    fac = B.body_factors_from_params(params, 1)
    assert len(fac) == 35
    sub = {m: fac[m] for m in ['layers.0.self_attn.k_proj', 'layers.3.self_attn.v_proj']}
    native = {m + '.weight': (0.05 * torch.randn(*dims[m.split('.')[-1]], generator=g)).bfloat16() for m in sub}
    native.update({'fc.weight': F[:8].clone(), 'hidden_norm.weight': torch.ones(16).bfloat16()})
    good = dict(native)
    bad_scale = dict(native)
    for m, (a, b) in sub.items():
        good[m + '.weight'] = (native[m + '.weight'].float() + C.LORA_SCALE * (b @ a) * 1e-2).bfloat16()
        bad_scale[m + '.weight'] = (native[m + '.weight'].float() + (b @ a) * 1e-2).bfloat16()
    small = {m: (a * 1e-1, b * 1e-1) for m, (a, b) in sub.items()}
    rep, frozen = B.body_check(native, good, small)
    assert frozen == 1 and all(abs(v['ls_scale'] - 1) < 0.05 for v in rep.values()), (frozen, rep)
    for broken in (bad_scale, dict(good, **{'hidden_norm.weight': torch.zeros(16).bfloat16()})):
        try:
            B.body_check(native, broken, small); raise RuntimeError('broken export accepted')
        except AssertionError:
            pass
    old = B.PROJ
    B.PROJ = [('self_attn', 'k_proj')]
    try:
        nat = {f'layers.{i}.self_attn.k_proj.weight': (0.05 * torch.randn(1024, 2560, generator=g)).bfloat16() for i in range(5)}
        a4 = {i: torch.randn(4, 2560, generator=g) * 0.05 for i in range(5)}
        b4 = {i: torch.randn(1024, 4, generator=g) * 0.05 for i in range(5)}
        exp = {k: (v.float() + C.LORA_SCALE * (b4[i] @ a4[i])).bfloat16() for i, (k, v) in enumerate(nat.items())}
        svd = B.body_factors_svd(nat, exp, 4)
        for i in range(5):
            m = f'layers.{i}.self_attn.k_proj'
            d = exp[m + '.weight'].float() - nat[m + '.weight'].float()
            rec = C.LORA_SCALE * svd[m][1] @ svd[m][0]
            assert float((rec - d).norm() / d.norm()) < 0.05
    finally:
        B.PROJ = old


@test
def T5_serve_helpers():
    import types
    import l9_serve as S
    ns = lambda **k: types.SimpleNamespace(**dict(dict(arm='body', tag='gate', clients=1, bankset='main', requests='full384', permuted=False), **k))
    assert S.flag_for(ns(bankset='dry')) == 'preflight_authorized'
    assert S.flag_for(ns(tag='full')) == 'full_authorized' and S.flag_for(ns()) == 'gate_authorized'
    assert S.flag_for(ns(arm='native', clients=1, tag='full')) == 'o2_native_c1_authorized'
    assert S.flag_for(ns(arm='body_r16', tag='full')) == 'o1_body_r16_authorized'
    cell = TMP / 'cell'
    name = S.prepare_cell(ns(requests='kicad_gate'), cell)
    data = json.loads((cell / 'setup' / name).read_text())
    assert len(data['gate']) == 3 and len(data['full']) == 128 and {r['domain'] for r in data['full']} == {1}
    assert all(C.sha(cell / 'setup' / rel) == want for rel, want in C.SETUP_FILES.items())
    os.environ['SD_STOP_ON_COLD'] = '1'
    os.environ['SD_L9_ORACLE'] = '/stale'
    banks_dir = TMP / 'fakebanks'
    banks_dir.mkdir(parents=True, exist_ok=True)
    for f, txt in (('t.pt', 'maps'), ('b.pt', 'body'), ('b2.pt', 'other body')):
        (banks_dir / f).write_text(txt)
    body_banks = {'SD_BATCH_BANK': banks_dir / 't.pt', 'SD_BODY_BANK': banks_dir / 'b.pt'}
    env = S.environment(ns(), cell, name, body_banks, 12345, cache=TMP / 'cache')
    del os.environ['SD_STOP_ON_COLD'], os.environ['SD_L9_ORACLE']
    pp = env['PYTHONPATH'].split(':')
    assert pp[0] == str(HERE / 'runtime_body') and pp[1] == str(C.PEAK) and pp[2] == str(HERE) and pp[-1] == str(C.PILOT)
    assert 'SD_STOP_ON_COLD' not in env and 'SD_L9_ORACLE' not in env and env['SD_BATCH_MODE'] == 'body' and env['SD_MAX_NUM_SEQS'] == '32'
    env2 = S.environment(ns(arm='mapped'), cell, name, {'SD_BATCH_BANK': banks_dir / 't.pt'}, 12345, cache=TMP / 'cache')
    assert env2['PYTHONPATH'].split(':')[0] == str(C.PEAK / 'setup/runtime') and str(HERE) not in env2['PYTHONPATH'].split(':')
    assert 'SD_BODY_BANK' not in env2 and env2['SD_WARMUP_MAX_ATTEMPTS'] == '3'
    assert 20000 <= S.free_port(12345) < 30100
    # A1: compile-cache isolation of body cells; A2: recorder on gate cells only; G3b trial revision
    assert env2['VLLM_CACHE_ROOT'] == str(TMP / 'cache' / 'vllm') and env['VLLM_CACHE_ROOT'] != env2['VLLM_CACHE_ROOT']
    assert Path(env['VLLM_CACHE_ROOT']).name == f"vllm_body_{S.body_cache_key(banks_dir / 'b.pt')}" and Path(env['VLLM_CACHE_ROOT']).is_dir()
    env3 = S.environment(ns(tag='full'), cell, name, dict(body_banks, SD_BODY_BANK=banks_dir / 'b2.pt'), 12345, cache=TMP / 'cache')
    assert env3['VLLM_CACHE_ROOT'] not in (env['VLLM_CACHE_ROOT'], env2['VLLM_CACHE_ROOT'])
    assert env['SD_L9_REQUEST_RECORDER'] == env2['SD_L9_REQUEST_RECORDER'] == '1' and 'SD_L9_REQUEST_RECORDER' not in env3
    assert env['SD_TRIAL'] == 'l9_main_a1' and env3['SD_TRIAL'] == 'l9_main' and C.trial('dry', 'gate') == 'l9_dry'
    assert C.trial('main', 'gate', 'f2') == 'l9_main_a1_f2'
    # A1: merged-export oracle sources (bank slot -> export), rotated for the permuted control, sha256-checked
    fake = TMP / 'fakebind'
    receipt = {'arms': {'body': {}}}
    for d in C.DOMAINS:
        f = fake / 'exports' / d / 'model.safetensors'
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(d)
        receipt['arms']['body'][d] = dict(export_dir=str(f.parent), export_sha256=C.sha(f))
    C.write(fake / 'bind_receipt.json', receipt)
    old = C.bankset_dir
    C.bankset_dir = lambda b: fake
    try:
        plain = C.read(S.oracle_sources(ns(), cell))
        perm = C.read(S.oracle_sources(ns(permuted=True), cell))
        assert [x['domain'] for x in plain['slots']] == C.DOMAINS and not plain['permuted']
        assert [x['domain'] for x in perm['slots']] == [C.DOMAINS[k] for k in S.PERMUTATION] == ['kicad', 'nanocoder', 'math']
        (fake / 'exports/kicad/model.safetensors').write_text('changed')
        try:
            S.oracle_sources(ns(), cell); raise AssertionError('changed export accepted')
        except RuntimeError as e:
            assert 'differs from the bind receipt' in str(e)
    finally:
        C.bankset_dir = old


def make_copy(root, perturb=None):
    """Synthetic node copy from the paper's own measurement files (relabelled), with receipts matching the pins.
    A1/A2 (2026-11-08): gate cells live in runs/<C.trial('main', 'gate')>; c32 gate rows are the c1 rows repeated
    (j % 8, as benchmark.py builds them; one c32 copy's continuation diverges halfway); every gate cell carries
    per-request engine-step records ('l9_requests', warm-up records before the timed pass) built from each row's own
    output ids at a fixed number of tokens per decode step (= its tau); body kernel checks carry an A1 oracle record."""
    perturb = perturb or {}
    paper = {(c['method'], c['concurrency']): C.ROOT / c['source'] for c in C.read(HERE / 'data/reference/paper_serving_cells.json')['cells']}
    rt = dict(versions=dict(C.VERSIONS), vllm_source_sha256=dict(C.VLLM_SOURCES), paper_files=dict(C.PAPER_FILES),
              env=dict(SD_MAX_NUM_SEQS='32', SD_PERFORMANCE_PROFILE='optimized', VLLM_BATCH_INVARIANT='0', SD_ROUTE_MODE='oracle',
                       SD_WARMUP_MAX_ATTEMPTS='3', VLLM_USE_V2_MODEL_RUNNER='0'))
    import audit_l9 as A

    def records(rows, step):
        out = []
        for r in rows:
            ids = r['output_ids']
            n = len(ids)
            steps = [1] + [step] * ((n - 1) // step) + ([(n - 1) % step] if (n - 1) % step else [])
            out.append(dict(lora=C.DOMAINS[r['domain']], tokens=n, ids_sha256=C.ids_digest(ids), head=ids[:8], steps=steps,
                            finish=r['finish_reason']))
        return out

    def put(arm, tag, c, src_method, src_c, variant='full384', rows=None, domain=None, tweak=None, row_list=None, step=None):
        trial = C.trial('main', tag)
        cell = root / 'runs' / trial / (f'{arm}_{tag}_c{c}' + ('' if variant == 'full384' else f'_{variant}'))
        m = json.loads(paper[(src_method, src_c)].read_text())
        m['concurrency'] = c
        if row_list is not None:
            m['rows'] = copy.deepcopy(row_list)
        elif rows is not None:
            pool = [r for r in m['rows'] if domain is None or r['domain'] == domain]
            m['rows'] = [pool[i % len(pool)] for i in range(rows)]
        if tweak:
            tweak(m)
        if step is not None and not perturb.get('norecords'):
            warm = records([dict(r, output_ids=r['output_ids'][:64]) for r in m['rows'][:3]], 5)
            m['before']['counts']['l9_requests'] = warm
            m['after']['counts']['l9_requests'] = warm + records(m['rows'], step)
        (cell / 'measurements').mkdir(parents=True, exist_ok=True)
        (cell / 'validation').mkdir(parents=True, exist_ok=True)
        (cell / 'measurements' / f"{trial}_{tag}_oracle_{A.MODE[arm]}_c{c}.json").write_text(json.dumps(m))
        if A.MODE[arm] == 'mapped':
            (cell / 'validation' / 'kernel_check_oracle_mapped.json').write_text(json.dumps({'passed': True}))
        if A.MODE[arm] == 'body':
            (cell / 'validation' / 'kernel_check_oracle_body.json').write_text(json.dumps(
                [{'passed': True, 'checks': [], 'l9_oracle': {'passed': not perturb.get('oracle')}}]))
        r = dict(arm=arm, tag=tag, clients=c, runtime=copy.deepcopy(rt))
        if perturb.get('version') and arm == 'body':
            r['runtime']['versions']['vllm'] = '0.27.0'
        (cell / 'cell_receipt_1.json').write_text(json.dumps(r))
        for rel in C.SETUP_FILES:
            (cell / 'setup' / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(HERE / 'data/paper_setup' / rel, cell / 'setup' / rel)

    def scale_accept(f):
        def tw(m):
            b, a = m['before']['counts'], m['after']['counts']
            a['num_accepted_tokens'] = b['num_accepted_tokens'] + int((a['num_accepted_tokens'] - b['num_accepted_tokens']) * f)
        return tw
    step = 8
    c1rows = json.loads(paper[('mapped', 1)].read_text())['rows'][:8]
    c32rows = copy.deepcopy([c1rows[j % 8] for j in range(32)])
    long_j = max(range(32), key=lambda j: len(c32rows[j]['output_ids']))
    half = len(c32rows[long_j]['output_ids']) // 2
    c32rows[long_j]['output_ids'] = c32rows[long_j]['output_ids'][:half] + [7] * 50          # diverged continuation
    for arm in ('mapped', 'body'):
        put(arm, 'gate', 1, 'mapped', 1, row_list=c1rows, step=step)
        put(arm, 'gate', 32, 'mapped', 32, row_list=c32rows, step=perturb.get('mix', step) if arm == 'body' else step)
    for arm in ('body', 'pooled_body', 'mapped', 'pooled_maps'):
        put(arm, 'gate', 1, 'mapped', 1, 'kicad', rows=3, domain=1, step=perturb.get('equiv', step) if arm == 'body' else step)
    put('body', 'gate', 32, 'mapped', 32, 'permuted', row_list=c32rows, tweak=scale_accept(0.5), step=perturb.get('perm', 4))
    for c in C.CLIENTS:
        put('mapped', 'full', c, 'mapped', c)
        put('body', 'full', c, 'mapped', c, tweak=(lambda m: m.update(jit_events_during_measurement=2)) if perturb.get('jit') and c == 8 else None)
        if c != 1:
            put('native', 'full', c, 'native', c)
    return root


def run_audit(stage, root):
    out = TMP / 'audit_out'
    p = subprocess.run([sys.executable, '-B', str(HERE / 'audit_l9.py'), '--stage', stage, str(root), '--out', str(out)], capture_output=True, text=True)
    return p.returncode, C.read(out / f'{stage}_audit.json')


@test
def T6_audits():
    ok = make_copy(TMP / 'copy_ok')
    code, res = run_audit('gate', ok)
    assert code == 0, res['problems']
    cells = res['cells']
    assert cells['reported_aggregate']['body_vs_merged_export'] == 0.0
    for key in ('body_mixing_matched', 'mapped_mixing_matched', 'body_vs_merged_export_matched'):
        assert cells[key]['deviation'] == 0.0 and 7.0 < cells[key]['tau_ref'] <= 8.0, (key, cells[key])
    assert cells['body_mixing_matched']['coverage'] < 1 and cells['body_mixing_matched']['pairs'] == 32
    assert cells['body_permuted_matched']['deviation'] < -0.4
    code, res = run_audit('full', ok)
    assert code == 0, res['problems']
    for name, pert, needle in (('mix', {'mix': 7}, 'mixed-batch matched-prefix'), ('perm', {'perm': 8}, 'negative control'),
                               ('equiv', {'equiv': 6}, 'body Punica vs merged export matched-prefix'),
                               ('norecords', {'norecords': True}, 'per-request records missing'),
                               ('oracle', {'oracle': True}, 'A1 merged-export'),
                               ('ver', {'version': True}, 'version vllm'), ('jit', {'jit': True}, 'JIT')):
        root = make_copy(TMP / f'copy_{name}', pert)
        stage = 'full' if name == 'jit' else 'gate'
        code, res = run_audit(stage, root)
        assert code == 1 and any(needle in p for p in res['problems']), (name, res['problems'])
        shutil.rmtree(root)


@test
def T7_aggregate():
    root = TMP / 'copy_ok'
    out = TMP / 'agg'
    out.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([sys.executable, '-B', str(HERE / 'aggregate.py'), str(root), str(out)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    r = C.read(out / 'results.json')
    c32 = next(x for x in r['rows'] if x['clients'] == 32)
    assert abs(c32['mapped']['aggregate_serving_tps'] - 4323.955743094702) < 1e-6
    assert c32['body_over_mapped'] == 1.0 and r['comparisons']['body_over_mapped']['verdict_c32'] == 'parity'
    c1 = next(x for x in r['rows'] if x['clients'] == 1)
    assert c1['native_source'] == 'paper' and r['native_drift_median'] == 0.0 and not r['o2_triggered']


@test
def T8_make_jobs():
    import make_jobs as M
    core = 0.0
    for stage in ('bind_dry', 'preflight', 'bind_main', 'gate', 'micro', 'full', 'o1', 'o2'):
        jobs = M.stage_jobs(stage)
        for j in jobs:
            txt = M.sbatch(j, 'node08', C.PY_REBUTTAL)
            f = TMP / 'sb' / f"{j['name']}.sbatch"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(txt)
            assert subprocess.run(['bash', '-n', str(f)]).returncode == 0
            assert j['gpus'] <= 1 and (j['gpus'] or (j['cpus'] <= 2 and j['mem'] == '16G'))
            assert j['limit'] >= 2 * j['est'] or j['gpus'] == 0
        if stage not in ('o1', 'o2'):
            core += sum(j['est'] * j['gpus'] for j in jobs) / 60
    assert core <= 6.0, core
    sub = M.submit_script('full', M.stage_jobs('full'), M.plan(M.stage_jobs('full'), 3)[0])
    assert sub.count('sbatch --parsable') == 14 and 'scancel' not in sub


@test
def T9_policy_and_guard():
    pol = C.read(HERE / 'execution_policy.json')
    # released so far (lead, 2026-11-07): bind, preflight, gate; every later stage must still be false
    later = ('micro_authorized', 'full_authorized', 'o1_body_r16_authorized', 'o2_native_c1_authorized', 'f2_profile_fallback_authorized')
    assert all(pol[k] is False for k in later), {k: pol[k] for k in later}
    saved = os.environ.pop('SLURM_JOB_ID', None)
    try:
        for flag in [k for k in pol if k != 'note']:
            try:
                C.guard(flag); raise RuntimeError('guard allowed ' + flag)
            except RuntimeError as e:
                assert ('is false' in str(e)) if pol[flag] is False else ('Slurm allocation' in str(e)), (flag, str(e))
    finally:
        if saved is not None:
            os.environ['SLURM_JOB_ID'] = saved


@test
def T10_node_check_and_plan():
    import node_check
    import l9_bind as B
    ad = node_check.l1_adapters()
    assert len(ad) == 3 and all('adapter_model.safetensors' in v['hf'] for v in ad.values())
    fake = TMP / 'l1'
    (fake / 'validation').mkdir(parents=True, exist_ok=True)
    sel = {k: {d: '3e-4' for d in C.DOMAINS} for k in ('maps_full', 'body_r128', 'body_r16')}
    (fake / 'selection.json').write_text(json.dumps({'chosen': sel}))
    for k in ('maps_full', 'body_r128'):
        for d in C.DOMAINS:
            (fake / 'validation' / f'4b_{d}_subset44_{k}_lr3e-4_release.json').write_text(json.dumps({'contract': f'c_{k}_{d}'}))
    old_l1, old_here = C.L1, B.HERE
    C.L1, B.HERE = fake, TMP / 'planhere'
    try:
        B.plan(False)
        out = C.read(TMP / 'planhere/validation/l1_binding.json')
        assert out['arms']['body']['kicad']['run'] == '4b_kicad_subset44_body_r128_lr3e-4' and set(out['arms']) == {'mapped', 'body'}
    finally:
        C.L1, B.HERE = old_l1, old_here


@test
def T11_dry_asset_sources():
    """P-L9-5 (2026-11-07): dry sources are Sep-12 trained-tensor assets. dry_asset_export composes native + asset,
    refuses a wrong sha256 / key set / dtype; the bank's raw-storage sha256 equals the sha256 of the assets' raw
    safetensors bytes concatenated (the comparator used for the paper's triple_bank.pt, README P-L9-7); the real
    validation/dry_sources.json names the six assets with the manifest hashes."""
    import struct
    import hashlib
    import torch
    from safetensors.torch import save_file
    import l9_bind as B
    g = torch.Generator().manual_seed(1)
    keys = {'mapped': B.trained_keys('mapped'), 'body': B.trained_keys('body')}
    assert keys['mapped'] == {'fc.weight'} and len(keys['body']) == 35
    native = {k: torch.randn(4, 3, generator=g).bfloat16() for k in keys['body'] | keys['mapped'] | {'hidden_norm.weight'}}
    d = TMP / 'dry'; d.mkdir(parents=True, exist_ok=True)
    for arm in ('mapped', 'body'):
        part = {k: torch.randn(4, 3, generator=g).bfloat16() for k in keys[arm]}
        save_file(part, str(d / f'{arm}.safetensors'))
        src = dict(asset=str(d / f'{arm}.safetensors'), asset_sha256=C.sha(d / f'{arm}.safetensors'))
        exp = B.dry_asset_export(arm, src, native)
        assert exp.keys() == native.keys()
        assert all(torch.equal(exp[k], part[k] if k in part else native[k]) for k in native)
        for bad in (dict(src, asset_sha256='0' * 64),):
            try:
                B.dry_asset_export(arm, bad, native); raise RuntimeError('wrong sha accepted')
            except AssertionError:
                pass
        wrong = dict(part, **{'hidden_norm.weight': native['hidden_norm.weight']})
        save_file(wrong, str(d / f'{arm}_wrong.safetensors'))
        try:
            B.dry_asset_export(arm, dict(asset=str(d / f'{arm}_wrong.safetensors'), asset_sha256=C.sha(d / f'{arm}_wrong.safetensors')), native)
            raise RuntimeError('extra key accepted')
        except AssertionError:
            pass
        save_file({k: v.float() for k, v in part.items()}, str(d / f'{arm}_fp32.safetensors'))
        try:
            B.dry_asset_export(arm, dict(asset=str(d / f'{arm}_fp32.safetensors'), asset_sha256=C.sha(d / f'{arm}_fp32.safetensors')), native)
            raise RuntimeError('wrong dtype accepted')
        except AssertionError:
            pass
    ws, raw = [], hashlib.sha256()
    for i in range(3):
        w = torch.randn(8, 16, generator=g).bfloat16()
        ws.append(w)
        save_file({'fc.weight': w}, str(d / f'fc{i}.safetensors'))
        with open(d / f'fc{i}.safetensors', 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); s, e = h['fc.weight']['data_offsets']
            f.seek(8 + n + s); raw.update(f.read(e - s))
    assert hashlib.sha256(torch.stack(ws).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() == raw.hexdigest()
    real = C.read(HERE / 'validation/dry_sources.json')['arms']
    assert set(real) == {'mapped', 'body'} and all(set(real[a]) == set(C.DOMAINS) for a in real)
    for arm, kind in (('mapped', 'maps_full'), ('body', 'body_r128')):
        for dom in C.DOMAINS:
            r = real[arm][dom]
            assert r['asset'] == f'/home/yashas.kotre/spec_decode/transformers_20260912_assets/{dom}_{kind}.safetensors'
            assert len(r['asset_sha256']) == 64 and r['asset_sha256'] == r['manifest_sha256']


@test
def T12_body_runtime_capture_and_oracle():
    """A1: runtime + oracle on cpu_mock_vllm (see its docstring for the emulated vLLM 0.28 semantics)."""
    import cpu_mock_vllm as M
    root = M.write_mock(TMP / 'mockvllm')
    new, old = HERE / 'l9_body_runtime.py', C.FIVEW / 'body_runtime.py'

    def run(name, runtime):
        work = TMP / 'mock' / name
        work.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONPATH=f'{root}:{HERE}', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2')
        p = subprocess.run([sys.executable, '-B', str(HERE / 'cpu_mock_vllm.py'), str(work), name, str(runtime)],
                           capture_output=True, text=True, env=env, timeout=600)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(p.stdout.strip().splitlines()[-1])
    pre = run('pre_a1', old)          # pinned fivew runtime = the behaviour of the 2026-11-07 gate cells
    assert pre['lora_kernels_captured'] == 0, pre
    assert abs(pre['served_graph_vs_merged'] - pre['native_vs_merged']) < 1e-6 and pre['native_vs_merged'] > 0.05, pre
    assert pre['eager_vs_merged'] < 0.02 and pre['context_kv_vs_merged'] < 0.02, pre          # eager math was right
    o = pre['oracle']
    assert not o['passed'] and any(p.startswith('O2') for p in o['problems']) and o['worst_scale_deviation'] < 0.05, o
    fixed = run('fixed', new)
    assert fixed['first_proposal'] == 'ok' and fixed['lora_kernels_captured'] > 0 and fixed['hooks_compiled'] is True, fixed
    assert fixed['served_graph_vs_merged'] < 0.02 and fixed['eager_vs_merged'] < 0.02 and fixed['context_kv_vs_merged'] < 0.02, fixed
    assert fixed['oracle']['passed'] and all(g['passed'] for g in fixed['oracle']['graph']), fixed['oracle']
    assert fixed['kernel_check_wrapped'] == {'passed': True, 'has_l9_oracle': True}
    stale = run('stale_cache', new)
    assert stale['first_proposal'].startswith('AssertionError: A1') and stale['hooks_compiled'] is False, stale
    assert abs(stale['served_graph_vs_merged'] - stale['native_vs_merged']) < 1e-6
    assert not stale['oracle']['passed'] and {p[:2] for p in stale['oracle']['problems']} >= {'O2', 'O3'}, stale['oracle']
    for name, dev in (('scale_twice', 1.0), ('scale_missing', 0.5)):
        r = run(name, new)
        assert not r['oracle']['passed'] and abs(r['oracle']['worst_scale_deviation'] - dev) < 0.05, (name, r['oracle'])
        assert r['kernel_check_wrapped']['passed'] is False


def main():
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir()
    try:
        for t in [T1_paper_exec_and_report, T2_benchmark_archived, T3_body_runtime_and_vllm, T4_bind_math, T5_serve_helpers,
                  T6_audits, T7_aggregate, T8_make_jobs, T9_policy_and_guard, T10_node_check_and_plan, T11_dry_asset_sources,
                  T12_body_runtime_capture_and_oracle]:
            t()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
        shutil.rmtree(HERE / '__pycache__', ignore_errors=True)
    passed = sum(v == 'PASS' for v in RESULTS.values())
    C.write(HERE / 'audit/cpu_tests.json', dict(passed=passed, total=len(RESULTS), results=RESULTS))
    for k, v in RESULTS.items():
        print(k, v if v == 'PASS' else v[:3000])
    print(f'{passed}/{len(RESULTS)} PASS')
    return 0 if passed == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
