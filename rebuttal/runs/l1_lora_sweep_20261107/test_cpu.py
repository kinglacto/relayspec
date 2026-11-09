#!/usr/bin/env python3
"""CPU-only checks of the package (no CUDA, no Turing access, no job submission). Writes audit/cpu_tests.json.

  python3 test_cpu.py

T1 contract-level code diffs (verify_contracts.static): fit_lora AST, collect_missing substitutions, paper references.
T2 fit wrapper: the compiled module carries LR/KINDS, identity appends the LR tag, the guard refuses while the policy
   flags are false, PCA hashes are required before any fit, the transformation is a no-op at LR 1e-4.
T3 trainable parameter counts of all nine arms on the meta device with the unchanged historical classes
   (auf32/five_ba32 model.py) and PEFT 0.20: maps_full 32,768,000; maps_r128 3,276,800; fusion_delta 32,768,000;
   body_rN = 286,720 N (r11 3,153,920 ... r256 73,400,320); joint 69,468,160. Also checks the L3 ordering argument:
   building the identity maps BEFORE the LoRA injection would freeze them (PEFT marks only adapters trainable).
T4 dev split: builders reproduce Table 2; dev/reserve equal the first 128 candidates after the recorded exposure
   skips; dev = rows[0::2]; no overlap with Table 2, training subsets, or each other; file hashes recorded.
T5 evaluation wrapper: dev case swaps only the eval file (+ l1_split marker), test case equals the canonical case, the
   guard refuses while the policy flags are false.
T6 job rendering: every stage renders; <= 4 concurrent GPUs by construction; CPU-only jobs <= 2 CPUs; node08,
   account/partition/qos as the historical jobs; no Python file in the package calls sbatch/scancel/srun.
T8 selection rule on synthetic dev tables; dev contract = test contract with exactly 3 fields substituted.
T7 S1 wrappers compile; capture records for the reference manifests are well-formed (math/NanoCoder reused part,
   KiCad from the Turing-backup audit is checked on the node by stage_assets/s1_capture).
Amendment A3 (2026-11-08, README). T6 now renders into a temporary directory (jobs/ holds the submitted, hand-lowered
limits and must not be rewritten). Results are written to audit/cpu_tests_a3.json (audit/cpu_tests.json keeps the G0 run).
T9  A3 constants and fit wrapper: LRS unchanged, ALL_LRS = LRS + 3e-3, the six A3 arms (exact names) and the three
    excluded ones, six a3_* policy flags all false, 3e-3 runs guarded by a3_fit_* flags, non-A3 kinds refused at 3e-3,
    the compiled fit_lora AST still differs from the original only by LR/KINDS.
T10 fit contracts: all 135 original fit releases are reconstructed with the pre-A3 wrapper hashes (audit/pre_a3); a
    3e-3 contract differs from the 1e-3 contract of the same kind/target only in lr and the two A3-changed wrapper hashes.
T11 evaluation wrapper with --campaign a3: case gains only l1_campaign; guard uses a3_eval_* flags; the A3 contract is the
    audited template with exactly case.l1_campaign and code[l1/l1_eval.py] replaced; no A3 key equals an original key.
T12 A3 selection: the unchanged rule over {re-measured incumbent, 3e-3}; divergence keeps the incumbent; a missing
    incumbent re-measurement stops; choose() still reproduces every original selection from the recorded dev table.
T13 A3 job rendering (temporary directory): counts, A3 kinds at 3e-3, --campaign a3, incumbent checkpoints from
    selection.json, incumbent/3e-3 pairs consecutive in one lane, limits, resources, <= 4 GPUs; jobs/ is unchanged.
Amendment A4 (2026-11-09, README). Results are written to audit/cpu_tests_a4.json (cpu_tests_a3.json is kept).
T14 A4 constants and untouched files: TEST_PASSES/NATIVE_TEST_PASSES unchanged; A4 = fusion_delta passes [1, 2] on the 8
    approved checkpoints (re-derived from the selections); a4_test_authorized exists and is false and the job guard
    refuses on it; the 23 A3 fit releases still reconstruct with the current common_l1.py/l1_fit.py (so neither changed);
    l1_eval.py is the wrapper of the A3 runs; audit/pre_a4 copies match their SHA256SUMS.
T15 A4 releases: every pre-A4 validation file is byte-identical; the only new ones are the 16 A4 releases and
    a4_test_plan.json; each A4 key = the audited template + checkpoint with timing_pass 1/2 (+ current wrapper hash),
    its pass 0 reproduces the existing plan key, the diff vs pass 0 is exactly timing_pass (A3) or timing_pass +
    code[l1/l1_eval.py] (original), C4 allows it, and no A4 key equals an existing key.
T16 A4 job rendering: 16 jobs = the plan's (checkpoint, pass 1/2); resources, limits and timeouts of the test jobs;
    --campaign a3 only for 3e-3; the a4 guard line precedes exec; <= 4 GPUs; jobs/a4_test equals a fresh render; the
    pre-A4 make_jobs.py renders every existing stage byte for byte like the current one; pre-A4 jobs/ files unchanged.
T17 A4 aggregation helpers (synthetic files): only completed A4 passes of the same campaign are added; no note before
    A4 outputs exist.
Amendment A5 (2026-11-09, README). Results are written to audit/cpu_tests_a5.json (cpu_tests_a4.json is kept). The A5
wrapper change makes the state checks of T14/T15 that compare the current l1_eval.py hash with the A3/A4 wrapper fail by
design (A3/A4 used the pre-A5 wrapper, audit/pre_a5/l1_eval.py); T2/T5/T14 also check flags that are now true.
T18 A5 wrapper: --campaign a5 is popped, the case gains only l1_campaign = 'a5', the guard reads a5_eval_test_authorized
    (preflight/dev refused), the a3 path is unchanged; the only l1_eval.py change vs pre-A5 is the accepted campaign set.
T19 A5 releases: every pre-A5 validation file is byte-identical; the only new ones are the 45 A5 releases and
    a5_test_plan.json; each key = pass-0 contract + case.l1_campaign/wrapper/timing_pass, pass 0 reproduces the existing
    plan key, C4 allows the diff vs the paper, no key collides with an existing one.
T20 A5 jobs: jobs/a5_test equals a fresh render; 3 jobs x 15 evaluations in the pre-registered order with --campaign a5,
    resources and limits; GPU logging at start/before each/end; 2 lanes; every existing stage renders byte for byte like
    the pre-A5 make_jobs.py; pre-A5 jobs/ files unchanged.
T21 A5 GPU-log parser (synthetic log): one UUID throughout -> same GPU; a changed UUID -> not same GPU.
"""
import json
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_l1 import (ROOT, X, DOMAINS, ARMS, KIND_PARAMS, BODY_PER_RANK, JOINT, read, sha, write)  # noqa: E402

RESULTS = []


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
    import l1_fit
    os.environ.pop('SLURM_JOB_ID', None)
    mod = l1_fit.build_module(3e-4)
    assert mod.LR == 3e-4 and mod.KINDS == l1_fit.PAPER_KINDS + l1_fit.NEW_KINDS and mod.__file__ == str(X / 'fit_lora.py')
    l1_fit.install(mod, 3e-4, 43)
    assert mod.identity('math', 43, 'body_r64') == 'math_subset43_body_r64_lr3e-4'
    assert mod.HERE == HERE
    for pf in (True, False):
        try:
            mod.execution_guard(preflight=pf); raise AssertionError('guard did not refuse')
        except RuntimeError as e:
            assert 'execution_policy.json' in str(e)
    if not (HERE / 'validation/pca_sha256.json').exists():
        try:
            mod.source_hashes(); raise AssertionError('source_hashes without PCA')
        except RuntimeError:
            pass
    import ast
    orig, new = l1_fit.transformed_tree()
    names = {n.id for n in ast.walk(new) if isinstance(n, ast.Name)} - {n.id for n in ast.walk(orig) if isinstance(n, ast.Name)}
    assert names == {'LR', 'KINDS'}, names
    return dict(new_names=sorted(names))


@test
def t3_param_counts():
    import torch
    import peft.import_utils
    import peft.tuners.lora.torchao as peft_torchao
    # local laptop only: its torchao 0.15 makes PEFT's optional torchao dispatcher raise; the node env has no such
    # conflict. Declaring torchao unavailable does not change how nn.Linear layers are wrapped.
    peft.import_utils.is_torchao_available = peft_torchao.is_torchao_available = lambda: False
    os.environ.update(SD_DOMAIN='math', SD_OBJECTIVE='auf', SD_ANCHORS='32')
    saved = {k: sys.modules.pop(k) for k in ('common', 'model') if k in sys.modules}
    sys.path.insert(0, str(ROOT / 'experiments/dflash_auf32_20260912'))
    import model as auf
    DFlash, _, _ = auf.load_upstream()
    from transformers import Qwen3Config
    from peft import LoraConfig, inject_adapter_in_model
    cfg = Qwen3Config.from_pretrained(auf.PAIR / 'draft'); cfg._attn_implementation = 'sdpa'
    body = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']

    def draft():
        with torch.device('meta'):
            d = DFlash(cfg).to(dtype=torch.bfloat16)
        d.requires_grad_(False); return d

    def trainable(d):
        return sum(p.numel() for p in d.parameters() if p.requires_grad)

    def lora(d, r):
        inject_adapter_in_model(LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0, bias='none', target_modules=body), d)
        return d
    counts = {}
    with torch.device('meta'):
        pass
    d = draft(); d.fc = auf.MapProjection(d.fc.weight, 0, False); counts['maps_full'] = trainable(d)
    d = draft()
    with torch.device('meta'):
        d.fc = auf.FullDelta(d.fc.weight)
    counts['fusion_delta'] = trainable(d)
    d = draft(); d.fc = auf.MapProjection(d.fc.weight, 128, True); counts['maps_r128'] = trainable(d)   # same shapes as PCA init
    for r in (11, 16, 64, 128, 256):
        counts[f'body_r{r}'] = trainable(lora(draft(), r))
    d = lora(draft(), 128); d.fc = auf.MapProjection(d.fc.weight, 0, False); counts[JOINT] = trainable(d)
    wrong = draft(); wrong.fc = auf.MapProjection(wrong.fc.weight, 0, False); lora(wrong, 128)
    frozen_maps = not any(p.requires_grad for p in wrong.fc.parameters())
    for k, v in counts.items():
        assert v == KIND_PARAMS[k], (k, v, KIND_PARAMS[k])
    assert BODY_PER_RANK * 11 == 3_153_920 and abs(11 * BODY_PER_RANK - 3_276_800) < abs(12 * BODY_PER_RANK - 3_276_800)
    assert frozen_maps, 'PEFT did not freeze pre-existing parameters; joint ordering argument would not hold'
    for k in ('common', 'model'):
        sys.modules.pop(k, None)
    sys.modules.update(saved); sys.path.remove(str(ROOT / 'experiments/dflash_auf32_20260912'))
    return dict(counts=counts, maps_before_lora_get_frozen=frozen_maps, r11_vs_maps_r128=11 * BODY_PER_RANK - 3_276_800)


@test
def t4_dev_split():
    import build_dev_split as b
    from transformers import AutoTokenizer
    prov = read(HERE / 'data/dev/dev_provenance.json')['domains']
    toks = {d: AutoTokenizer.from_pretrained(b.TOK[d], local_files_only=True) for d in DOMAINS}
    built = {'math': b.math_candidates(), 'kicad': b.kicad_candidates(), 'nanocoder': b.nanocoder_candidates(toks['nanocoder'])}
    info = {}
    for d in DOMAINS:
        rows, fields = built[d]
        ev = json.loads(b.EVAL[d].read_text())
        assert [r['group_id'] for r in rows[:128]] == [r['group_id'] for r in ev]
        skipped = set(prov[d]['skipped_ids'])
        keep = [r for r in rows[128:] if r['group_id'] not in skipped][:128]
        dev, res = keep[:64], keep[64:128]
        f = json.loads((HERE / f'data/dev/{d}_dev.json').read_text())
        assert sha(HERE / f'data/dev/{d}_dev.json') == prov[d]['sha256']
        assert [r['group_id'] for r in f[0::2]] == [r['group_id'] for r in dev] == prov[d]['dev_ids']
        assert [r['group_id'] for r in f[1::2]] == [r['group_id'] for r in res] == prov[d]['reserve_ids']
        assert all(set(r) == set(fields) for r in f) and len(f) == 128
        train = set()
        for s in (43, 44):
            train |= {r['group_id'] for r in read(X / f'prompt_data/4b_{d}_subset{s}.json')['rows']}
        ids = {r['group_id'] for r in f}
        assert not ids & {r['group_id'] for r in ev} and not ids & train and len(ids) == 128
        for r in dev:
            assert prov[d]['dev_prompt_token_ids'][r['group_id']] == b.render(toks[d], r['messages'])
        info[d] = dict(sha=prov[d]['sha256'][:12], skipped=len(skipped))
    return info


@test
def t5_eval_wrapper():
    for k in ('common', 'model', 'evaluate'):
        sys.modules.pop(k, None)
    import l1_eval
    sys.path.insert(0, str(X))
    os.environ.pop('SLURM_JOB_ID', None)
    a = SimpleNamespace(pair=None, size='4b', domain='kicad', task=None, method='mapped', temperature=0.)
    l1_eval.SPLIT = 'test'; test_case = l1_eval.resolve_case(a)
    assert test_case == l1_eval._canonical_case(a)
    l1_eval.SPLIT = 'dev'; dev_case = l1_eval.resolve_case(a)
    diff = {k for k in set(dev_case) | set(test_case) if dev_case.get(k) != test_case.get(k)}
    assert diff == {'eval', 'l1_split'} and dev_case['eval'].endswith('data/dev/kicad_dev.json')
    for pf in (True, False):
        try:
            l1_eval.execution_guard(preflight=pf); raise AssertionError('guard did not refuse')
        except RuntimeError:
            pass
    return dict(test_case=test_case['eval'], dev_case=dev_case['eval'])


@test
def t6_jobs():
    import make_jobs
    out = {}
    tmp = tempfile.TemporaryDirectory()   # A3: never rewrite jobs/ (it holds the submitted scripts)
    for stage in ['stage', 's1_preflight', 's1', 'fit_preflight', 'eval_preflight', 'sweep', 'dev']:
        s = make_jobs.render(stage, 'node08', 4, root=tmp.name)
        out[stage] = dict(jobs=s['jobs'], gpu_h=s['estimated_gpu_hours'])
        for f in (Path(tmp.name) / stage).glob('*.sbatch'):
            t = f.read_text()
            assert '--nodelist=node08' in t and '--account=priyesh.shukla' in t and '--partition=u22' in t and '--qos=high' in t
            gpus = int(re.search(r'gres=gpu:(\d)', t).group(1)) if 'gres=gpu' in t else 0
            cpus = int(re.search(r'cpus-per-task=(\d+)', t).group(1))
            assert gpus or cpus <= 2, f.name
            assert 'rebuttal/runs/l1_lora_sweep_20261107/' in t
        for g in s['plan']:
            assert len(g['lanes']) * max(1, g['gpus_per_job']) <= 4
    for f in HERE.glob('*.py'):
        if f.name in ('test_cpu.py',):
            continue
        code = f.read_text()
        assert not re.search(r"\b(subprocess|os\.system)\b.*\b(sbatch|scancel|srun)\b", code), f.name
    tmp.cleanup()
    return out


@test
def t7_s1_wrappers():
    import s1_generate
    compile(s1_generate.substituted_source(), str(s1_generate.SOURCE), 'exec')
    import s1_capture
    recs = s1_capture.preflight_records('math')
    assert len(recs) == 3 and all(r['full_ids'] == r['prompt_token_ids'] + r['output_ids'] for r in recs)
    m = s1_capture.reference_manifest('nanocoder', 43)
    reused = sum('dflash_decay32' in i['path'] for i in m['items'])
    import gzip
    bundle = json.load(gzip.open(ROOT / 'experiments/eagle_repeats_20260925/tokens/nanocoder_reused.json.gz', 'rt'))
    assert all(i['id'] in bundle for i in m['items'] if 'dflash_decay32' in i['path'])
    return dict(math_preflight_records=len(recs), nanocoder43_reused_in_bundle=reused)


@test
def t8_selection_and_dev_contract():
    import select_lr
    c = {'3e-5': dict(tps=100.0, tau=5.0), '1e-4': dict(tps=110.0, tau=5.5), '3e-4': dict(tps=109.0, tau=5.9), '1e-3': dict(tps=90.0, tau=6.5)}
    assert select_lr.choose(c) == '3e-4'                     # within 2% of best -> higher tau wins
    c['3e-4']['tps'] = 107.0
    assert select_lr.choose(c) == '1e-4'                     # 2.7% below best -> not tied
    c2 = {'1e-4': dict(tps=100.0, tau=5.0), '3e-4': dict(tps=99.0, tau=5.0)}
    assert select_lr.choose(c2) == '1e-4'                    # equal tau -> higher TPS
    assert select_lr.choose({}) is None
    import audit_evals, glob
    f = sorted(glob.glob(str(X / 'evaluations/*/part0.json')))
    ref = next(json.loads(Path(x).read_text())['contract'] for x in f
               if 'kicad' in (json.loads(Path(x).read_text())['contract']['case'].get('adapter') or ''))
    dev = audit_evals.dev_template(ref, 'kicad')
    import verify_contracts
    a, b = verify_contracts.flat(dev), verify_contracts.flat(ref)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    assert diff == ['case.eval', 'case.l1_split', 'eval_sha'], diff
    return dict(dev_contract_diff=diff)


def _raises(fn, exc, text=''):
    try:
        fn()
    except exc as e:
        assert text in str(e), (text, str(e)); return str(e)
    raise AssertionError(f'{fn} did not raise {exc.__name__}')


def _diff(x, y):
    return sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))


@test
def t9_a3_fit_wrapper():
    import common_l1 as c
    import l1_fit
    assert c.LRS == {'3e-5': 3e-5, '1e-4': 1e-4, '3e-4': 3e-4, '1e-3': 1e-3}
    assert c.ALL_LRS == {**c.LRS, '3e-3': 3e-3} and c.lr_tag(3e-3) == '3e-3' and c.lr_tag(1e-3) == '1e-3'
    arm_kind = {a['arm']: a['kind'] for a in ARMS}
    assert c.A3_KINDS == ['maps_full', 'fusion_delta', 'body_r16', 'body_r64', 'body_r128', 'body_r256']
    assert all(arm_kind[k] == k for k in c.A3_KINDS), 'A3 kinds must be the exact arm names'
    excluded = sorted(a for a, k in arm_kind.items() if k not in c.A3_KINDS)
    assert excluded == sorted(['body_r11', 'maps_r128', 'maps_full+body_r128']), excluded
    pol = read(HERE / 'execution_policy.json'); flags = {k: v for k, v in pol.items() if k.startswith('a3_')}
    assert sorted(flags) == sorted(f'a3_{x}_authorized' for x in ('fit_preflight', 'eval_preflight', 'fit_sweep', 'eval_dev', 'fit_final', 'eval_test'))
    assert not any(flags.values()), 'A3 flags must start false'
    os.environ.pop('SLURM_JOB_ID', None)
    m43 = l1_fit.install(l1_fit.build_module(3e-3), 3e-3, 43)
    assert m43.LR == 3e-3 and m43.identity('kicad', 43, 'fusion_delta') == 'kicad_subset43_fusion_delta_lr3e-3'
    _raises(lambda: m43.execution_guard(preflight=True), RuntimeError, 'a3_fit_preflight_authorized')
    _raises(lambda: m43.execution_guard(preflight=False), RuntimeError, 'a3_fit_sweep_authorized')
    m44 = l1_fit.install(l1_fit.build_module(3e-3), 3e-3, 44)
    _raises(lambda: m44.execution_guard(preflight=False), RuntimeError, 'a3_fit_final_authorized')
    m1 = l1_fit.install(l1_fit.build_module(1e-3), 1e-3, 43)   # original-grid runs keep the original flags
    assert 'a3_' not in _raises(lambda: m1.execution_guard(preflight=False), RuntimeError)
    argv = sys.argv[:]
    try:
        for kind in ('body_r11', 'maps_r128', JOINT):
            sys.argv = ['l1_fit.py', '--lr', '3e-3', '--manifest', 'none.json', '--size', '4b', '--kind', kind]
            _raises(l1_fit.main, AssertionError, 'Amendment A3')
    finally:
        sys.argv = argv
    import ast
    orig, new = l1_fit.transformed_tree()
    names = {n.id for n in ast.walk(new) if isinstance(n, ast.Name)} - {n.id for n in ast.walk(orig) if isinstance(n, ast.Name)}
    assert names == {'LR', 'KINDS'}, names
    return dict(a3_kinds=c.A3_KINDS, excluded=excluded, a3_flags=flags)


@test
def t10_a3_fit_contracts():
    import audit_fits
    import verify_contracts
    from common_l1 import LRS, digest
    assert {f'l1/{n}': sha(HERE / 'audit/pre_a3' / n) for n in ('l1_fit.py', 'common_l1.py')} == audit_fits.PRE_A3
    s1 = read(HERE / 'validation/s1_receipt.json')['manifests']
    n = 0
    for f in sorted((HERE / 'validation').glob('4b_*_release.json')):
        rid = f.name[:-len('_release.json')]
        d, sub = rid.split('_')[1], int(rid.split('_')[2][6:])
        k, lr = rid.split('_subset', 1)[1].split('_', 1)[1].rsplit('_lr', 1)[0], rid.rsplit('_lr', 1)[1]
        if lr not in LRS:
            continue
        assert digest(audit_fits.contract(s1[f'4b_{d}_subset{sub}'], k, lr, audit_fits.paper_pins(k))) == read(f)['contract'], rid
        n += 1
    assert n == 135, n
    one = lambda lr: verify_contracts.flat(audit_fits.contract(s1['4b_kicad_subset43'], 'body_r256', lr, audit_fits.paper_pins('body_r256')))  # noqa: E731
    diff = _diff(one('3e-3'), one('1e-3'))
    assert diff == ['implementation.l1/common_l1.py', 'implementation.l1/l1_fit.py', 'lr'], diff
    return dict(original_fit_releases_reconstructed=n, a3_vs_1e3_contract_diff=diff)


@test
def t11_a3_eval_wrapper():
    import copy
    for k in ('common', 'model', 'evaluate'):
        sys.modules.pop(k, None)
    import l1_eval
    import audit_evals
    import verify_contracts
    from common_l1 import digest
    sys.path.insert(0, str(X))
    os.environ.pop('SLURM_JOB_ID', None)
    argv = ['x', '--split', 'dev', '--campaign', 'a3', '--domain', 'math']
    assert l1_eval._pop_campaign(argv) == 'a3' and argv == ['x', '--split', 'dev', '--domain', 'math'] and l1_eval._pop_campaign(argv) is None
    _raises(lambda: l1_eval._pop_campaign(['x', '--campaign', 'b']), SystemExit, 'unknown campaign')
    a = SimpleNamespace(pair=None, size='4b', domain='nanocoder', task=None, method='mapped', temperature=0.)
    try:
        l1_eval.CAMPAIGN, l1_eval.SPLIT = None, 'test'; test_case = l1_eval.resolve_case(a)
        l1_eval.CAMPAIGN = 'a3'; a3_test = l1_eval.resolve_case(a)
        l1_eval.SPLIT = 'dev'; a3_dev = l1_eval.resolve_case(a)
        assert _diff(a3_test, test_case) == ['l1_campaign'] and a3_test['l1_campaign'] == 'a3'
        assert _diff(a3_dev, test_case) == ['eval', 'l1_campaign', 'l1_split']
        for split in ('dev', 'test'):
            l1_eval.SPLIT = split
            _raises(lambda: l1_eval.execution_guard(preflight=True), RuntimeError, 'a3_eval_preflight_authorized')
            _raises(lambda: l1_eval.execution_guard(preflight=False), RuntimeError, f'a3_eval_{split}_authorized')
    finally:
        l1_eval.CAMPAIGN, l1_eval.SPLIT = None, None
    templates = read(HERE / 'validation/eval_templates.json')
    original_keys = set()
    for plan in ('dev_plan.json', 'test_plan.json'):
        for v in read(HERE / 'validation' / plan).values():
            original_keys |= set(v.get('keys', []))
    flat = verify_contracts.flat
    for d in DOMAINS:
        for method in ('native', 'mapped'):
            ref = templates[f'{d}/test/{method}']
            c = audit_evals.a3_expected(ref)
            assert _diff(flat(c), flat(ref)) == ['case.l1_campaign', 'code.l1/l1_eval.py']
            assert c['code']['l1/l1_eval.py'] == sha(HERE / 'l1_eval.py') != ref['code']['l1/l1_eval.py']
            dev = audit_evals.dev_template(c, d)
            assert _diff(flat(dev), flat(c)) == ['case.eval', 'case.l1_split', 'eval_sha']
            assert _diff(flat(dev), flat(templates[f'{d}/dev/{method}'])) == ['case.l1_campaign', 'code.l1/l1_eval.py']
            for x in (c, dev):
                for p in (0, 1, 2):
                    y = copy.deepcopy(x); y['timing_pass'] = p
                    assert digest(y) not in original_keys, 'A3 key collides with an original evaluation'
    return dict(original_keys=len(original_keys), a3_contract_diff=['case.l1_campaign', 'code.l1/l1_eval.py'])


@test
def t12_a3_selection():
    import select_lr
    ok = lambda tps, tau: dict(status='ok', tps=tps, tau=tau)  # noqa: E731
    assert select_lr.a3_decide('1e-3', {'1e-3': ok(300., 10.), '3e-3': ok(320., 10.5)}) == '3e-3'    # faster beyond the band
    assert select_lr.a3_decide('1e-3', {'1e-3': ok(300., 10.), '3e-3': ok(290., 11.)}) == '1e-3'     # 3.3% slower: not tied
    assert select_lr.a3_decide('1e-3', {'1e-3': ok(300., 10.), '3e-3': ok(295., 10.4)}) == '3e-3'    # tied: higher tau
    assert select_lr.a3_decide('3e-4', {'3e-4': ok(300., 10.4), '3e-3': ok(305., 10.)}) == '3e-4'    # tied: incumbent's tau
    assert select_lr.a3_decide('1e-3', {'1e-3': ok(300., 10.), '3e-3': ok(300., 10.)}) == '1e-3'     # all equal: smaller LR
    assert select_lr.a3_decide('1e-3', {'1e-3': ok(300., 10.), '3e-3': dict(status='no export index (fit missing or diverged)')}) == '1e-3'
    _raises(lambda: select_lr.a3_decide('1e-3', {'1e-3': dict(status='dev evaluation missing'), '3e-3': ok(1., 1.)}), SystemExit, 'incumbent')
    sel = read(HERE / 'selection.json'); n = 0
    for k, per in sel['dev_table'].items():
        for d, rows in per.items():
            assert select_lr.choose({lr: r for lr, r in rows.items() if r.get('status') == 'ok'}) == sel['chosen'][k][d], (k, d)
            n += 1
    return dict(original_selections_reproduced=n)


@test
def t13_a3_jobs():
    import make_jobs
    from common_l1 import A3_KINDS, run_id
    snap = lambda: {str(q): sha(q) for q in sorted((HERE / 'jobs').rglob('*')) if q.is_file()}  # noqa: E731
    before = snap()
    chosen = read(HERE / 'selection.json')['chosen']
    changed = [('fusion_delta', 'math'), ('maps_full', 'kicad'), ('body_r16', 'kicad')]   # synthetic, for rendering only
    saved = make_jobs.a3_changed, make_jobs.a3_planned
    make_jobs.a3_changed = lambda: changed
    make_jobs.a3_planned = lambda: {run_id(d, s, k, '3e-3') for k, d in changed for s in (43, 44)}
    out = {}
    limits = {'dev': {'math': 15, 'nanocoder': 15, 'kicad': 45}, 'test': {'math': 20, 'nanocoder': 20, 'kicad': 50}}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for stage in ['a3_fit_preflight', 'a3_eval_preflight', 'a3_sweep', 'a3_dev', 'a3_final_fit', 'a3_test']:
                s = make_jobs.render(stage, 'node08', 4, root=tmp)
                out[stage] = dict(jobs=s['jobs'], gpu_h=s['estimated_gpu_hours'], limit_gpu_h=s['time_limit_envelope_gpu_hours'])
                for g in s['plan']:
                    assert len(g['lanes']) * max(1, g['gpus_per_job']) <= 4
                for f in (Path(tmp) / stage).glob('*.sbatch'):
                    t = f.read_text(); lim = int(re.search(r'--time=(\d+)', t).group(1))
                    assert all(x in t for x in ('--nodelist=node08', '--account=priyesh.shukla', '--partition=u22', '--qos=high',
                                                '#SBATCH --job-name=l1-a3', 'rebuttal/runs/l1_lora_sweep_20261107/'))
                    assert f'exec timeout --signal=TERM {max(60, lim * 60 - 60)} ' in t
                    gpus = int(re.search(r'gres=gpu:(\d)', t).group(1)) if 'gres=gpu' in t else 0
                    assert gpus or int(re.search(r'cpus-per-task=(\d+)', t).group(1)) <= 2
                    if 'l1_fit.py' in t:
                        kind = re.search(r'--kind (\S+)', t).group(1)
                        assert '--lr 3e-3' in t and kind in A3_KINDS and gpus == 2 and lim == (20 if '--preflight' in t else 25)
                    elif 'l1_eval.py' in t:
                        split, d = re.search(r'--split (\S+)', t).group(1), re.search(r'--domain (\S+)', t).group(1)
                        assert '--campaign a3' in t and gpus == 1 and lim == (30 if '--preflight' in t else limits[split][d])
                    else:
                        assert 'export_index.py' in t and '--runs' in t and gpus == 0 and lim == 60
                        assert all(r.endswith('_lr3e-3') for r in re.search(r'--runs (\S+)', t).group(1).split(','))
            sched = json.loads((Path(tmp) / 'schedule_a3_dev.json').read_text())
            lanes = [l for g in sched['plan'] for l in g['lanes']]
            for d in DOMAINS:
                for k in A3_KINDS:
                    inc, new = (f"a3dev_{run_id(d, 43, k, lr)[3:]}_p0" for lr in (chosen[k][d], '3e-3'))
                    lane = next(l for l in lanes if inc in l)
                    assert new in lane and abs(lane.index(inc) - lane.index(new)) == 1, (inc, new)
                    args = sched['commands'][inc]['args']
                    assert args[args.index('--checkpoint') + 1] == f'rebuttal/runs/l1_lora_sweep_20261107/fits/4b_{d}_subset43_{k}_lr{chosen[k][d]}/export/model.safetensors'
            test_args = json.loads((Path(tmp) / 'schedule_a3_test.json').read_text())['commands']
            natives = sorted({a['args'][4] for a in test_args.values() if 'native' in a['args']})
            assert natives == ['kicad', 'math'], natives
    finally:
        make_jobs.a3_changed, make_jobs.a3_planned = saved
    assert [out[s]['jobs'] for s in out] == [18, 6, 21, 39, 3 + 2, 2 + 6 + 2 + 6], out
    if not (HERE / 'selection_a3.json').exists():
        _raises(lambda: make_jobs.stage_jobs('a3_test'), SystemExit, 'selection_a3.json')
    assert snap() == before, 'jobs/ was modified'
    return out


def _sums(name):
    out = {}
    for line in (HERE / 'audit/pre_a4' / name).read_text().splitlines():
        h, path = line.split(None, 1); out[path.strip()] = h
    return out


@test
def t14_a4_constants():
    import common_l1 as c
    import audit_evals
    import audit_fits
    from common_l1 import digest
    assert c.TEST_PASSES == {a['kind']: ([0, 1, 2] if a['kind'] == 'maps_full' else [0]) for a in ARMS} and c.NATIVE_TEST_PASSES == [0, 1, 2]
    assert audit_evals.A4_KIND == 'fusion_delta' and audit_evals.A4_PASSES == [1, 2]
    assert audit_evals.A4_CELLS == [('original', 'math', '1e-3'), ('original', 'kicad', '1e-3'), ('original', 'nanocoder', '3e-4'), ('a3', 'kicad', '3e-3')]
    cells = audit_evals.a4_cells()
    assert len(cells) == 8 and len({r for *_, r in cells}) == 8 and all('_fusion_delta_lr' in r for *_, r in cells)
    pol = read(HERE / 'execution_policy.json')
    assert pol.get('a4_test_authorized') is False, 'a4_test_authorized must exist and start false'
    os.environ.pop('SLURM_JOB_ID', None)
    _raises(lambda: c.guard('a4_test_authorized'), RuntimeError, 'a4_test_authorized')
    s1 = read(HERE / 'validation/s1_receipt.json')['manifests']; n = 0
    for f in sorted((HERE / 'validation').glob('4b_*_lr3e-3_release.json')):
        rid = f.name[:-len('_release.json')]
        d, sub = rid.split('_')[1], int(rid.split('_')[2][6:]); k = rid.split('_subset', 1)[1].split('_', 1)[1].rsplit('_lr', 1)[0]
        assert digest(audit_fits.contract(s1[f'4b_{d}_subset{sub}'], k, '3e-3', audit_fits.paper_pins(k))) == read(f)['contract'], rid
        n += 1
    assert n == 23, n
    assert sha(HERE / 'l1_eval.py') == read(HERE / 'validation/eval_templates_a3.json')['kicad/test/mapped']['code']['l1/l1_eval.py']
    bad = [p for p, h in _sums('SHA256SUMS').items() if sha(HERE / 'audit/pre_a4' / p) != h]
    assert not bad, bad
    return dict(a4_checkpoints=len(cells), a3_fit_releases_reconstructed=n)


@test
def t15_a4_releases():
    import copy
    import glob
    import audit_evals
    import verify_contracts
    from common_l1 import digest
    flat = verify_contracts.flat
    before = _sums('validation_SHA256SUMS')
    changed = [p for p, h in before.items() if not (HERE / p).exists() or sha(HERE / p) != h]
    assert not changed, f'pre-A4 validation files changed: {changed}'
    plan = read(HERE / 'validation/a4_test_plan.json')
    keys = [k for v in plan.values() for k in v['keys']]
    now = {str(p.relative_to(HERE)) for p in (HERE / 'validation').iterdir() if p.is_file()}
    assert now - set(before) == {f'validation/eval_{k}_release.json' for k in keys} | {'validation/a4_test_plan.json'}, sorted(now - set(before))
    assert len(keys) == len(set(keys)) == 16 and not set(keys) & audit_evals.existing_keys()
    assert sorted(plan) == sorted(r for *_, r in audit_evals.a4_cells())
    refs = {}
    for f in glob.glob(str(X / 'evaluations/*/part0.json')):
        j = json.loads(Path(f).read_text()); cc = j['contract']; d = verify_contracts.ADAPTER.get(cc['case'].get('adapter') or '')
        if d and cc['temperature'] == 0 and not j.get('preflight'):
            refs.setdefault((d, cc['method']), cc)
    wrapper = sha(HERE / 'l1_eval.py')
    for rid, v in plan.items():
        camp, d = v['campaign'], v['domain']
        pname, tname = audit_evals.A4_SOURCES[camp]
        c0 = copy.deepcopy(read(HERE / 'validation' / tname)[f'{d}/test/mapped']); c0['checkpoint_sha'] = v['export_sha256']; c0['timing_pass'] = 0
        assert digest(c0) == v['pass0_key'] == read(HERE / 'validation' / pname)[rid]['keys'][0], rid
        assert v['passes'] == [1, 2] and v['l1_eval_sha'] == dict(pass0=c0['code']['l1/l1_eval.py'], a4=wrapper)
        for p, k in zip(v['passes'], v['keys']):
            c = audit_evals.a4_expected(c0, p)
            assert digest(c) == k, (rid, p)
            assert _diff(flat(c), flat(c0)) == (['timing_pass'] if camp == 'a3' else ['code.l1/l1_eval.py', 'timing_pass']), (rid, p)
            rel = read(HERE / 'validation' / f'eval_{k}_release.json')
            assert rel['passed'] and rel['manual_audit'] and rel['contract'] == k and rel['review'].startswith('L1 A4 ')
            allowed = {'checkpoint_sha', 'timing_pass'} | ({'case.l1_campaign'} if camp == 'a3' else set())
            bad = [x for x in _diff(flat(c), flat(refs[(d, 'mapped')])) if x not in allowed and not (x.startswith('code.l1/') or x[5:] in verify_contracts.AUX)]
            assert not bad, (rid, bad)
    return dict(a4_releases=len(keys), checkpoints=len(plan), pre_a4_validation_files_unchanged=len(before))


@test
def t16_a4_jobs():
    import importlib.util
    import make_jobs
    from common_l1 import A3_KINDS  # noqa: F401
    plan = read(HERE / 'validation/a4_test_plan.json')
    want = {(r, p) for r, v in plan.items() for p in v['passes']}
    limits = {'math': 20, 'nanocoder': 20, 'kicad': 50}
    stages = ['stage', 's1_preflight', 's1', 'fit_preflight', 'eval_preflight', 'sweep', 'dev', 'final_fit', 'test',
              'a3_fit_preflight', 'a3_eval_preflight', 'a3_sweep', 'a3_dev', 'a3_final_fit', 'a3_test']
    pre_dir = str(HERE / 'audit/pre_a4')
    spec = importlib.util.spec_from_file_location('make_jobs_pre_a4', HERE / 'audit/pre_a4/make_jobs.py')
    old = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(old)
    finally:
        while pre_dir in sys.path:
            sys.path.remove(pre_dir)
    old.HERE = HERE
    with tempfile.TemporaryDirectory() as tmp:
        s = make_jobs.render('a4_test', 'node08', 4, root=tmp)
        assert s['jobs'] == s['gpu_jobs'] == 16 and all(len(g['lanes']) * max(1, g['gpus_per_job']) <= 4 for g in s['plan'])
        got = set()
        for f in sorted((Path(tmp) / 'a4_test').glob('*.sbatch')):
            t = f.read_text(); lines = t.splitlines()
            r = re.search(r'fits/(4b_\S+)/export/model\.safetensors', t).group(1); p = int(re.search(r'--timing-pass (\d)', t).group(1))
            d = plan[r]['domain']; lim = int(re.search(r'--time=(\d+)', t).group(1)); got.add((r, p))
            assert f.name == f'a4test_{r[3:]}_p{p}.sbatch' and lim == limits[d]
            assert all(x in t for x in ('--nodelist=node08', '--account=priyesh.shukla', '--partition=u22', '--qos=high', '--gres=gpu:1',
                                        '--cpus-per-task=8', '--mem=64G', '--split test', '--method mapped', f'--domain {d}'))
            assert f'exec timeout --signal=TERM {lim * 60 - 60} ' in t
            assert ('--campaign a3' in t) == (plan[r]['campaign'] == 'a3') == r.endswith('_lr3e-3')
            g = [i for i, x in enumerate(lines) if 'common_l1.guard("a4_test_authorized")' in x]
            assert len(g) == 1 and lines[g[0]].startswith('/home/yashas.kotre/.venv/bin/python -B -c ') and g[0] == len(lines) - 2 and lines[-1].startswith('exec ')
        assert got == want, sorted(want ^ got)
        for name in ['submit_a4_test.sh', 'schedule_a4_test.json'] + [f'a4_test/{q.name}' for q in (Path(tmp) / 'a4_test').glob('*.sbatch')]:
            assert (Path(tmp) / name).read_bytes() == (HERE / 'jobs' / name).read_bytes(), f'jobs/{name} differs from a fresh render'
        assert {q.name for q in (HERE / 'jobs/a4_test').iterdir()} == {q.name for q in (Path(tmp) / 'a4_test').iterdir()}
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        for stage in stages:
            old.render(stage, 'node08', 4, root=a); make_jobs.render(stage, 'node08', 4, root=b)
        fa = {str(q.relative_to(a)): q.read_bytes() for q in Path(a).rglob('*') if q.is_file()}
        fb = {str(q.relative_to(b)): q.read_bytes() for q in Path(b).rglob('*') if q.is_file()}
        assert fa == fb, sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
        assert not any('guard' in v.decode() for v in fb.values())
    jobs_before = _sums('jobs_SHA256SUMS')
    changed = [p for p, h in jobs_before.items() if not (HERE / p).exists() or sha(HERE / p) != h]
    assert not changed, changed
    new = sorted(str(q.relative_to(HERE)) for q in (HERE / 'jobs').rglob('*') if q.is_file() and str(q.relative_to(HERE)) not in jobs_before)
    assert all(x.startswith('jobs/a4_test/') or x in ('jobs/submit_a4_test.sh', 'jobs/schedule_a4_test.json') for x in new), new
    return dict(jobs=s['jobs'], gpu_h=s['estimated_gpu_hours'], limit_gpu_h=s['time_limit_envelope_gpu_hours'], wall_h=s['estimated_wall_hours'],
                existing_stages_identical=len(stages), new_jobs_files=len(new))


@test
def t17_a4_aggregate_helpers():
    sys.path.insert(0, str(X))
    import importlib.util
    spec = importlib.util.spec_from_file_location('l1_aggregate', HERE / 'aggregate.py')
    agg = importlib.util.module_from_spec(spec); spec.loader.exec_module(agg)
    plan = read(HERE / 'validation/a4_test_plan.json')
    orig = next(r for r, v in plan.items() if v['campaign'] == 'original'); a3 = next(r for r, v in plan.items() if v['campaign'] == 'a3')
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)
        assert agg.a4_keys(src, orig) == [] and agg.a4_keys(src, a3, 'a3') == []
        k1, k2 = plan[orig]['keys']
        write(src / 'evaluations' / k2 / 'part0.json', dict(complete=True))
        write(src / 'evaluations' / k1 / 'part0.json', dict(complete=False))
        assert agg.a4_keys(src, orig) == [k2] and agg.a4_keys(src, orig, 'a3') == [] and agg.a4_keys(src, a3) == []
        write(src / 'evaluations' / k1 / 'part0.json', dict(complete=True))
        assert agg.a4_keys(src, orig) == [k1, k2]
        assert agg.a4_keys(src, '4b_math_subset43_maps_full_lr1e-4') == []
        d, lr = plan[orig]['domain'], plan[orig]['lr']
        res = {'fusion_delta': dict(kind='fusion_delta', targets={d: dict(lr=lr)})}
        note = agg.a4_note(src, res)
        assert len(note) == 2 and 'Amendment A4' in note[1]
        assert agg.a4_note(src, {'maps_full': dict(kind='maps_full', targets={d: dict(lr='1e-4')})}) == []
    with tempfile.TemporaryDirectory() as tmp:
        assert agg.a4_note(Path(tmp), res) == []
    return dict(checked=[orig, a3])


def _sums5(name):
    out = {}
    for line in (HERE / 'audit/pre_a5' / name).read_text().splitlines():
        h, path = line.split(None, 1); out[path.strip()] = h
    return out


@test
def t18_a5_wrapper():
    for k in ('common', 'model', 'evaluate'):
        sys.modules.pop(k, None)
    import l1_eval
    sys.path.insert(0, str(X))
    os.environ.pop('SLURM_JOB_ID', None)
    argv = ['x', '--split', 'test', '--campaign', 'a5', '--domain', 'kicad']
    assert l1_eval._pop_campaign(argv) == 'a5' and argv == ['x', '--split', 'test', '--domain', 'kicad']
    assert l1_eval._pop_campaign(['x', '--campaign', 'a3']) == 'a3'
    _raises(lambda: l1_eval._pop_campaign(['x', '--campaign', 'a4']), SystemExit, 'unknown campaign')
    a = SimpleNamespace(pair=None, size='4b', domain='kicad', task=None, method='native', temperature=0.)
    pol = read(HERE / 'execution_policy.json')
    try:
        l1_eval.CAMPAIGN, l1_eval.SPLIT = None, 'test'; base = l1_eval.resolve_case(a)
        l1_eval.CAMPAIGN = 'a5'; c5 = l1_eval.resolve_case(a)
        l1_eval.CAMPAIGN = 'a3'; c3 = l1_eval.resolve_case(a)
        assert _diff(c5, base) == ['l1_campaign'] and c5['l1_campaign'] == 'a5' and c3['l1_campaign'] == 'a3'
        l1_eval.CAMPAIGN = 'a5'
        _raises(lambda: l1_eval.execution_guard(preflight=True), RuntimeError, 'a5_eval_preflight_authorized')
        l1_eval.SPLIT = 'dev'
        _raises(lambda: l1_eval.execution_guard(preflight=False), RuntimeError, 'a5_eval_dev_authorized')
        l1_eval.SPLIT = 'test'
        _raises(lambda: l1_eval.execution_guard(preflight=False), RuntimeError,
                'a5_eval_test_authorized' if not pol.get('a5_eval_test_authorized') else 'Slurm')
    finally:
        l1_eval.CAMPAIGN, l1_eval.SPLIT = None, None
    old = (HERE / 'audit/pre_a5/l1_eval.py').read_text().splitlines(); new = (HERE / 'l1_eval.py').read_text().splitlines()
    changed = [x for x in new if x not in old]; removed = [x for x in old if x not in new]
    assert removed == ["    if campaign != 'a3':"] and len(changed) == 3 and "    if campaign not in ('a3', 'a5'):" in changed[2], (removed, changed)
    assert sha(HERE / 'audit/pre_a5/l1_eval.py') == read(HERE / 'validation/eval_templates_a3.json')['kicad/test/mapped']['code']['l1/l1_eval.py']
    bad = [q for q, h in _sums5('SHA256SUMS').items() if sha(HERE / 'audit/pre_a5' / q) != h]
    assert not bad, bad
    return dict(a5_flag=pol.get('a5_eval_test_authorized'))


@test
def t19_a5_releases():
    import glob
    import audit_evals
    import verify_contracts
    from common_l1 import digest
    flat = verify_contracts.flat
    if not (HERE / 'validation/a5_test_plan.json').exists():
        return dict(skipped='a5_test_plan.json not staged yet')
    before = _sums5('validation_SHA256SUMS')
    changed = [q for q, h in before.items() if not (HERE / q).exists() or sha(HERE / q) != h]
    assert not changed, f'pre-A5 validation files changed: {changed}'
    plan = read(HERE / 'validation/a5_test_plan.json')
    keys = [k for v in plan.values() for k in v['keys']]
    now = {str(q.relative_to(HERE)) for q in (HERE / 'validation').iterdir() if q.is_file()}
    assert now - set(before) == {f'validation/eval_{k}_release.json' for k in keys} | {'validation/a5_test_plan.json'}, sorted(now - set(before))
    old = audit_evals.existing_keys() | {k for v in read(HERE / 'validation/a4_test_plan.json').values() for k in v['keys']}
    assert len(keys) == len(set(keys)) == 45 and not set(keys) & old
    assert [v['name'] for v in plan.values()] == [e['name'] for e in audit_evals.a5_sources()]
    refs = {}
    for f in glob.glob(str(X / 'evaluations/*/part0.json')):
        j = json.loads(Path(f).read_text()); cc = j['contract']; d = verify_contracts.ADAPTER.get(cc['case'].get('adapter') or '')
        if d and cc['temperature'] == 0 and not j.get('preflight'):
            refs.setdefault((d, cc['method']), cc)
    wrapper = sha(HERE / 'l1_eval.py')
    for name, v in plan.items():
        pname, tname = audit_evals.A4_SOURCES[v['campaign']]
        assert read(HERE / 'validation' / pname)[v['entry']]['keys'][0] == v['pass0_key']
        c0 = json.loads(json.dumps(read(HERE / 'validation' / tname)[f"{v['domain']}/test/{v['method']}"])); c0['timing_pass'] = 0
        if v['method'] == 'mapped':
            c0['checkpoint_sha'] = v['export_sha256']
        assert digest(c0) == v['pass0_key'], name
        assert v['passes'] == [0, 1, 2] and v['wrapper_sha']['a5'] == wrapper
        for p, k in zip(v['passes'], v['keys']):
            c = audit_evals.a5_expected(c0, p, wrapper)
            assert digest(c) == k and c['case']['l1_campaign'] == 'a5', (name, p)
            assert _diff(flat(c), flat(c0)) == ['case.l1_campaign', 'code.l1/l1_eval.py'] + (['timing_pass'] if p else []), (name, p)
            rel = read(HERE / 'validation' / f'eval_{k}_release.json')
            assert rel['passed'] and rel['manual_audit'] and rel['contract'] == k and rel['review'].startswith('L1 A5 ')
            allowed = {'checkpoint_sha', 'timing_pass', 'case.l1_campaign'}
            bad = [x for x in _diff(flat(c), flat(refs[(v['domain'], v['method'])])) if x not in allowed and not (x.startswith('code.l1/') or x[5:] in verify_contracts.AUX)]
            assert not bad, (name, bad)
    return dict(a5_releases=len(keys), sources=len(plan), pre_a5_validation_files_unchanged=len(before))


@test
def t20_a5_jobs():
    import importlib.util
    import make_jobs
    if not (HERE / 'validation/a5_test_plan.json').exists():
        return dict(skipped='a5_test_plan.json not staged yet')
    plan = read(HERE / 'validation/a5_test_plan.json')
    stages = ['stage', 's1_preflight', 's1', 'fit_preflight', 'eval_preflight', 'sweep', 'dev', 'final_fit', 'test',
              'a3_fit_preflight', 'a3_eval_preflight', 'a3_sweep', 'a3_dev', 'a3_final_fit', 'a3_test', 'a4_test']
    pre_dir = str(HERE / 'audit/pre_a5')
    spec = importlib.util.spec_from_file_location('make_jobs_pre_a5', HERE / 'audit/pre_a5/make_jobs.py')
    old = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(old)
    finally:
        while pre_dir in sys.path:
            sys.path.remove(pre_dir)
    old.HERE = HERE
    order = ['native', 'maps_full_s43', 'maps_full_s44', 'fusion_delta_s43', 'fusion_delta_s44']
    with tempfile.TemporaryDirectory() as tmp:
        s = make_jobs.render_a5('node08', root=tmp)
        assert s['jobs'] == 3 and s['evaluations'] == 45 and s['max_concurrent_gpus'] == 2
        for d in DOMAINS:
            t = (Path(tmp) / f'a5_test/a5test_{d}.sbatch').read_text(); lines = t.splitlines()
            assert all(x in t for x in ('--nodelist=node08', '--account=priyesh.shukla', '--partition=u22', '--qos=high', '--gres=gpu:1',
                                        '--cpus-per-task=8', '--mem=64G', f'--time={make_jobs.A5_LIMIT[d]}', 'gpu start', 'tgpu start',
                                        'gpu end', 'tgpu end', 'clocks.max.sm', 'CUDA_VISIBLE_DEVICES')), d
            runs = [x for x in lines if x.startswith('run p')]
            assert [x.split()[1] for x in runs] == [f'p{p}_{o}' for p in (0, 1, 2) for o in order], d
            for x in runs:
                p = int(x.split()[1][1]); tag = x.split()[1][3:]
                assert f'--domain {d}' in x and '--split test' in x and x.endswith('--campaign a5') and f'--timing-pass {p}' in x
                if tag == 'native':
                    assert '--method native' in x and '--checkpoint' not in x
                else:
                    k, sub = tag.rsplit('_s', 1)
                    v = plan[f"4b_{d}_subset{sub}_{k}_lr{read(HERE / 'selection_a3.json')['chosen_extended'][k][d]}"]
                    assert f"fits/{v['name']}/export/model.safetensors" in x and '--method mapped' in x
        for name in ['submit_a5_test.sh', 'schedule_a5_test.json'] + [f'a5_test/a5test_{d}.sbatch' for d in DOMAINS]:
            assert (Path(tmp) / name).read_bytes() == (HERE / 'jobs' / name).read_bytes(), f'jobs/{name} differs from a fresh render'
        sub = (Path(tmp) / 'submit_a5_test.sh').read_text()
        assert sub.count('sbatch --parsable') == 3 and sub.count('afterany') == 1
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        for stage in stages:
            old.render(stage, 'node08', 4, root=a); make_jobs.render(stage, 'node08', 4, root=b)
        fa = {str(q.relative_to(a)): q.read_bytes() for q in Path(a).rglob('*') if q.is_file()}
        fb = {str(q.relative_to(b)): q.read_bytes() for q in Path(b).rglob('*') if q.is_file()}
        assert fa == fb, sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
    jobs_before = _sums5('jobs_SHA256SUMS')
    changed = [q for q, h in jobs_before.items() if not (HERE / q).exists() or sha(HERE / q) != h]
    assert not changed, changed
    new = sorted(str(q.relative_to(HERE)) for q in (HERE / 'jobs').rglob('*') if q.is_file() and str(q.relative_to(HERE)) not in jobs_before)
    assert all(x.startswith('jobs/a5_test/') or x in ('jobs/submit_a5_test.sh', 'jobs/schedule_a5_test.json') for x in new), new
    return dict(jobs=s['jobs'], evaluations=s['evaluations'], gpu_h=s['estimated_gpu_hours'], limit_gpu_h=s['time_limit_envelope_gpu_hours'],
                existing_stages_identical=len(stages))


@test
def t21_a5_gpu_log_parser():
    import importlib.util
    sys.path.insert(0, str(X))
    spec = importlib.util.spec_from_file_location('l1_aggregate5', HERE / 'aggregate.py')
    agg = importlib.util.module_from_spec(spec); spec.loader.exec_module(agg)
    head = 'index, uuid, name, clocks.max.sm [MHz]'
    def block(mark, u):
        return [f'### {mark} 2026-11-09T21:00:00+05:30 job=1 host=node08 CUDA_VISIBLE_DEVICES=0 SLURM_JOB_GPUS=2', head,
                f'0, GPU-{u}, NVIDIA L40S, 2520 MHz', '# -i 0', head, f'0, GPU-{u}, NVIDIA L40S, 2520 MHz']
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp); (src / 'a5_gpu').mkdir()
        good = block('start', 'aaaa') + ['### torch start 2026', 'TORCH_DEVICE 1 NVIDIA L40S uuid aaaa'] + block('before p0_native', 'aaaa') \
            + ['### done p0_native 2026 rc=0'] + block('end', 'aaaa') + ['### torch end 2026', 'TORCH_DEVICE 1 NVIDIA L40S uuid aaaa', '### A5 job finished FAILED=0']
        (src / 'a5_gpu/a5test_math_101.log').write_text('\n'.join(good) + '\n')
        bad = block('start', 'aaaa') + ['### torch start 2026', 'TORCH_DEVICE 1 NVIDIA L40S uuid aaaa'] + block('before p0_native', 'bbbb') + block('end', 'aaaa')
        (src / 'a5_gpu/a5test_kicad_102.log').write_text('\n'.join(bad) + '\n')
        g = agg.a5_gpu_logs(src)
        assert g['101']['same_gpu'] and g['101']['uuid'] == 'aaaa' and g['101']['rcs'] == {'p0_native': 0} and g['101']['finished'] == '0'
        assert not g['102']['same_gpu'] and g['102']['uuid'] is None
        assert [m for m, _ in g['101']['marks']] == ['start', 'before p0_native', 'end']
    return dict(parsed=sorted(g))


if __name__ == '__main__':
    ok = all(r['passed'] for r in RESULTS)
    write(HERE / 'audit/cpu_tests_a5.json', dict(passed=ok, results=RESULTS))
    print('ALL CPU TESTS PASSED' if ok else 'CPU TESTS FAILED')
    sys.exit(0 if ok else 1)
