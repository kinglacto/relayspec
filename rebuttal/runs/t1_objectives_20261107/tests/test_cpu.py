#!/usr/bin/env python3
"""CPU self-tests (local; no GPU, no Turing). Temporary trees live in tests/_tmp_* inside this package and are removed.
Never writes bytecode into the reused source trees.

  1 policy      every execution_policy.json flag is false; flags = STAGES + OPTIONAL
  2 pins        every reused file matches its pin; prepare_package.py --check; required_files.sha256 verifies from ROOT
  3 eq5         the real interfaces.Reconstruction: 'both' is bit-identical (loss, gradient) to the original forward;
                'per_stream' / 'fused' equal independent references (loss, gradient); logs record both terms
  4 gradnorm    the recording clip_grad_norm_ returns the original value and clips identically
  5 hybrid      Hybrid = reconstruction + lambda * token loss exactly (value and gradient), shared Interface enforced
  6 wrappers    fit_phase2.setup() for EVERY T1 arm (subprocess each, guard bypassed in-test only): loops loaded from
                their original paths, rebinding exactly as documented, the cell the unchanged loop will build equals
                audit_fit.expected_cell, paper-cell arms equal the paper's own fit records, argv; release gate refuses
  7 eval        t1o_eval translation and refusals; dev resolve_case; audit_eval key derivation changes only the
                documented fields (checked against a real paper T1 contract)
  8 bundle      simulated build_code_bundle.py members with the README TREES additions: required files present, the
                builder's own IMPORT_CHECK passes, every wrapper's setup works inside the extracted tree; without the
                additions the phase2 loops cannot load (proves they are needed)
  9 jobs        make_jobs.py renders; bash -n on every script; <= 4 GPUs per lane plan; limits >= expected
 10 s2 audit    audit_s2 (preflight) + release.py s2_preflight on 8 synthetic records built from the REAL first 8 saved
                trajectories (tests/fixtures), with the paper's half-capture record as reference; a tampered record fails
 11 fit audit   audit_fit on a synthetic preflight run of a paper cell (summary/export/interface/instrumentation as the
                loop writes them); a tampered recipe fails
 12 results     select_lambda (dry run) + aggregate on synthetic evaluations rebuilt from the paper's own canonical T1 runs
Usage: tests/test_cpu.py [--skip-bundle]
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
TESTS = Path(__file__).resolve().parent
PKG = TESTS.parent
ROOT = PKG.parents[2]
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402

ENV = {k: v for k, v in os.environ.items() if not k.startswith('SLURM')}
ENV['PYTHONDONTWRITEBYTECODE'] = '1'
RESULTS = []
TREES_ADDITIONS = [('experiments/dflash_phase2_20260913/t1_sweep', 1, {'.py'}),
                   ('experiments/dflash_phase2_20260913/setup', 1, {'.json'}),
                   ('experiments/dflash_phase2_20260913/worker_bootstrap', 1, {'.py'}),
                   ('experiments/dflash_mse25_20260914', 1, {'.json'})]


def check(name, cond, detail=''):
    RESULTS.append((name, bool(cond), detail))
    print(('PASS ' if cond else 'FAIL ') + name + (f'  [{detail}]' if detail and not cond else ''), flush=True)
    return bool(cond)


def run(args, cwd=PKG, env=None, timeout=1800):
    return subprocess.run(args, cwd=cwd, env=env or ENV, capture_output=True, text=True, timeout=timeout)


def snippet(code, cwd=PKG, env=None, timeout=900):
    return run([sys.executable, '-c', code], cwd=cwd, env=env, timeout=timeout)


# ---------------------------------------------------------------------------------------------------------------
def t1_policy():
    p = T.read(PKG / 'execution_policy.json')
    flags = {k: v for k, v in p.items() if isinstance(v, bool)}
    check('1 policy: every flag false', flags and not any(flags.values()), flags)
    check('1 policy: flag set = STAGES + OPTIONAL', set(flags) == set(T.STAGES + T.OPTIONAL), sorted(flags))


def t2_pins():
    try:
        T.verify_pins()
        ok = True
    except RuntimeError as error:
        ok = str(error)
    check('2 pins: all reused files match', ok is True, ok)
    r = run([sys.executable, 'prepare_package.py', '--check'])
    check('2 pins: prepare_package.py --check', r.returncode == 0 and 'CHECK_OK' in r.stdout, r.stdout[-400:] + r.stderr[-400:])
    r = run(['sha256sum', '--quiet', '-c', f'{T.REL}/required_files.sha256'], cwd=ROOT)
    check('2 pins: required_files.sha256 verifies from the repository root', r.returncode == 0, r.stdout[-300:])
    ref = T.read(PKG / 'reference/paper_reference.json')
    check('2 pins: paper Table 22 rows reproduced from the local records', all(ref['table22_records_reproduce'].values()))


# ---------------------------------------------------------------------------------------------------------------
EQ5_CODE = r'''
import sys, json, torch
sys.path.insert(0, %(old)r); sys.path.insert(0, %(pkg)r)
import interfaces, t1o_losses as L
torch.manual_seed(0)
ds, dt = 8, 12
fusion = torch.randn(ds, 5 * ds)
gain = torch.rand(ds) + .5
def make():
    i = interfaces.Interface(fusion, dt, 'fivew'); r = interfaces.Reconstruction(i, gain, 1e-6); return r
x = torch.randn(3, 7, 5 * dt); y = torch.randn(3, 7, 5 * ds); m = torch.ones(3, 7); m[1, 5:] = 0; m[2, 2:] = 0
orig = interfaces.Reconstruction.forward
def grads(r, fn):
    r.interface.W.grad = None; loss = fn(r); loss.backward(); return loss.detach().clone(), r.interface.W.grad.clone()
def reference(r, which):
    ds_ = r.interface.ds; z = r.interface.map_features(x)
    layer = interfaces.relative_mse(z.reshape(*z.shape[:-1], 5, ds_), y.reshape(*y.shape[:-1], 5, ds_)).mean(-1)
    ctx = interfaces.relative_mse(r.norm(torch.nn.functional.linear(z, r.interface.fusion)), r.norm(torch.nn.functional.linear(y, r.interface.fusion)))
    t = layer if which == 'per_stream' else ctx
    return ((t * m).sum(-1) / m.sum(-1).clamp_min(1)).mean()
out = {}
r0 = make(); l0, g0 = grads(r0, lambda r: orig(r, x, y, m))
L.install_eq5('both'); r1 = make(); l1, g1 = grads(r1, lambda r: r(x, y, m))
out['both_bitwise'] = bool(torch.equal(l0, l1) and torch.equal(g0, g1))
out['both_logged'] = L.EQ5_LOG.as_dict()['count'] == 1
lg = L.EQ5_LOG.values[-1]; out['both_terms_sum'] = abs(sum(lg) - float(l1)) < 1e-5
for mode in ('per_stream', 'fused'):
    L.install_eq5(mode); r = make(); lv, gv = grads(r, lambda r: r(x, y, m))
    rr = make(); lr, gr = grads(rr, lambda r: reference(r, mode))
    out[mode] = bool(torch.allclose(lv, lr, rtol=0, atol=1e-6) and torch.allclose(gv, gr, rtol=1e-5, atol=1e-7))
    logged = L.EQ5_LOG.values[-1]
    out[mode + '_logged'] = abs(logged[0 if mode == 'per_stream' else 1] - float(lv)) < 1e-5
interfaces.Reconstruction.forward = orig
# gradnorm wrapper
L.install_gradnorm()
a = torch.nn.Parameter(torch.randn(50) * 10); b = torch.nn.Parameter(a.detach().clone())
a.grad = torch.randn(50) * 5; b.grad = a.grad.clone()
n1 = L.GRAD_LOG.as_dict()['count']; na = torch.nn.utils.clip_grad_norm_([a], 1.); nb = torch.nn.utils.clip_grad_norm_.__wrapped__([b], 1.)
out['gradnorm_same'] = bool(torch.equal(na, nb) and torch.equal(a.grad, b.grad)) and L.GRAD_LOG.as_dict()['count'] == n1 + 1
# hybrid
class Draft(torch.nn.Module):
    def __init__(s, fc): super().__init__(); s.fc = fc
class Token(torch.nn.Module):
    def __init__(s, fc): super().__init__(); s.draft_model = Draft(fc)
    def forward(s, ids, h, mask, collect_detailed_metrics=False):
        return (s.draft_model.fc.W.pow(2).mean() * ids.float().mean() + h.mean()), torch.tensor(.5), {}
interfaces.Reconstruction.forward = orig
iface = interfaces.Interface(fusion, dt, 'fivew'); rec = interfaces.Reconstruction(iface, torch.rand(ds) + .5, 1e-6)
tok = Token(iface); hyb = L.Hybrid(tok, rec, 0.1)
ids = torch.arange(6.).reshape(2, 3); h = torch.randn(2, 3, 4); lm = torch.ones(2, 3)
iface.W.grad = None; tot, _, _ = hyb(ids, h, lm, x, y, m); tot.backward(); gh = iface.W.grad.clone()
iface.W.grad = None; ra = rec(x, y, m); ta, _, _ = tok(ids, h, lm); (ra + 0.1 * ta).backward(); gs = iface.W.grad.clone()
out['hybrid_value'] = bool(torch.equal(tot.detach(), (ra + 0.1 * ta).detach()))
out['hybrid_grad'] = bool(torch.equal(gh, gs))
out['hybrid_logged'] = L.HYBRID_LOG.as_dict()['count'] == 1
other = interfaces.Interface(fusion, dt, 'fivew')
try:
    L.Hybrid(Token(other), rec, 1.0); out['hybrid_shared_enforced'] = False
except RuntimeError:
    out['hybrid_shared_enforced'] = True
print('JSON', json.dumps(out))
'''


def t3_losses():
    r = snippet(EQ5_CODE % dict(old=str(T.OLD), pkg=str(PKG)))
    line = next((l for l in r.stdout.splitlines() if l.startswith('JSON ')), None)
    if not check('3-5 losses: snippet ran', line, r.stderr[-1500:]):
        return
    out = json.loads(line[5:])
    check("3 eq5: 'both' is bit-identical to the original forward (loss and gradient)", out['both_bitwise'])
    check("3 eq5: 'both' logs the two terms (sum = loss)", out['both_logged'] and out['both_terms_sum'])
    check("3 eq5: 'per_stream' equals the reference (loss, gradient) and logs", out['per_stream'] and out['per_stream_logged'])
    check("3 eq5: 'fused' equals the reference (loss, gradient) and logs", out['fused'] and out['fused_logged'])
    check('4 gradnorm: recorded value = original, clipping identical', out['gradnorm_same'])
    check('5 hybrid: value = rec + lambda * token loss exactly', out['hybrid_value'])
    check('5 hybrid: gradient = sum of the two gradients exactly', out['hybrid_grad'] and out['hybrid_logged'])
    check('5 hybrid: refuses losses on different Interfaces', out['hybrid_shared_enforced'])


# ---------------------------------------------------------------------------------------------------------------
SETUP_CODE = r'''
import sys, json, copy
from pathlib import Path
sys.path.insert(0, %(pkg)r)
import common_t1o as T
T.guard = lambda *a, **k: None                       # in-test only: no policy flag / Slurm allocation here
import fit_phase2 as F
arm = %(arm)r
train, original, argv, rebinds = F.setup(arm, True)
a = T.ARMS[arm]
out = dict(arm=arm, original=str(original), argv=argv[1:], R=str(train.R), rebinds=rebinds)
out['original_sha_ok'] = T.sha(original) == T.PINS[str(Path(original).relative_to(T.ROOT))]
out['file'] = train.__file__
# emulate exactly the loop lines that build `f` (mse25/train.py lines 24-26; t1_sweep/train.py lines 22)
c = train.config(str(T.CONFIG))
if a['trainer'] == 'mse25':
    f = dict(next(x for x in train.read(train.HERE / 'manifest.json')['fits'] if x['id'] == a['cell']))
    f['loss'] = 'mse'; f['recipe'] = dict(f['recipe']); f['recipe'].update(anchors=None, sampling_fraction=.25, segment='prompt_response')
    out['here'] = str(train.HERE); out['half'] = str(sys.modules['cache_view'].HALF)
    out['sampling_manifest_original'] = train.read(train.HERE / 'manifest.json') == T.read(T.MSE25 / 'manifest.json')
else:
    f = next(x for x in train.read(train.R / 'setup/manifest.json')['fits'] if x['id'] == 'T1_fivew_' + a['loss'] + '_n4096_a32')
    f = dict(f); f['recipe'] = dict(f['recipe']); f['id'] = a['cell']
    f['recipe'].update(epochs=a['epochs'], examples=a['examples'], lr=float(F.lr_text(a['lr'])), anchors=a['anchors'])
    out['setup_manifest_redirect'] = train.read(train.R / 'setup/manifest.json')['fits'][0]['id'] == T.read(T.OLD / 'setup/manifest.json')['fits'][0]['id']
import audit_fit
out['cell_equals_expected'] = f == audit_fit.expected_cell(arm, True)
ref = T.read(T.PKG / 'reference/paper_reference.json')['fits']
out['paper_cell_identical'] = (f == ref[a['cell']]['cell']) if a.get('paper_cell') and a['cell'] in ref else None
out['cache'] = getattr(train.Cache, '__name__', None)
out['load_training'] = getattr(train.load_training, '__qualname__', None)
import interfaces
out['eq5'] = interfaces.Reconstruction.forward.__qualname__
try:
    train.release(c, 'train'); out['release_refuses'] = False
except RuntimeError:
    out['release_refuses'] = True
print('JSON', json.dumps(out))
'''


def t6_wrappers(root=PKG, label='6 wrappers'):
    results = {}
    for arm, a in T.ARMS.items():
        if a['trainer'] == 'fit_cross':
            continue
        r = snippet(SETUP_CODE % dict(pkg=str(root), arm=arm), cwd=root)
        line = next((l for l in r.stdout.splitlines() if l.startswith('JSON ')), None)
        if not check(f'{label}: setup({arm}) runs', line, r.stderr[-1200:]):
            continue
        out = json.loads(line[5:])
        results[arm] = out
        ok = out['R'] == str(root) and out['original_sha_ok'] and out['cell_equals_expected'] and out['release_refuses']
        ok &= out['paper_cell_identical'] in (None, True)
        ok &= out['eq5'].endswith(f"[t1o_eq5={a['eq5']}]") if a.get('eq5') else 'Reconstruction.forward' == out['eq5']
        if a['trainer'] == 'mse25':
            ok &= out['here'] == str(root / 'mse25_view') and out['half'] == str(root / 's2/half/cache/prompt_response/T1')
            ok &= out['sampling_manifest_original'] == bool(a.get('paper_cell'))
            ok &= out['argv'] == ['--config', str(Path(root).parents[2] / 'experiments/dflash_phase2_20260913/configs/T1.json'),
                                  '--cell', a['cell'], '--loss', 'mse', '--segment', 'prompt_response', '--preflight']
        else:
            ok &= out['setup_manifest_redirect'] and '--mse-cache' in out['argv'] and out['argv'][out['argv'].index('--lr') + 1] in ('0.001', '0.0001')
        if a['trainer'] == 'hybrid':
            ok &= out['cache'] == 'HybridCache' and 'load_training' in out['load_training']
        check(f"{label}: {arm} rebinding/cell/argv as documented{' (= paper cell)' if out['paper_cell_identical'] else ''}", ok,
              json.dumps(out)[:600])
    return results


# ---------------------------------------------------------------------------------------------------------------
EVAL_CODE = r'''
import sys, json, copy
sys.path.insert(0, %(pkg)r)
import common_t1o as T
import t1o_eval as E
out = {}
def tr(args):
    try:
        return E.translate(args)
    except SystemExit as e:
        return 'REFUSED'
out['native'] = tr(['--arm', 'native', '--task', 'code', '--timing-pass', '2'])
out['e6'] = tr(['--arm', 'e6_both', '--task', 'math', '--timing-pass', '0', '--preflight'])
out['e10_pass1'] = tr(['--arm', 'e10_auf_lr1e-3', '--task', 'math', '--timing-pass', '1'])
out['e6_pass1_optional'] = (tr(['--arm', 'e6_fused', '--task', 'chat', '--timing-pass', '1']), E.COHORT.get('optional'))
out['dev_non_e5'] = tr(['--arm', 'e6_both', '--task', 'math', '--timing-pass', '0', '--cohort', 'dev'])
out['dev_e5'] = tr(['--arm', 'e5_hybrid_l1', '--task', 'gsm', '--timing-pass', '0', '--cohort', 'dev'])
class A: pass
a = A(); a.pair = 'T1'; a.task = 'gsm'; a.method = 'mapped'; a.size = '4b'; a.domain = None
out['dev_case'] = E.resolve_case(a)
out['e5_conf_no_selection'] = tr(['--arm', 'e5_hybrid_l1', '--task', 'gsm', '--timing-pass', '0'])
out['t4'] = tr(['--arm', 't4e6_fused', '--task', 'chat', '--timing-pass', '0'])
out['t4_optional'] = E.COHORT.get('optional')
out['hooks'] = [E.canonical.HERE == T.PKG, E.canonical.execution_guard is E.execution_guard, E.canonical.resolve_case is E.resolve_case]
import audit_eval
ref = T.read(T.PKG / 'reference/paper_t1_eval_contracts.json')
c = ref['gsm']['mapped']['contract']
cell = dict(arm='e5_hybrid_l1', task='gsm', pair='T1', method='mapped')
keys = audit_eval.release_keys(cell, c, False)
out['pass0_key_is_contract_key'] = keys[0][2] == T.digest(c) == ref['gsm']['mapped']['key']
dev = copy.deepcopy(c); dev['case'] = dict(c['case'], eval=T.DEV_FILES['gsm'], cohort=T.DEV_MARKER); dev['eval_sha'] = T.sha(T.ROOT / T.DEV_FILES['gsm'])
out['dev_key'] = keys[-1][2] == T.digest(dev) and keys[-1][0] == 'dev'
out['dev_fields'] = T.field_diff(dev, c)
out['native_passes'] = [k[1] for k in audit_eval.release_keys(dict(arm='native', task='gsm', pair='T1', method='native'), ref['gsm']['native']['contract'], False)]
out['e6_extra'] = [k[1] for k in audit_eval.release_keys(dict(arm='e6_both', task='gsm', pair='T1', method='mapped'), c, True)]
out['expected_case_equals_paper'] = audit_eval.expected_case(dict(arm='e6_both', task='code', pair='T1', method='mapped')) == ref['code']['mapped']['contract']['case']
out['expected_native_case_equals_paper'] = audit_eval.expected_case(dict(arm='native', task='chat', pair='T1', method='native')) == ref['chat']['native']['contract']['case']
print('JSON', json.dumps(out, default=str))
'''


def t7_eval():
    r = snippet(EVAL_CODE % dict(pkg=str(PKG)))
    line = next((l for l in r.stdout.splitlines() if l.startswith('JSON ')), None)
    if not check('7 eval: snippet ran', line, r.stderr[-1500:]):
        return
    o = json.loads(line[5:])
    check('7 eval: native -> canonical args', o['native'] == ['evaluate.py', '--pair', 'T1', '--task', 'code', '--method', 'native',
                                                              '--temperature', '0', '--timing-pass', '2'], o['native'])
    check('7 eval: mapped arm -> its export + preflight', o['e6'][:7] == ['evaluate.py', '--pair', 'T1', '--task', 'math', '--method', 'mapped']
          and o['e6'][7:9] == ['--checkpoint', T.export_rel('e6_both')] and o['e6'][-1] == '--preflight', o['e6'])
    check('7 eval: refusals (non-E6 pass 1, dev for non-E5, E5 confirmation before selection)',
          o['e10_pass1'] == 'REFUSED' and o['dev_non_e5'] == 'REFUSED' and o['e5_conf_no_selection'] == 'REFUSED')
    check('7 eval: E6 extra passes need the optional flag', o['e6_pass1_optional'][1] == 'optional_e6_extra_passes_authorized')
    check('7 eval: dev = evaluator sharding 0/4 on the development file', o['dev_e5'][-4:] == ['--worker', '0', '--workers', '4']
          and o['dev_case']['eval'] == T.DEV_FILES['gsm'] and o['dev_case']['cohort'] == T.DEV_MARKER)
    check('7 eval: T4 arms use --pair T4 and the optional flag', o['t4'][2] == 'T4' and o['t4_optional'] == 'optional_t4_e6_authorized')
    check('7 eval: wrapper rebinding', all(o['hooks']))
    check('7 eval: pass-0 release key = the paper contract key formula', o['pass0_key_is_contract_key'])
    check('7 eval: dev key changes only case.eval, case.cohort, eval_sha', o['dev_key'] and set(o['dev_fields']) == {'case.eval', 'case.cohort', 'eval_sha'},
          o['dev_fields'])
    check('7 eval: release passes (native 0/1/2; E6 extra 0/1/2)', o['native_passes'] == [0, 1, 2] and o['e6_extra'] == [0, 1, 2])
    check('7 eval: expected canonical cases equal the paper T1 contracts', o['expected_case_equals_paper'] and o['expected_native_case_equals_paper'])


# ---------------------------------------------------------------------------------------------------------------
def load_builder():
    spec = __import__('importlib.util').util.spec_from_file_location('bundle_builder', ROOT / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py')
    m = __import__('importlib.util').util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def extract_tree(builder, dest, additions):
    saved = list(builder.TREES)
    try:
        builder.TREES = saved + [t for t in additions if t not in saved]
        files = builder.members([T.REL])
    finally:
        builder.TREES = saved
    for m in files:
        target = dest / m
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / m, target)
    return files


def t8_bundle():
    builder = load_builder()
    needed = set(T.PINS) | {f'{T.REL}/{p.name}' for p in PKG.glob('*.py')} | {f'{T.REL}/required_files.sha256',
                                                                              f'{T.REL}/reference/paper_reference.json'}
    with tempfile.TemporaryDirectory(dir=TESTS, prefix='_tmp_bundle_') as tmp:
        tmp = Path(tmp)
        files = set(extract_tree(builder, tmp / 'with', TREES_ADDITIONS))
        missing = sorted(needed - files)
        check('8 bundle: every pinned file and package file is a member (with the TREES additions)', not missing, missing[:8])
        without = set(builder.members([T.REL]))
        lacking = sorted(needed - without)
        check('8 bundle: the TREES additions are necessary (members missing without them)', lacking, lacking)
        r = run([sys.executable, '-c', builder.IMPORT_CHECK, T.REL], cwd=tmp / 'with')
        check("8 bundle: the builder's own IMPORT_CHECK passes (incl. t1o_eval.py)", 'IMPORT_CHECK_OK' in r.stdout, r.stderr[-800:])
        r = run(['sha256sum', '--quiet', '-c', f'{T.REL}/required_files.sha256'], cwd=tmp / 'with')
        check('8 bundle: required_files.sha256 verifies inside the bundle tree', r.returncode == 0, r.stdout[-300:])
        for arm in ('e6_perstream', 'e10_auf_lr1e-3', 'e5_hybrid_l0.1'):
            root = tmp / 'with' / T.REL
            r = snippet(SETUP_CODE % dict(pkg=str(root), arm=arm), cwd=root)
            check(f'8 bundle: fit_phase2.setup({arm}) works from the bundle tree alone', 'JSON ' in r.stdout, r.stderr[-600:])


# ---------------------------------------------------------------------------------------------------------------
def t9_jobs():
    r = run([sys.executable, 'make_jobs.py'])
    if not check('9 jobs: make_jobs.py renders', r.returncode == 0, r.stderr[-500:]):
        return
    plan = T.read(PKG / 'plan.json')
    bad = [t for t in plan if run(['bash', '-n', str(PKG / 'jobs' / f'{t}.sbatch')]).returncode]
    bad += [p.name for p in PKG.glob('submit_*.sh') if run(['bash', '-n', str(p)]).returncode]
    check('9 jobs: bash -n on every sbatch and submit script', not bad, bad[:5])
    texts = {t: (PKG / 'jobs' / f'{t}.sbatch').read_text() for t in plan}
    check('9 jobs: every job extracts this package bundle and checks required files under the lock',
          all(T.BUNDLE in s and 'flock' in s and 'required_files.sha256' in s for s in texts.values()))
    check('9 jobs: limits >= expected and CPU-only jobs use 2 CPUs / 15G without GPUs',
          all(j['minutes'] >= j['est'] for j in plan.values()) and all(
              ('--gres' not in texts[t] and '--cpus-per-task=2' in texts[t] and '--mem=15G' in texts[t]) for t, j in plan.items() if j['res'] == 'cpu'))
    sched = T.read(PKG / 'schedule.json')
    check('9 jobs: lanes keep <= 4 GPUs', sched['fit_lanes'] * 2 <= 4 and sched['eval_lanes'] <= 4)
    check('9 jobs: no job before its flag (every stage maps to a policy flag)',
          all(v['flag'] in T.STAGES + T.OPTIONAL for v in sched['stages'].values()))


# ---------------------------------------------------------------------------------------------------------------
def mirror(tmp):
    """tmp/<ROOT mirror>: symlinks to the real read-only trees, a COPY of this package."""
    for name in ('experiments', 'paper', 'ICLR_v2', 'model_staging'):
        (tmp / name).symlink_to(ROOT / name)
    dest = tmp / T.REL
    shutil.copytree(PKG, dest, ignore=shutil.ignore_patterns('_tmp_*', '__pycache__', 'jobs'))
    return dest


S2_CODE = r'''
import sys, json, random, torch
from pathlib import Path
sys.path.insert(0, %(pkg)r)
import common_t1o as T
T.COHORT = %(cohort)r            # in-test only: byte-identical local copy of the shared-home cohort (same sha256)
T.LOGS = %(logs)r
assert T.sha(T.COHORT) == T.COHORT_SHA256
sys.path.insert(0, str(T.OLD))
import importlib.util
def mod(p, n):
    s = importlib.util.spec_from_file_location(n, str(p)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
import common as p2common, data
half = mod(T.MSE50 / 'sampling.py', 'h')
rows = T.read(T.COHORT)['rows'][:8]
g = torch.Generator().manual_seed(0)
for d in (T.DENSE_PF, T.HALF_PF): d.mkdir(parents=True, exist_ok=True)
for r in rows:
    saved = json.load(open(Path(%(tokens)r) / Path(r['tokens_file']).name))
    ids, pl = saved['full_ids'], saved['prompt_length']
    pos = data.positions(ids, pl)
    t = torch.randn(len(ids), 20480, generator=g).bfloat16()
    rec = dict(id=r['id'], full_ids=ids, prompt_length=pl, positions=pos, target_context=t, native_context=t, paired_target=t[pos].clone(),
               paired_source=torch.randn(len(pos), 12800, generator=g).bfloat16(), token_hash=r['token_hash'], contract_sha256=T.CONFIG_REVISION,
               backend='transformers_sdpa', hidden_state_offset=1)
    torch.save(rec, T.DENSE_PF / (T.p2digest(r['id']) + '.pt'))
    hp = half.select_positions(r['token_hash'], pl, len(ids), 'prompt_response')
    torch.save(dict(id=r['id'], token_hash=r['token_hash'], contract_sha256=T.CONFIG_REVISION, positions=hp,
                    paired_source=torch.randn(len(hp), 12800, generator=g).bfloat16(), paired_target=t[hp].clone().contiguous(),
                    segment='prompt_response', fraction=.5, seed=42, prompt_length=pl, sequence_length=len(ids),
                    previous_source_relative_error=0.0), T.HALF_PF / (T.p2digest(r['id']) + '.pt'))
T.write(T.DENSE_PF / 'summary.json', dict(complete=True, examples=8, prefill_and_persistence_seconds=1.0, wall_seconds=2.0, generated_tokens=0,
        contract_sha256=T.CONFIG_REVISION, code_sha256=p2common.code_hashes()))
T.write(T.HALF_PF / 'worker_0.json', dict(complete=True, examples=8, generated_tokens=0, comparisons=[], seconds=1.0, contract_sha256=T.CONFIG_REVISION))
import audit_s2
good = audit_s2.audit('preflight', 256)
# tamper: one half record with a wrong position set
victim = T.HALF_PF / (T.p2digest(rows[3]['id']) + '.pt'); v = torch.load(victim); v['positions'] = v['positions'][:-1]; torch.save(v, victim)
bad = audit_s2.audit('preflight', 256)
print('JSON', json.dumps(dict(good=good['passed'], problems=good['problems'][:3], decoded=len(good['decoded']), code_diff=good['dense_code_diff_vs_paper'],
                             bad=bad['passed'], bad_problems=bad['problems'][:2])))
'''


def t10_s2_audit(tmp):
    pkg = mirror(tmp)
    cohort = ROOT / 'experiments/mixed_fit_t1_20260925/data/sources/T1_cohort.json'
    r = snippet(S2_CODE % dict(pkg=str(pkg), cohort=str(cohort), tokens=str(TESTS / 'fixtures/t1_tokens_first8'),
                               logs=str(tmp / 'logs')), cwd=pkg, timeout=1800)
    line = next((l for l in r.stdout.splitlines() if l.startswith('JSON ')), None)
    if not check('10 s2 audit: synthetic preflight built and audited', line, r.stderr[-1500:]):
        return
    o = json.loads(line[5:])
    check('10 s2 audit: passes on correct records (incl. paper half-capture counts, real tokens, decoded samples)',
          o['good'] and o['decoded'] == 8, o['problems'])
    check('10 s2 audit: code-map difference vs the paper = the two later-added T2 files only',
          set(o['code_diff']) == {'experiments/dflash_phase2_20260913/finalize_t2.py', 'experiments/dflash_phase2_20260913/generate_t2.py'}, o['code_diff'])
    check('10 s2 audit: a tampered half record fails', not o['bad'], o['bad_problems'])
    # release.py s2_preflight on the (good) audit: rebuild a passing audit file first
    audit = T.read(pkg / 'audit/s2_preflight_audit.json') if (pkg / 'audit/s2_preflight_audit.json').exists() else None
    good_copy = pkg.parent / 'node_copy'
    shutil.copytree(pkg / 's2', good_copy / 's2')
    (good_copy / 'audit').mkdir(parents=True)
    T.write(good_copy / 'audit/s2_preflight_audit.json', dict(passed=True, data_key='synthetic', records=8))
    r = run([sys.executable, 'release.py', '--stage', 's2_preflight', str(good_copy), '--auditor', 'test', '--note', 'synthetic',
             '--confirm-zero-unresolved-disagreements'], cwd=pkg)
    gate = T.read(pkg / 's2/half/validation/T1_prompt_response_approved.json') if r.returncode == 0 else {}
    dense = T.read(pkg / 'validation/s2_dense_release.json') if r.returncode == 0 else {}
    check('10 s2 audit: release.py writes capture.py and capture_phase2.py gates that chain',
          r.returncode == 0 and gate.get('dense_release') == dense.get('contract') and dense.get('contract_sha256') == T.CONFIG_REVISION, r.stderr[-400:])
    r2 = run([sys.executable, 'release.py', '--stage', 's2_preflight', str(good_copy), '--auditor', 'test', '--note', 'again',
              '--confirm-zero-unresolved-disagreements'], cwd=pkg)
    check('10 s2 audit: receipts are never overwritten', r2.returncode != 0)


FIT_CODE = r'''
import sys, json, torch
sys.path.insert(0, %(pkg)r)
import common_t1o as T
T.LOGS = %(logs)r
sys.path.insert(0, str(T.OLD))
import common as p2common, interfaces
from safetensors.torch import save_file
import audit_fit
arm = 'e10_auf_lr1e-4'
run = T.run_dir(arm, True); (run / 'export').mkdir(parents=True, exist_ok=True)
g = torch.Generator().manual_seed(1)
fusion = torch.randn(2560, 12800, generator=g).bfloat16().float()
maps = torch.randn(5, 2560, 4096, generator=g) * .01
initial = torch.randn(5, 2560, 4096, generator=g) * .01
folded = torch.cat([f @ m for f, m in zip(fusion.chunk(5, 1), maps)], 1).bfloat16()
save_file({'fc.weight': folded.contiguous()}, str(run / 'export/overrides.safetensors'))
cfg = T.read(T.CONFIG)
T.write(run / 'export/export.json', dict(cell=T.ARMS[arm]['cell'], pair='T1', base_draft=cfg['source_draft'], embedding_head_model=cfg['source_model'],
        layers=cfg['target_layers'], kind='fivew', contract_sha256=T.CONFIG_REVISION))
torch.save(dict(initial=initial, fusion=fusion, maps=maps), run / 'interface.pt')
cell = audit_fit.expected_cell(arm, True)
hist = [dict(step=k, total_steps=3, loss=8.0 - k, lr=1e-5, elapsed_seconds=k) for k in (1, 3)]
T.write(run / 'summary.json', dict(complete=True, cell=cell, examples=8, updates=3, trainable_parameters=5 * 2560 * 4096, training_seconds=3.0,
        contract_sha256=T.CONFIG_REVISION, code_sha256=p2common.code_hashes(), history=hist, preflight_only=True))
T.write(run / 'instrumentation_1.json', dict(grad_norm=dict(count=3, values=[[2.0], [1.5], [0.5]]), eq5_terms=dict(count=0, values=[]),
        hybrid_terms=dict(count=0, values=[])))
audit_fit.source_fusion_and_norm = lambda: (fusion, torch.ones(2560), 1e-6)   # in-test only: no draft weights locally
good = audit_fit.audit_arm(arm, True, False)
s = T.read(run / 'summary.json'); s['cell']['recipe']['lr'] = 0.001; T.write(run / 'summary.json', s)
bad = audit_fit.audit_arm(arm, True, False)
print('JSON', json.dumps(dict(good=good['passed'], problems=good['problems'], refold=good['refold'], bad=bad['passed'], bad_problems=bad['problems'][:2])))
'''


def t11_fit_audit(tmp):
    pkg = mirror(tmp)
    r = snippet(FIT_CODE % dict(pkg=str(pkg), logs=str(tmp / 'logs')), cwd=pkg, timeout=1800)
    line = next((l for l in r.stdout.splitlines() if l.startswith('JSON ')), None)
    if not check('11 fit audit: synthetic preflight run audited', line, r.stderr[-1500:]):
        return
    o = json.loads(line[5:])
    check('11 fit audit: passes for a run shaped exactly like the loop output (paper cell, code map, export, re-fold)', o['good'], o['problems'])
    check('11 fit audit: a changed learning rate in the recorded cell fails', not o['bad'], o['bad_problems'])


def t12_results(tmp):
    pkg = mirror(tmp)
    src = tmp / 'node'
    canon = T.read(pkg / 'reference/paper_t1_eval_contracts.json')
    fake = {'e10_mse25_lr1e-3': 'aa' * 32, 'e6_both': 'bb' * 32, 'e5_hybrid_l0.1': 'cc' * 32, 'e5_hybrid_l1': 'dd' * 32}
    for arm, s in fake.items():
        T.write(pkg / 'validation' / f'fit_{arm}_receipt.json', dict(passed=True, manual_audit=True, export_sha256=s))
    n = 0
    for t in T.TASKS:
        for method in ('mapped', 'native'):
            v = T.read(ROOT / canon[t][method]['source'])
            passes = [0, 1, 2] if method == 'native' else [0]
            arms = ['native'] if method == 'native' else list(fake)
            for arm in arms:
                for r in passes:
                    for cohort in (['confirmation'] + (['dev'] if arm in T.E5_ARMS else [])):
                        w = copy.deepcopy(v)
                        w['contract']['timing_pass'] = r
                        if method == 'mapped':
                            w['contract']['checkpoint_sha'] = fake[arm]
                        if cohort == 'dev':
                            w['contract']['case'] = dict(w['contract']['case'], eval=T.DEV_FILES[t], cohort=T.DEV_MARKER)
                            w['rows'] = w['rows'][0::4][:32] if arm == 'e5_hybrid_l1' else w['rows'][1::4][:32]
                            w.update(workers=4, worker=0)
                        w['key'] = T.digest(w['contract'])
                        T.write(src / 'evaluations' / w['key'] / 'part0.json', w)
                        n += 1
    r = run([sys.executable, 'select_lambda.py', str(src), '--reviewer', 'test', '--dry-run'], cwd=pkg)
    check('12 results: select_lambda reads the dev runs and applies the rule', r.returncode == 0 and '->' in r.stdout, r.stdout[-300:] + r.stderr[-600:])
    r = run([sys.executable, 'aggregate.py', str(src)], cwd=pkg)
    ok = r.returncode == 0 and (pkg / 'results/summary.json').is_file()
    if check('12 results: aggregate.py runs on synthetic evaluations', ok, r.stderr[-800:]):
        s = T.read(pkg / 'results/summary.json')
        x = s['arms']['e6_both']['confirmation']['math']
        nat = s['natives']['native|math']
        check('12 results: x native = mapped TPS / mean of 3 native passes; tau pooled',
              abs(x['x_native'] - x['tps'] / nat['tps']) < 1e-12 and len(nat['passes']) == 3 and 7.9 < x['tau'] < 8.1, (x, nat))


def main():
    t1_policy()
    t2_pins()
    t3_losses()
    t6_wrappers()
    t7_eval()
    if '--skip-bundle' not in sys.argv:
        t8_bundle()
    t9_jobs()
    for fn in (t10_s2_audit, t11_fit_audit, t12_results):
        with tempfile.TemporaryDirectory(dir=TESTS, prefix='_tmp_') as tmp:
            fn(Path(tmp))
    passed = sum(ok for _, ok, _ in RESULTS)
    out = dict(passed=passed, total=len(RESULTS), failures=[(n, d) for n, ok, d in RESULTS if not ok])
    T.write(TESTS / 'cpu_test_result.json', out)
    print(f'{passed}/{len(RESULTS)} passed')
    sys.exit(0 if passed == len(RESULTS) else 1)


if __name__ == '__main__':
    main()
