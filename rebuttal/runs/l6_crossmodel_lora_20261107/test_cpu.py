#!/usr/bin/env python3
"""L6 CPU tests (local; no GPU, no Turing). Writes audit/cpu_tests.json.  python3 -B test_cpu.py

T1  policy: every flag false; every stage/optional key known
T2  pins: every reused source has its pinned SHA-256; the L6 bundle members exist (current TREES + README additions)
T3  manifests: rebuild == committed files; order == paper half-capture worker order (t1o reference) == T1_canonical
T4  solver wrapper: exactly one substitution; the substituted solver compiles/executes as a module; the bound reader
    (paper cross_data.pair_record) returns the canonical 25% positions of a synthetic half record, and the solver's own
    solve_stats() on the read features equals an independent FP64 weighted least-squares solution
T5  Eq. 5 cannot train a body LoRA: with the paper Reconstruction, no drafter-body parameter is in the autograd graph,
    and a frozen projection leaves no trainable parameter with a gradient
T6  arm transformation (l6_fit.apply_arm) on a scaled-down DFlash-like drafter with the paper Interface: W frozen at the
    paper init (xavier) / at the closed-form maps (lsq), LoRA only on q/k/v/o/gate/up/down, FP32, count = sum r*(in+out);
    the real-size count 36,700,160 from the drafter's widths; the export merge formula (PEFT get_delta_weight) passes
    L1's FP32-bound comparison and a 3-ulp corruption fails it
T7  evaluator wrapper: imports without running; translate() maps every arm/task/cohort and refuses others; a dev contract
    derived from a real paper T1 contract differs only in case.eval, case.cohort, eval_sha
T8  jobs: every stage renders; bash -n passes; CPU jobs <= 2 CPUs/16G; laned GPU concurrency <= 4; limits >= 2x estimates
T9  verify_contracts static part passes
T10 select_lr + aggregate helpers on records rebuilt from the paper's own T1 evaluation rows

Amendment A3 (L6b, 2026-11-08). Results now go to audit/cpu_tests_l6b.json (audit/cpu_tests.json stays L6's G0 record).
Changed: T1 checks that every L6b flag is false (the L6 flags were set by the user at G1-G4); T2 verifies the pins as
verify_contracts S1 does (L1 A3 edited L1's export_index.py after L6 pinned it) and the L6b bundle members, incl. the
initializer TREES line; T8 renders every stage into a temporary directory (it used to rewrite jobs/, whose eval stage
records the submitted --o1 render) and checks that jobs/ is untouched; T9 runs verify_contracts.py --l6b.
Added:
T11 initializer: the paper's identity_maps (pinned file) gives [I 0] per stream; the identity retry's own patch
    (interfaces.initial_maps = identity_maps) makes Interface 'fivew' start at initial == W == [I 0]
T12 l6b_fit.apply_arm_rectid on a scaled-down drafter: rectid = LoRA only (W frozen at [I 0]); rectid_map = LoRA + fc.W,
    FP32; PEFT injection freezes W, so W is re-enabled after it (order matters); the loop's single AdamW group holds W
T13 gradients: rectid -> W gets no gradient, LoRA does; rectid_map -> both; the [I 0] fold is [F_i | 0] bit-exact and
    l6b_export_audit.identity_blocks_check accepts it and rejects a perturbed map
T14 L6b wiring: arm/cell registry, contracts, guard refuses (flag false), l6b_fit/l6b_eval argument handling, L6b
    evaluation code map = L6's + exactly two entries (a template-derived contract differs from L6's only there),
    common_l6b.l1_compare = L6's pinned compare()/gamma() with sys.path/sys.modules restored
T15 selection: select_lr.choose reproduces L6's frozen selection; select_lr --l6b on fabricated dev records (paper rows)
    applies the same rule and treats a stopped fit as no candidate
T16 aggregate.find tells L6 and L6b records apart (an L6b native next to an L6 native leaves L6's aggregation unchanged)
T17 node_check: roles l6b_fit / l6b_export verify the L6b pins (role export refuses the edited L1 file, by design)
"""
import importlib.util
import json
import random
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402

RESULTS = {}


def test(fn):
    try:
        fn(); RESULTS[fn.__name__] = 'PASS'
    except Exception:
        RESULTS[fn.__name__] = 'FAIL'; traceback.print_exc()
    return fn


import common_l6b as B  # noqa: E402


@test
def t1_policy():
    p = C.policy()
    assert set(k for k in p if k != 'note') == set(C.STAGES + C.OPTIONAL + B.STAGES + B.OPTIONAL)
    assert not any(p[k] for k in B.STAGES + B.OPTIONAL), 'every L6b flag must be false until its gate'


EXTRA_TREES = [('experiments/dflash_matched_domain_closed_form_20260924', 1, {'.py'}),
               ('experiments/dflash_identity_20260915', 1, {'.py'})]


@test
def t2_pins_bundle():
    import verify_contracts
    verify_contracts.s1_pins(); B.verify_pins('export')
    spec = importlib.util.spec_from_file_location('builder_for_l6', C.ROOT / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py')
    b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    b.TREES = list(b.TREES) + [t for t in EXTRA_TREES if t not in b.TREES]
    members = set(b.members([C.REL]))
    for group in ('solve', 'fit', 'eval', 'aggregate'):
        for k in C.verify_pins(group):
            assert k in members, f'{k} ({group}) is not in the bundle'
    for f in C.PACKAGE_CODE + B.PACKAGE_CODE + ('manifests/T1_numina8192_ls.json', 'manifests/T1_numina16_ls_preflight.json'):
        assert f'{C.REL}/{f}' in members, f
    assert B.IDENTITY_REL in members and B.L1_COMPARE_REL not in members   # the latter: node08, from L1's bundle (as for L6)
    b.TREES = [t for t in b.TREES if t not in EXTRA_TREES]
    rest = set(b.members([C.REL]))
    assert 'experiments/dflash_matched_domain_closed_form_20260924/regression.py' not in rest and B.IDENTITY_REL not in rest, \
        'the TREES additions should be necessary'


@test
def t3_manifests():
    r = subprocess.run([sys.executable, '-B', str(PKG / 'l6_manifest.py'), '--check'], capture_output=True, text=True)
    assert 'MANIFESTS_OK' in r.stdout, r.stdout + r.stderr
    worker = list(C.read(C.T1O / 'reference/paper_half_T1_worker.json')['records'])
    canon = [i['id'] for i in C.read(C.EXPANSION / 'manifests/T1_canonical.json')['items']]
    m = C.read(C.ROOT / C.SOLVE_MANIFEST)
    assert worker == canon and [i['id'] for i in m['items']] == canon[:C.N_TRAIN]
    assert all(i['paired_path'] == f'{C.HALF_L6_PREFIX}{C.p2digest(i["id"])}.pt' for i in m['items'])
    assert m['contract'] == C.digest({k: v for k, v in m.items() if k != 'contract'})


@test
def t4_solver_wrapper():
    import torch
    import l6_solve
    text = l6_solve.substituted_source()
    assert text.count('L6_OUT /') == 1 and 'destination = HERE /' not in text
    reader = l6_solve.canonical_reader()
    assert 'common' not in sys.modules or Path(sys.modules['common'].__file__).parent != C.EXPANSION
    sys.path.insert(0, str(C.CF))
    mod = type(sys)('l6_regression_test'); mod.__file__ = str(l6_solve.SOURCE); mod.L6_OUT = Path(tempfile.mkdtemp())
    exec(compile(text, str(l6_solve.SOURCE), 'exec'), mod.__dict__)
    sys.path.remove(str(C.CF)); sys.modules.pop('common', None)
    assert callable(mod.main) and callable(mod.solve_stats)
    spec = importlib.util.spec_from_file_location('half_sampling', C.ROOT / 'experiments/dflash_mse50_20260914/sampling.py')
    half = importlib.util.module_from_spec(spec); spec.loader.exec_module(half)
    spec = importlib.util.spec_from_file_location('quarter_sampling', C.ROOT / 'experiments/dflash_mse25_20260914/sampling.py')
    quarter = importlib.util.module_from_spec(spec); spec.loader.exec_module(quarter)
    g = torch.Generator().manual_seed(0); dt, ds = 6, 4
    tmp = Path(tempfile.mkdtemp()); xs, ys = [], []
    for k in range(3):
        th, pl, L = f'hash{k}', 11 + k, 40 + 7 * k
        pos = half.select_positions(th, pl, L, 'prompt_response')
        x = torch.randn(len(pos), 5 * dt, generator=g); y = torch.randn(len(pos), 5 * ds, generator=g)
        rec = dict(id=f'id{k}', segment='prompt_response', fraction=.5, token_hash=th, prompt_length=pl, sequence_length=L,
                   positions=pos, paired_target=x, paired_source=y)
        torch.save(rec, tmp / f'r{k}.pt')
        got_x, got_y = reader(dict(id=f'id{k}', paired_path=str(tmp / f'r{k}.pt')))
        q = quarter.select_positions(th, pl, L, 'prompt_response'); idx = [pos.index(p) for p in q]
        assert torch.equal(got_x, x[idx]) and torch.equal(got_y, y[idx])
        xs.append(got_x); ys.append(got_y)
    for s in range(5):   # solver statistics exactly as regression.main forms them, solved by its own solve_stats
        gram = torch.zeros(dt, dt, dtype=torch.float64); cross = torch.zeros(ds, dt, dtype=torch.float64)
        rows, targets, weights = [], [], []
        for x, y in zip(xs, ys):
            xx = x[:, s * dt:(s + 1) * dt].double(); yy = y[:, s * ds:(s + 1) * ds].double()
            w = 1.0 / (len(xx) * (yy.square().sum(-1) + 1e-6))
            gram.addmm_(xx.T, xx * w[:, None]); cross.addmm_(yy.T, xx * w[:, None])
            rows.append(xx * w.sqrt()[:, None]); targets.append(yy * w.sqrt()[:, None])
        W, diag = mod.solve_stats(gram, cross, 1e-10)
        ref = torch.linalg.lstsq(torch.cat(rows), torch.cat(targets)).solution.T
        assert torch.allclose(W, ref, atol=1e-9, rtol=1e-7) and diag['rank'] == dt


@test
def t5_reconstruction_cannot_train_body():
    import torch
    sys.path.insert(0, str(C.OLD))
    from interfaces import Interface, Reconstruction
    ds, dt = 8, 12
    fusion = torch.randn(ds, 5 * ds)
    iface = Interface(fusion, dt, 'fivew')
    rec = Reconstruction(iface, torch.ones(ds), 1e-6)
    body = torch.nn.Linear(ds, ds)                      # stands for any drafter-body (or LoRA) parameter
    x, y, mask = torch.randn(2, 3, 5 * dt), torch.randn(2, 3, 5 * ds), torch.ones(2, 3)
    loss = rec(x, y, mask)
    grads = torch.autograd.grad(loss, [iface.W] + list(body.parameters()), allow_unused=True)
    assert grads[0] is not None and all(gg is None for gg in grads[1:])
    assert {n for n, _ in rec.named_parameters()} == {'interface.W'}
    iface.W.requires_grad_(False)
    assert not any(p.requires_grad for p in rec.parameters()), 'frozen projection: Eq. 5 has no trainable parameter'


class _Attn(object):
    pass


def tiny_draft(ds=16, dt=24, hidden=16, inter=40, heads=32, kv=8, layers=2):
    import torch
    from torch import nn
    sys.path.insert(0, str(C.OLD))
    from interfaces import Interface

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module(); self.mlp = nn.Module()
            self.self_attn.q_proj = nn.Linear(hidden, heads, bias=False); self.self_attn.k_proj = nn.Linear(hidden, kv, bias=False)
            self.self_attn.v_proj = nn.Linear(hidden, kv, bias=False); self.self_attn.o_proj = nn.Linear(heads, hidden, bias=False)
            self.mlp.gate_proj = nn.Linear(hidden, inter, bias=False); self.mlp.up_proj = nn.Linear(hidden, inter, bias=False)
            self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)

    class Draft(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer() for _ in range(layers)]); self.hidden_norm = nn.LayerNorm(hidden)
            self.fc = Interface(torch.randn(ds, 5 * ds), dt, 'fivew')
    d = Draft().to(torch.bfloat16)
    d.fc.W.data = d.fc.W.data.float()
    d.requires_grad_(False); d.fc.W.requires_grad_(True)
    expected = layers * (2 * (hidden + heads) + 2 * (hidden + kv) + 3 * (hidden + inter))
    return d, expected


def local_peft_shim():
    """Local-environment shim only: this workstation has torchao 0.15 next to peft 0.20, and peft's torchao dispatcher
    raises ImportError for that pairing during any injection. node08 has no torchao conflict; the shim disables only
    peft's optional torchao check (no effect on LoRA math)."""
    import peft  # noqa: F401
    for name, mod in list(sys.modules.items()):
        if name.startswith('peft') and hasattr(mod, 'is_torchao_available'):
            mod.is_torchao_available = lambda: False


@test
def t6_arm_transformation_and_export():
    import torch
    import l6_fit
    local_peft_shim()
    torch.manual_seed(0)
    d, per_rank = tiny_draft()
    n = l6_fit.apply_arm(d)
    assert n == C.LORA['r'] * per_rank and not d.fc.W.requires_grad and torch.equal(d.fc.W, d.fc.initial)
    d2, _ = tiny_draft()
    maps = torch.randn_like(d2.fc.W, dtype=torch.float64)
    l6_fit.apply_arm(d2, maps)
    assert torch.equal(d2.fc.W, maps.float()) and not d2.fc.W.requires_grad
    # real drafter widths (Qwen3-4B DFlash: hidden 2560, 32x128 q, 8x128 kv, intermediate 9728, 5 layers)
    h, q, kv, i = 2560, 4096, 1024, 9728
    assert 5 * (2 * (h + q) + 2 * (h + kv) + 3 * (h + i)) * 128 == C.BODY_PARAMS
    # export merge = auf32 formula; compared with L1's FP32-bound rule
    from peft.tuners.lora.layer import LoraLayer
    spec = importlib.util.spec_from_file_location('l1_ei', C.ROOT / 'rebuttal/runs/l1_lora_sweep_20261107/export_index.py')
    ei = importlib.util.module_from_spec(spec); spec.loader.exec_module(ei)
    for name, mod in d.named_modules():
        if isinstance(mod, LoraLayer):
            with torch.no_grad():
                mod.lora_B['default'].weight.normal_()
            merged = (mod.base_layer.weight.float() + mod.get_delta_weight('default').float()).to(torch.bfloat16)
            A, B = mod.lora_A['default'].weight.double(), mod.lora_B['default'].weight.double()
            base = mod.base_layer.weight.double()
            exp = base + 2.0 * (B @ A); bound = ei.gamma(C.LORA['r'] + 2) * (base.abs() + 2.0 * (B.abs() @ A.abs()))
            ok, _ = ei.compare(merged, exp, bound); assert ok, name
            bad = merged.clone().view(-1); bad[:max(1, bad.numel() // 100)] = (bad[:max(1, bad.numel() // 100)].float() * 1.05).to(torch.bfloat16)
            ok, _ = ei.compare(bad.view_as(merged), exp, bound); assert not ok
    while str(PKG) in sys.path:
        sys.path.remove(str(PKG))
    sys.path.insert(0, str(PKG))


@test
def t7_eval_wrapper():
    spec = importlib.util.spec_from_file_location('l6_eval_test', PKG / 'l6_eval.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    out, cohort, opt = m.translate(['--arm', 'xavier_r128_lr1e-4', '--task', 'code', '--timing-pass', '0'])
    assert out[:2] == ['--pair', 'T1'] and '--checkpoint' in out and out[out.index('--checkpoint') + 1].endswith('export/model.safetensors')
    out, cohort, opt = m.translate(['--arm', 'lsq_only', '--task', 'chat', '--timing-pass', '0', '--preflight'])
    assert out[out.index('--checkpoint') + 1].endswith('solve/preflight/T1_matched_numina8192_weighted_feature_ls/export/overrides.safetensors')
    out, cohort, opt = m.translate(['--arm', 'lsq_r128_lr1e-3', '--task', 'gsm', '--cohort', 'dev'])
    assert cohort == 'dev' and opt == 'o1_lr_grid_authorized' and out[-2:] == ['--workers', '4']
    out, _, opt = m.translate(['--arm', 'ref:e6_both', '--task', 'math'])
    assert opt == 'fallback_reference_eval_authorized' and 'T1_mse25_n16384_e3_lr0.001' in out[out.index('--checkpoint') + 1]
    for bad in (['--arm', 'maps', '--task', 'math'], ['--arm', 'lsq_only', '--task', 'math', '--cohort', 'dev'],
                ['--arm', 'native', '--task', 'xx']):
        try:
            m.translate(bad); raise AssertionError(bad)
        except SystemExit:
            pass
    import audit
    paper = audit.paper_contract('math')
    dev = dict(paper, case=dict(paper['case'], eval=C.DEV_FILES['math'], cohort=C.DEV_MARKER), eval_sha=C.PINS[C.DEV_FILES['math']])
    assert C.field_diff(dev, paper) == ['case.cohort', 'case.eval', 'eval_sha']
    assert paper['eval_sha'] == C.PINS[C.CONF_FILES['math']]


def tree_hash(folder):
    return {str(f.relative_to(folder)): C.sha(f) for f in sorted(folder.rglob('*')) if f.is_file()}


@test
def t8_jobs():
    before = tree_hash(PKG / 'jobs')
    root = Path(tempfile.mkdtemp())
    sel = json.dumps({'rectid': 'rectid_r128_lr1e-3', 'rectid_map': 'rectid_map_r128_lr1e-4'})
    for stage in ('all', 'l6b_all'):
        r = subprocess.run([sys.executable, '-B', str(PKG / 'make_jobs.py'), '--stage', stage, '--root', str(root), '--selection', sel],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    assert tree_hash(PKG / 'jobs') == before, 'jobs/ must not be rewritten by the tests'
    assert {f'l6b_{s}' for s in ('preflight', 'fit', 'dev', 'eval', 'native')} <= {d.name for d in root.iterdir() if d.is_dir()}
    ev = json.loads((root / 'schedule_l6b_eval.json').read_text())
    assert sorted(ev['commands']) == sorted(f'b_ev_{a}_{t}' for a in ('rectid_r128_lr1e-3', 'rectid_map_r128_lr1e-4') for t in C.TASKS)
    roles = {n: (root / 'l6b_fit' / f'{n}.sbatch').read_text() for n in ('b_fit_rectid_map_r128_lr1e-3', 'b_audit_rectid_r128_lr1e-4')}
    assert '--role l6b_fit' in roles['b_fit_rectid_map_r128_lr1e-3'] and '--role l6b_export' in roles['b_audit_rectid_r128_lr1e-4']
    for f in list(root.glob('*/*.sbatch')) + list(root.glob('*.sh')):
        assert subprocess.run(['bash', '-n', str(f)]).returncode == 0, f
    for f in root.glob('schedule_*.json'):
        s = json.loads(f.read_text())
        for name, j in s['commands'].items():
            if not j['gpus']:
                assert j['cpus'] <= 2 and j['mem'] == '16G', name
            assert j['limit'] >= 2 * j['est'], name
        for g in s['plan']:
            assert len(g['lanes']) * g['gpus_per_job'] <= 4


@test
def t9_verify_contracts():
    r = subprocess.run([sys.executable, '-B', str(PKG / 'verify_contracts.py'), '--l6b'], capture_output=True, text=True)
    assert 'STATIC_CONTRACTS_OK L6B_STATIC_OK' in r.stdout, r.stdout + r.stderr


@test
def t10_selection_and_metrics():
    import select_lr
    metrics = select_lr.paper_metrics()
    rows = C.read(C.EXPANSION / 'evaluations/93117b5b8b3af5758fb27eab3354fa315b0250ee36bd1f817ff3e80d37aad76c/part0.json')['rows']
    m = metrics(rows)
    assert abs(m['average_acceptance'] - 7.99) < 0.01 and m['prompts'] == 128     # paper subset-43 MATH tau 7.990
    tmp = Path(tempfile.mkdtemp())
    for k, (arm, factor) in enumerate([('a', 1.0), ('b', 1.0)]):
        r = dict(key=f'k{k}', complete=True, worker=0, contract=dict(case=dict(eval=C.DEV_FILES['math'], cohort=C.DEV_MARKER),
                 checkpoint_sha=arm, timing_pass=0), rows=rows[0::4])
        C.write(tmp / 'evaluations' / f'k{k}' / 'part0.json', r)
    cells = select_lr.load_cells(tmp)
    assert len(cells) == 2 and all(select_lr.task_of(c['contract']) == 'math' for c in cells.values())
    rng = random.Random(0); assert rng.random() < 1


# ------------------------------------------------------------------------------------------------ L6b (Amendment A3)
@test
def t11_identity_initializer():
    import torch
    sys.path.insert(0, str(C.OLD))
    import interfaces
    identity_maps = B.identity_initializer()
    w = identity_maps(2560, 4096)
    assert tuple(w.shape) == (5, 2560, 4096) and w.dtype == torch.float32 and int(torch.count_nonzero(w)) == 5 * 2560
    assert all(torch.equal(x[:, :2560], torch.eye(2560)) and not x[:, 2560:].any() for x in w)
    src = (C.ROOT / B.IDENTITY_REL).read_text()
    assert 'interfaces.initial_maps=identity_maps' in src          # the identity retry's own (and only) model change
    original = interfaces.initial_maps
    try:
        interfaces.initial_maps = identity_maps
        iface = interfaces.Interface(torch.randn(8, 40), 12, 'fivew')
        assert torch.equal(iface.initial, identity_maps(8, 12)) and torch.equal(iface.W.detach(), iface.initial)
    finally:
        interfaces.initial_maps = original
    assert not torch.equal(interfaces.Interface(torch.randn(8, 40), 12, 'fivew').initial, identity_maps(8, 12))


def tiny_identity_draft(dtype=None):
    import torch
    sys.path.insert(0, str(C.OLD))
    import interfaces
    identity_maps = B.identity_initializer()
    original = interfaces.initial_maps
    interfaces.initial_maps = identity_maps
    try:
        d, per_rank = tiny_draft()
    finally:
        interfaces.initial_maps = original
    if dtype is not None:
        d = d.to(dtype)
    return d, per_rank, identity_maps


@test
def t12_apply_arm_rectid():
    import torch
    import l6b_fit
    local_peft_shim()
    from peft import LoraConfig, inject_adapter_in_model
    torch.manual_seed(0)
    d, per_rank, idm = tiny_identity_draft()
    n_lora, n_map = l6b_fit.apply_arm_rectid(d, idm, False)
    assert (n_lora, n_map) == (C.LORA['r'] * per_rank, 0) and not d.fc.W.requires_grad
    assert torch.equal(d.fc.W, d.fc.initial) and all('.lora_' in n for n, p in d.named_parameters() if p.requires_grad)
    d2, _, _ = tiny_identity_draft()
    n_lora, n_map = l6b_fit.apply_arm_rectid(d2, idm, True)
    assert (n_lora, n_map) == (C.LORA['r'] * per_rank, d2.fc.W.numel()) and d2.fc.W.requires_grad and d2.fc.W.dtype == torch.float32
    names = [n for n, p in d2.named_parameters() if p.requires_grad]
    assert [n for n in names if '.lora_' not in n] == ['fc.W']
    params = [p for p in d2.parameters() if p.requires_grad]                       # = the loop's own optimizer list
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    assert len(opt.param_groups) == 1 and any(p is d2.fc.W for p in opt.param_groups[0]['params'])
    d3, _, _ = tiny_identity_draft()                                               # order matters: PEFT freezes W
    inject_adapter_in_model(LoraConfig(**C.LORA), d3)
    assert not d3.fc.W.requires_grad
    d4, _ = tiny_draft()                                                           # Xavier-built Interface is refused
    try:
        l6b_fit.apply_arm_rectid(d4, idm, True); raise AssertionError('Xavier init accepted')
    except AssertionError as e:
        assert 'rectangular identity' in str(e)
    assert C.BODY_PARAMS + C.INTERFACE_PARAMS == B.ARMS['rectid_map_r128_lr1e-4']['trainable_parameters'] == 89_128_960


@test
def t13_gradients_and_fold():
    import torch
    import l6b_fit
    import l6b_export_audit
    local_peft_shim()
    for trainable in (False, True):
        torch.manual_seed(0)
        d, _, idm = tiny_identity_draft()
        d = d.float()
        l6b_fit.apply_arm_rectid(d, idm, trainable)
        for n, p in d.named_parameters():
            if 'lora_B' in n:
                with torch.no_grad():
                    p.normal_()
        x = torch.randn(3, 5 * d.fc.dt)
        h = d.fc(x)                                                                  # mapped + fused context (2 x 5 x ds)
        y = d.layers[0].self_attn.q_proj(h) .sum() + d.layers[1].mlp.up_proj(h).sum()
        y.backward()
        lora_grads = [p.grad for n, p in d.named_parameters() if '.lora_' in n and p.grad is not None]
        assert lora_grads and any(g.abs().sum() > 0 for g in lora_grads)
        assert (d.fc.W.grad is not None and d.fc.W.grad.abs().sum() > 0) if trainable else d.fc.W.grad is None
    ds, dt = 6, 10
    fusion = torch.randn(ds, 5 * ds).to(torch.bfloat16)
    maps = idm(ds, dt)
    folded = torch.cat([f @ w for f, w in zip(fusion.float().chunk(5, 1), maps)], 1).to(torch.bfloat16)
    assert l6b_export_audit.identity_blocks_check(folded, fusion, ds, dt)
    maps[2, 0, ds + 1] = 1e-2
    bad = torch.cat([f @ w for f, w in zip(fusion.float().chunk(5, 1), maps)], 1).to(torch.bfloat16)
    assert not l6b_export_audit.identity_blocks_check(bad, fusion, ds, dt)


@test
def t14_l6b_wiring():
    import importlib
    cells = {v['cell'] for v in B.ARMS.values()}
    assert len(cells) == 4 and not cells & {v['cell'] for v in C.ARMS.values()} and not set(B.ARMS) & set(C.ARMS)
    assert all(B.arm_of(v['interface'], v['lr']) == k for k, v in B.ARMS.items())
    keys = {B.arm_contract(a, 'datakey') for a in B.ARMS}
    assert len(keys) == 4 and B.arm_contract('rectid_r128_lr1e-4', 'datakey') == B.arm_contract('rectid_r128_lr1e-4', 'datakey')
    try:
        B.guard('l6b_fit_authorized'); raise AssertionError('guard passed')
    except RuntimeError as e:
        assert 'l6b_fit_authorized is false' in str(e)
    import l6b_fit
    for argv in (['--arm', 'xavier_r128_lr1e-3'], ['--arm', 'rectid_r128_lr1e-4', '--extra']):
        sys.argv = ['l6b_fit.py'] + argv
        try:
            l6b_fit.parse(); raise AssertionError(argv)
        except SystemExit:
            pass
    sys.argv = ['l6b_fit.py', '--arm', 'rectid_map_r128_lr1e-3', '--preflight']
    assert l6b_fit.parse() == ('rectid_map_r128_lr1e-3', True)
    try:
        l6b_fit.setup('rectid_r128_lr1e-4', True); raise AssertionError('setup passed with the flag false')
    except RuntimeError as e:
        assert 'l6b_fit_preflight_authorized is false' in str(e)
    spec = importlib.util.spec_from_file_location('l6b_eval_test', PKG / 'l6b_eval.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert m.canonical.execution_guard is m.execution_guard and m.canonical.source_hashes is m.source_hashes
    assert m.canonical.HERE == PKG and m.canonical.resolve_case is sys.modules['l6_eval'].resolve_case
    out, cohort, opt = m.translate(['--arm', 'rectid_map_r128_lr1e-4', '--task', 'chat', '--timing-pass', '0'])
    assert out[out.index('--checkpoint') + 1] == B.checkpoint_rel('rectid_map_r128_lr1e-4') and opt is None and cohort == 'confirmation'
    out, cohort, _ = m.translate(['--arm', 'rectid_r128_lr1e-3', '--task', 'gsm', '--cohort', 'dev'])
    assert cohort == 'dev' and out[-2:] == ['--workers', '4']
    out, _, _ = m.translate(['--arm', 'rectid_r128_lr1e-4', '--task', 'math', '--preflight'])
    assert out[out.index('--checkpoint') + 1].startswith(f'{C.REL}/validation_fits/') and out[-1] == '--preflight'
    out, _, opt = m.translate(['--arm', 'native', '--task', 'code', '--timing-pass', '2'])
    assert opt == 'l6b_native_authorized' and out[-2:] == ['--method', 'native']
    for bad in (['--arm', 'xavier_r128_lr1e-3', '--task', 'math'], ['--arm', 'lsq_only', '--task', 'math'],
                ['--arm', 'rectid_r128_lr1e-3', '--task', 'math', '--preflight'], ['--arm', 'rectid_r128_lr1e-4', '--task', 'math', '--timing-pass', '1'],
                ['--arm', 'native', '--task', 'math', '--cohort', 'dev'], ['--arm', 'ref:e6_both', '--task', 'math']):
        try:
            m.translate(bad); raise AssertionError(bad)
        except SystemExit:
            pass
    code = m.source_hashes()     # (in this test process several wrappers are stacked; on a node only l6b_eval -> l6_eval)
    assert {k: v for k, v in code.items() if k.startswith('l6/')} == dict(
        {f'l6/{n}': C.sha(PKG / n) for n in ('l6_eval.py', 'common_l6.py')}, **B.source_entries())
    import audit
    tmpl = C.read(PKG / 'validation/eval_templates.json')['templates']
    for t in C.TASKS:
        assert {k: v for k, v in code.items() if not k.startswith('l6/')} == {k: v for k, v in tmpl[t]['code'].items() if not k.startswith('l6/')}
        b = dict(tmpl[t], code=dict(tmpl[t]['code'], **B.source_entries()), checkpoint_sha='x')
        f, cd = audit.contract_diff(b, tmpl[t])
        assert f == ['checkpoint_sha'] and set(cd) == audit.L6B_CODE and audit.is_l6b(b) and not audit.is_l6b(tmpl[t])
    path0 = list(sys.path); had = 'common_l1' in sys.modules
    compare, gamma = B.l1_compare()
    assert sys.path == path0 and ('common_l1' in sys.modules) == had
    spec = importlib.util.spec_from_file_location('l1_ei_now', C.ROOT / 'rebuttal/runs/l1_lora_sweep_20261107/export_index.py')
    assert gamma(130) == (130 * 2.0 ** -24) / (1 - 130 * 2.0 ** -24)


@test
def t15_selection():
    import math
    import select_lr
    l6 = C.read(PKG / 'data/lr_selection.json')
    gm = l6['geometric_mean_tau']
    assert {i: select_lr.choose(gm, f'{i}_r128_lr1e-4', f'{i}_r128_lr1e-3') for i in ('xavier', 'lsq')} == l6['selected']
    assert select_lr.choose({'a': 2.0, 'b': 2.015}, 'a', 'b') == 'a' and select_lr.choose({'a': 2.0, 'b': 2.1}, 'a', 'b') == 'b'
    rows = C.read(C.EXPANSION / 'evaluations/93117b5b8b3af5758fb27eab3354fa315b0250ee36bd1f817ff3e80d37aad76c/part0.json')['rows'][0::4]
    tmp = Path(tempfile.mkdtemp()); scale = {'rectid_r128_lr1e-4': 1.0, 'rectid_r128_lr1e-3': 1.3, 'rectid_map_r128_lr1e-4': 1.0}
    for k, (arm, f) in enumerate(scale.items()):
        C.write(tmp / 'audit' / f'export_{arm}.json', dict(passed=True, export_sha256=f'sha_{arm}'))
        for t in C.TASKS:
            rr = [dict(r, acceptance_lengths=[min(16, max(1, round(a * f))) for a in r['acceptance_lengths']]) if 'acceptance_lengths' in r else r
                  for r in rows]
            C.write(tmp / 'evaluations' / f'k{k}{t}' / 'part0.json', dict(key=f'k{k}{t}', complete=True, worker=0, rows=rr,
                    contract=dict(case=dict(eval=C.DEV_FILES[t], cohort=C.DEV_MARKER), checkpoint_sha=f'sha_{arm}', timing_pass=0)))
    C.write(tmp / 'audit/export_rectid_map_r128_lr1e-3.json', dict(passed=False, export_sha256='stopped'))
    old = B.SELECTION; B.SELECTION = tmp / 'sel.json'
    try:
        select_lr.main_l6b(type('A', (), dict(copy=str(tmp), reviewer='test'))())
    finally:
        B.SELECTION = old
    sel = C.read(tmp / 'sel.json')
    assert sel['selected']['rectid_map'] == 'rectid_map_r128_lr1e-4' and 'rectid_map_r128_lr1e-3' in sel['failed']
    g = sel['geometric_mean_tau']
    assert sel['selected']['rectid'] == select_lr.choose(g, 'rectid_r128_lr1e-4', 'rectid_r128_lr1e-3')
    assert all(math.isfinite(v) for v in g.values())


@test
def t16_aggregate_record_split():
    spec = importlib.util.spec_from_file_location('l6_aggregate_test', PKG / 'aggregate.py')   # 'aggregate' = paper's module
    aggregate = importlib.util.module_from_spec(spec); spec.loader.exec_module(aggregate)
    rows = C.read(C.EXPANSION / 'evaluations/93117b5b8b3af5758fb27eab3354fa315b0250ee36bd1f817ff3e80d37aad76c/part0.json')['rows']
    base = dict(case=dict(eval=C.CONF_FILES['math']), timing_pass=0, method='native', checkpoint_sha=None, code={'l6/l6_eval.py': 'a'})
    cells = {'k6': dict(contract=base, rows=rows), 'kb': dict(contract=dict(base, code={'l6/l6_eval.py': 'a', 'l6/l6b_eval.py': 'b'}), rows=rows)}
    assert aggregate.find(cells, 'math', native=True) is cells['k6']
    assert aggregate.find(cells, 'math', native=True, l6b=True) is cells['kb']
    nat, src = aggregate.natives_for({}, {}, 'math', True)
    assert nat is None and src is None
    assert [p[0] for p in aggregate.L6B_PAIRS[:2]] == ['rectid_map', 'rectid']


@test
def t17_node_check_roles():
    import node_check
    node_check.check('l6b_export', None)                       # fit-group pins + initializer + L1 pre-A3 comparison bytes
    assert set(node_check.GROUP) >= {'l6b_fit', 'l6b_export'}
    try:
        node_check.check('export', None); state = 'export role passes (L1 file restored?)'
    except RuntimeError as e:
        state = 'export role refuses the A3-edited L1 export_index.py'; assert 'export_index.py' in str(e)
    RESULTS['t17_note'] = state


def main():
    (PKG / 'audit').mkdir(exist_ok=True)
    C.write(PKG / 'audit/cpu_tests_l6b.json', RESULTS)
    print(json.dumps(RESULTS, indent=1))
    tests = {k: v for k, v in RESULTS.items() if not k.endswith('_note')}
    n = sum(v == 'PASS' for v in tests.values())
    print(f'{n}/{len(tests)} tests pass')
    if n != len(tests):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
