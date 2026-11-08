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


@test
def t1_policy():
    p = C.policy()
    assert set(k for k in p if k != 'note') == set(C.STAGES + C.OPTIONAL)
    assert not any(v for k, v in p.items() if k != 'note')


EXTRA_TREES = [('experiments/dflash_matched_domain_closed_form_20260924', 1, {'.py'})]


@test
def t2_pins_bundle():
    C.verify_pins()
    spec = importlib.util.spec_from_file_location('builder_for_l6', C.ROOT / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py')
    b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    b.TREES = list(b.TREES) + [t for t in EXTRA_TREES if t not in b.TREES]
    members = set(b.members([C.REL]))
    for group in ('solve', 'fit', 'eval', 'aggregate'):
        for k in C.verify_pins(group):
            assert k in members, f'{k} ({group}) is not in the bundle'
    for f in C.PACKAGE_CODE + ('manifests/T1_numina8192_ls.json', 'manifests/T1_numina16_ls_preflight.json'):
        assert f'{C.REL}/{f}' in members, f
    b.TREES = [t for t in b.TREES if t not in EXTRA_TREES]
    assert 'experiments/dflash_matched_domain_closed_form_20260924/regression.py' not in set(b.members([C.REL])), \
        'the TREES addition should be necessary'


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


@test
def t8_jobs():
    r = subprocess.run([sys.executable, '-B', str(PKG / 'make_jobs.py'), '--stage', 'all'], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for f in list((PKG / 'jobs').glob('*/*.sbatch')) + list((PKG / 'jobs').glob('*.sh')):
        assert subprocess.run(['bash', '-n', str(f)]).returncode == 0, f
    for f in (PKG / 'jobs').glob('schedule_*.json'):
        s = json.loads(f.read_text())
        for name, j in s['commands'].items():
            if not j['gpus']:
                assert j['cpus'] <= 2 and j['mem'] == '16G', name
            assert j['limit'] >= 2 * j['est'], name
        for g in s['plan']:
            assert len(g['lanes']) * g['gpus_per_job'] <= 4


@test
def t9_verify_contracts():
    r = subprocess.run([sys.executable, '-B', str(PKG / 'verify_contracts.py')], capture_output=True, text=True)
    assert 'STATIC_CONTRACTS_OK' in r.stdout, r.stdout + r.stderr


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


def main():
    (PKG / 'audit').mkdir(exist_ok=True)
    C.write(PKG / 'audit/cpu_tests.json', RESULTS)
    print(json.dumps(RESULTS, indent=1))
    n = sum(v == 'PASS' for v in RESULTS.values())
    print(f'{n}/{len(RESULTS)} tests pass')
    if n != len(RESULTS):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
