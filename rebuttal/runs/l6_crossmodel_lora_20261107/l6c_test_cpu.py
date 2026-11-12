#!/usr/bin/env python3
"""L6c CPU tests (README Amendment A4). Writes audit/cpu_tests_l6c.json.

C1 policy: execution_policy_l6c.json holds exactly the five L6c flags; guard refuses a false flag / no Slurm allocation
C2 apply_arm_xavier_map on a scaled-down drafter built by the paper's Interface (Xavier init): LoRA + fc.W trainable, FP32,
   W unchanged at the paper init; PEFT freezes W, so W is re-enabled after the injection; the loop's single AdamW group
   holds W and the LoRA; an Interface built with the rectangular identity is refused
C3 gradients: the LoRA and W both receive gradient
C4 the arm equals L6b rectid_map except the init: the same module code path (apply_arm_rectid(…, True)) applied to an
   identity-built drafter gives the same trainable-parameter names/shapes/dtypes
C5 wiring: arm/cell registry disjoint from L6/L6b, contracts distinct, l6c_fit argument handling, setup refuses with the
   flag false, l6c_eval translate/guard/code map (= L6's + exactly two entries), audit helpers recognise L6c contracts
C6 selection rule = select_lr.choose (reproduces L6b's frozen selection)
C7 rendering into a temporary directory: preflight / fit / dev stages, both the L6 bundle and the overlay extracted, logs dir
"""
import importlib.util
import json
import sys
import tempfile
import traceback
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import common_l6b as B  # noqa: E402
import common_l6c as X  # noqa: E402

RESULTS = {}


def test(fn):
    try:
        fn(); RESULTS[fn.__name__] = 'PASS'
    except Exception:
        RESULTS[fn.__name__] = 'FAIL'; traceback.print_exc()
    return fn


def tiny_draft(ds=16, dt=24, hidden=16, inter=40, heads=32, kv=8, layers=2):
    """test_cpu.tiny_draft (copied: importing test_cpu would run its whole suite), Interface kept in FP32."""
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
    # as in the paper's assets.load_training: the drafter is BF16 and the Interface is built AFTER it, in FP32 (initial,
    # fusion buffers and W stay FP32); test_cpu.tiny_draft casts the Interface too, which only an exact init survives
    d.fc = Interface(d.fc.fusion.to(torch.bfloat16), dt, 'fivew')
    d.requires_grad_(False); d.fc.W.requires_grad_(True)
    expected = layers * (2 * (hidden + heads) + 2 * (hidden + kv) + 3 * (hidden + inter))
    return d, expected


def local_peft_shim():
    """= test_cpu.local_peft_shim (local torchao/peft pairing only; node08 has no conflict)."""
    import peft  # noqa: F401
    for name, mod in list(sys.modules.items()):
        if name.startswith('peft') and hasattr(mod, 'is_torchao_available'):
            mod.is_torchao_available = lambda: False


def paper_initial_maps():
    sys.path.insert(0, str(C.OLD))
    import interfaces
    return interfaces


@test
def c1_policy():
    p = X.policy()
    assert set(k for k in p if k != 'note') == set(X.STAGES)
    import os
    saved = os.environ.pop('SLURM_JOB_ID', None)
    try:
        for s in X.STAGES:
            try:
                X.guard(s); raise AssertionError('guard passed')
            except RuntimeError as e:
                assert ('is false' in str(e)) or ('Slurm' in str(e))
    finally:
        if saved is not None:
            os.environ['SLURM_JOB_ID'] = saved


@test
def c2_apply_arm():
    import torch
    import l6c_fit
    local_peft_shim()
    from peft import LoraConfig, inject_adapter_in_model
    interfaces = paper_initial_maps()
    torch.manual_seed(0)
    d, per_rank = tiny_draft()
    w0 = d.fc.W.detach().clone()
    assert torch.equal(w0, interfaces.initial_maps(16, 24))
    n_lora, n_map = l6c_fit.apply_arm_xavier_map(d, interfaces.initial_maps)
    assert (n_lora, n_map) == (C.LORA['r'] * per_rank, d.fc.W.numel()) and d.fc.W.requires_grad and d.fc.W.dtype == torch.float32
    assert torch.equal(d.fc.W.detach(), w0)
    names = [n for n, p in d.named_parameters() if p.requires_grad]
    assert [n for n in names if '.lora_' not in n] == ['fc.W']
    opt = torch.optim.AdamW([p for p in d.parameters() if p.requires_grad], lr=1e-3, weight_decay=0)
    assert len(opt.param_groups) == 1 and any(p is d.fc.W for p in opt.param_groups[0]['params'])
    d3, _ = tiny_draft()
    inject_adapter_in_model(LoraConfig(**C.LORA), d3)
    assert not d3.fc.W.requires_grad                         # PEFT freezes W: the re-enable is necessary
    idm = B.identity_initializer()
    original = interfaces.initial_maps
    interfaces.initial_maps = idm
    try:
        d4, _ = tiny_draft()
    finally:
        interfaces.initial_maps = original
    try:
        l6c_fit.apply_arm_xavier_map(d4, interfaces.initial_maps); raise AssertionError('identity init accepted')
    except AssertionError as e:
        assert 'Xavier' in str(e)
    assert X.ARMS['xavier_map_r128_lr1e-3']['trainable_parameters'] == 89_128_960 == \
        B.ARMS['rectid_map_r128_lr1e-3']['trainable_parameters']


@test
def c3_gradients():
    import torch
    import l6c_fit
    local_peft_shim()
    interfaces = paper_initial_maps()
    torch.manual_seed(0)
    d, _ = tiny_draft()
    d = d.float()
    l6c_fit.apply_arm_xavier_map(d, interfaces.initial_maps)
    for n, p in d.named_parameters():
        if 'lora_B' in n:
            with torch.no_grad():
                p.normal_()
    h = d.fc(torch.randn(3, 5 * d.fc.dt))
    (d.layers[0].self_attn.q_proj(h).sum() + d.layers[1].mlp.up_proj(h).sum()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in d.named_parameters() if '.lora_' in n)
    assert d.fc.W.grad is not None and d.fc.W.grad.abs().sum() > 0


@test
def c4_same_as_rectid_map_except_init():
    import torch
    import l6b_fit
    import l6c_fit
    local_peft_shim()
    interfaces = paper_initial_maps()
    torch.manual_seed(0)
    d, _ = tiny_draft()
    l6c_fit.apply_arm_xavier_map(d, interfaces.initial_maps)
    idm = B.identity_initializer()
    original = interfaces.initial_maps
    interfaces.initial_maps = idm
    try:
        e, _ = tiny_draft()
    finally:
        interfaces.initial_maps = original
    l6b_fit.apply_arm_rectid(e, idm, True)
    sig = lambda m: [(n, tuple(p.shape), p.dtype, p.requires_grad) for n, p in m.named_parameters()]  # noqa: E731
    assert sig(d) == sig(e)
    a, b = dict(X.ARMS['xavier_map_r128_lr1e-3']), dict(B.ARMS['rectid_map_r128_lr1e-3'])
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    assert diff == ['arm', 'cell', 'initialization', 'interface'], diff
    for k in ('lr', 'loss', 'anchors', 'epochs', 'examples', 'lora', 'trainer', 'template', 'optimizer', 'trainable_parameters',
              'map_trainable'):
        assert a[k] == b[k], k


@test
def c5_wiring():
    cells = {v['cell'] for v in X.ARMS.values()}
    assert len(cells) == 2 and not cells & ({v['cell'] for v in C.ARMS.values()} | {v['cell'] for v in B.ARMS.values()})
    assert not set(X.ARMS) & (set(C.ARMS) | set(B.ARMS))
    assert len({X.arm_contract(a, 'k') for a in X.ARMS}) == 2
    import l6c_fit
    sys.argv = ['l6c_fit.py', '--arm', 'xavier_map_r128_lr1e-3', '--preflight']
    assert l6c_fit.parse() == ('xavier_map_r128_lr1e-3', True)
    for argv in (['--arm', 'rectid_map_r128_lr1e-3'], ['--arm', 'xavier_map_r128_lr1e-4', '--x']):
        sys.argv = ['l6c_fit.py'] + argv
        try:
            l6c_fit.parse(); raise AssertionError(argv)
        except SystemExit:
            pass
    try:
        l6c_fit.setup('xavier_map_r128_lr1e-4', True); raise AssertionError('setup passed with the flag false')
    except RuntimeError as e:
        assert 'l6c_fit_preflight_authorized is false' in str(e)
    spec = importlib.util.spec_from_file_location('l6c_eval_test', PKG / 'l6c_eval.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    assert m.canonical.execution_guard is m.execution_guard and m.canonical.source_hashes is m.source_hashes
    out, cohort = m.translate(['--arm', 'xavier_map_r128_lr1e-3', '--task', 'chat', '--timing-pass', '0'])
    assert out[out.index('--checkpoint') + 1] == X.checkpoint_rel('xavier_map_r128_lr1e-3') and cohort == 'confirmation'
    out, cohort = m.translate(['--arm', 'xavier_map_r128_lr1e-4', '--task', 'gsm', '--cohort', 'dev'])
    assert cohort == 'dev' and out[-2:] == ['--workers', '4']
    out, _ = m.translate(['--arm', 'xavier_map_r128_lr1e-4', '--task', 'math', '--preflight'])
    assert out[out.index('--checkpoint') + 1].startswith(f'{C.REL}/validation_fits/T1_l6c_') and out[-1] == '--preflight'
    for bad in (['--arm', 'xavier_map_r128_lr1e-3', '--task', 'math', '--preflight'], ['--arm', 'native', '--task', 'math'],
                ['--arm', 'xavier_map_r128_lr1e-4', '--task', 'math', '--timing-pass', '1'], ['--arm', 'rectid_map_r128_lr1e-3', '--task', 'math']):
        try:
            m.translate(bad); raise AssertionError(bad)
        except SystemExit:
            pass
    code = m.source_hashes()
    l6part = {k: v for k, v in code.items() if k.startswith('l6/')}
    assert set(X.source_entries()) <= set(l6part) and {f'l6/{n}' for n in ('l6_eval.py', 'common_l6.py')} <= set(l6part)
    import audit
    import l6c_audit
    tmpl = C.read(PKG / 'validation/eval_templates.json')['templates']
    for t in C.TASKS:
        assert {k: v for k, v in code.items() if not k.startswith('l6/')} == {k: v for k, v in tmpl[t]['code'].items() if not k.startswith('l6/')}
        c = dict(tmpl[t], code=dict(tmpl[t]['code'], **X.source_entries()), checkpoint_sha='x')
        f, cd = audit.contract_diff(c, tmpl[t])
        assert f == ['checkpoint_sha'] and set(cd) == l6c_audit.L6C_CODE and l6c_audit.is_l6c(c) and not audit.is_l6b(c)


@test
def c6_selection():
    import select_lr
    sb = C.read(B.SELECTION)
    gm = sb['geometric_mean_tau']
    assert {i: select_lr.choose(gm, B.arm_of(i, 1e-4), B.arm_of(i, 1e-3)) for i in B.INTERFACES} == sb['selected']
    import l6c_select_lr  # noqa: F401  (imports cleanly)


@test
def c7_render():
    import subprocess
    tmp = Path(tempfile.mkdtemp())
    for stage in ('l6c_preflight', 'l6c_fit', 'l6c_dev'):
        r = subprocess.run([sys.executable, '-B', str(PKG / 'l6c_make_jobs.py'), '--stage', stage, '--overlay', 'l6c_overlay_test.tar',
                            '--root', str(tmp)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    files = sorted(tmp.rglob('*.sbatch'))
    assert len(files) == 3 + 4 + 8, len(files)
    for f in files:
        s = f.read_text()
        assert C.BUNDLE in s and '/home/yashas.kotre/spec_decode/rebuttal/l6c_overlay_test.tar' in s
        assert '--output=/home/yashas.kotre/spec_decode/rebuttal/logs/' in s and 'account=priyesh.shukla' in s
        assert '--nodelist=node08' in s
    fit = (tmp / 'l6c_fit/c_fit_xavier_map_r128_lr1e-3.sbatch').read_text()
    assert '--gres=gpu:2' in fit and 'l6c_fit.py --arm xavier_map_r128_lr1e-3' in fit and '--role fit' in fit
    r = subprocess.run([sys.executable, '-B', str(PKG / 'l6c_make_jobs.py'), '--stage', 'l6c_fit', '--overlay', 'x.tar',
                        '--root', str(tmp)], capture_output=True, text=True)
    assert r.returncode != 0 and 'never replaced' in (r.stderr + r.stdout)


def main():
    C.write(PKG / 'audit/cpu_tests_l6c.json', RESULTS)
    print(json.dumps(RESULTS, indent=1))
    n = sum(v == 'PASS' for v in RESULTS.values())
    print(f'{n}/{len(RESULTS)} tests pass')
    if n != len(RESULTS):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
