#!/usr/bin/env python3
"""L7 CPU tests (local; no GPU, no Turing). Writes audit/cpu_tests.json.   python3 -B test_cpu.py

T1  policy: every flag false; keys known
T2  pins (sources, compat tree, paper records) + bundle members with the README TREES additions (and their necessity)
T3  capture wrapper: exactly two location substitutions; the substituted capture compiles
T4  trainer wrapper: maps = two location substitutions only; LoRA = + eight; every target exactly once; both compile; the
    O2 LR transform changes exactly the three 1e-4 literals and back-substitution gives the substituted source's AST
T5  LoRA helpers on a full-width EAGLE-3-shaped midlayer (CPU, BF16): only midlayer LoRA trains, count = r * 65,024,
    fc frozen, FP32; L7_MERGE equals base + 2 B A within L1's FP32 bound (a corrupted merge fails); L7_SAVE/L7_COUNT
T6  evaluator wrapper: the outer substitutions, then the real paper wrapper's replacement chain, then the inner
    substitution applies exactly once (captured before exec); L7_LOAD on a toy module == fc-only copy for a maps-like
    export and loads a midlayer change the fc-only copy ignores
T7  sources builder on 4,096 synthetic L1-format records: E2 order, manifest-length cut, 128 x 32 shards; a wrong prompt
    hash is refused
T8  jobs: every stage/part renders; bash -n; CPU jobs <= 2 CPUs/16G; laned GPU concurrency <= 4; limits >= 2x estimates
T9  verify_contracts static part passes
T10 metrics: Table 13 throughput/tau and the saved unadapted control reproduce from the paper's own records
"""
import ast
import importlib.util
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l7 as C  # noqa: E402

RESULTS = {}
EXTRA_TREES = [
    ('experiments/phase1_eagle_auf_20260916', 1, {'.py'}),
    ('experiments/phase1_extensions_20260916', 1, {'.py'}),
    ('experiments/dflash_extensions_20260916', 1, {'.py'}),
    ('experiments/dflash_reconstruction_20260913', 1, {'.py'}),
    ('experiments/dflash_ready_20260913/setup', 1, {'.json'}),
    ('experiments/dflash_ready_20260913', 1, {'.sh'}),
    ('experiments/dflash_ready_20260913/compat/EAGLE', None, {'.py'}),
]


def test(fn):
    try:
        fn(); RESULTS[fn.__name__] = 'PASS'
    except Exception:
        RESULTS[fn.__name__] = 'FAIL'; traceback.print_exc()
    return fn


def local_peft_shim():
    """Local-environment shim only (torchao 0.15 next to peft 0.20 on this workstation makes peft's optional torchao
    dispatcher raise during injection). node08's EAGLE venv has peft 0.15.2 and no such conflict."""
    import peft  # noqa: F401
    for name, mod in list(sys.modules.items()):
        if name.startswith('peft') and hasattr(mod, 'is_torchao_available'):
            mod.is_torchao_available = lambda: False


@test
def t1_policy():
    p = C.policy()
    assert set(k for k in p if k != 'note') == set(C.STAGES + C.OPTIONAL) and not any(v for k, v in p.items() if k != 'note')


@test
def t2_pins_bundle():
    C.verify_pins(local=True)
    spec = importlib.util.spec_from_file_location('builder_for_l7', C.ROOT / 'rebuttal/runs/node_stage_20261106/build_code_bundle.py')
    b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    base = list(b.TREES)
    b.TREES = base + [t for t in EXTRA_TREES if t not in base]
    members = set(b.members([C.REL]))
    for group in ('capture', 'train', 'eval', 'stage'):
        for k in C.verify_pins(group):
            assert k in members, k
    assert all(k in members for k in C.compat_tree()), 'compat tree incomplete'
    for f in C.PACKAGE_CODE + ('execution_policy.json', 'data/reference/eagle3_qwen3_4b_config.json'):
        assert f'{C.REL}/{f}' in members, f
    b.TREES = base
    missing = [k for k in C.PINS if k not in set(b.members([C.REL]))]
    assert missing, 'the TREES additions should be necessary'


@test
def t3_capture_wrapper():
    import l7_capture
    s = l7_capture.substituted_source()
    assert 'R=L7_CAPTURE' in s and "dflash_decay32_20260912/features" not in s
    compile(s, str(l7_capture.SOURCE), 'exec')


@test
def t4_train_wrapper():
    import l7_train
    src = l7_train.SOURCE.read_text()
    for old, _ in l7_train.LOCATION + l7_train.LORA:
        assert src.count(old) == 1, old
    m, lo = l7_train.substituted_source('maps'), l7_train.substituted_source('lora')
    assert 'L7_BUILD' not in m and 'Maps(draft.fc.weight)' in m and lo.count('L7_') >= 10
    l7_train.compiled('maps', 1e-4); l7_train.compiled('lora', 1e-4); l7_train.compiled('lora', 3e-4)
    t = l7_train._LR(); new = ast.fix_missing_locations(t.visit(ast.parse(lo)))
    assert len(t.lines) == 3

    class Back(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(ast.Constant(1e-4), node) if node.id == 'LR' else node
    assert ast.dump(Back().visit(new)) == ast.dump(ast.parse(lo))


def eagle_like(hidden=2560, q=4096, kv=1024, inter=9728):
    import torch
    from torch import nn
    d = nn.Module()
    d.midlayer = nn.Module(); d.midlayer.self_attn = nn.Module(); d.midlayer.mlp = nn.Module()
    a, m = d.midlayer.self_attn, d.midlayer.mlp
    a.q_proj, a.k_proj, a.v_proj = nn.Linear(2 * hidden, q, bias=False), nn.Linear(2 * hidden, kv, bias=False), nn.Linear(2 * hidden, kv, bias=False)
    a.o_proj = nn.Linear(q, hidden, bias=False)
    m.gate_proj, m.up_proj, m.down_proj = nn.Linear(hidden, inter, bias=False), nn.Linear(hidden, inter, bias=False), nn.Linear(inter, hidden, bias=False)
    d.fc = nn.Linear(3 * hidden, hidden, bias=False); d.lm_head = nn.Linear(hidden, 64, bias=False)
    d = d.to(torch.bfloat16); d.requires_grad_(False)
    return d


@test
def t5_lora_helpers():
    import torch
    import l7_train
    local_peft_shim()
    torch.manual_seed(0)
    d = eagle_like()
    base = {k: v.detach().clone() for k, v in d.state_dict().items()}
    h = l7_train.lora_helpers('lora_r128')
    assert h['L7_BUILD'](d, None) is d.fc and h['L7_COUNT'](d) == 128 * C.LORA_PER_RANK == C.ARMS['lora_r128']['params']
    assert all(p.dtype == torch.float32 for p in h['L7_PARAMS'](d)) and not d.fc.weight.requires_grad
    with torch.no_grad():
        for p in h['L7_PARAMS'](d):
            p.add_(0.01 * torch.randn_like(p))   # non-zero B so that the merge is non-trivial
    state = {k.replace('.base_layer', ''): v for k, v in base.items()}
    h['L7_MERGE'](state, d)
    spec = importlib.util.spec_from_file_location('l1_ei7', C.ROOT / 'rebuttal/runs/l1_lora_sweep_20261107/export_index.py')
    ei = importlib.util.module_from_spec(spec); spec.loader.exec_module(ei)
    from peft.tuners.lora.layer import LoraLayer
    for name, mod in d.named_modules():
        if isinstance(mod, LoraLayer):
            A, B, W = mod.lora_A['default'].weight.double(), mod.lora_B['default'].weight.double(), base[name + '.weight'].double()
            exp, bound = W + 2.0 * (B @ A), ei.gamma(130) * (W.abs() + 2.0 * (B.abs() @ A.abs()))
            assert ei.compare(state[name + '.weight'], exp, bound)[0], name
            bad = state[name + '.weight'].clone(); bad.view(-1)[:bad.numel() // 50] *= 1.1
            assert not ei.compare(bad, exp, bound)[0]
    assert torch.equal(state['fc.weight'], base['fc.weight'])
    tmp = Path(tempfile.mkdtemp()); h['L7_SAVE'](d, tmp)
    saved = torch.load(tmp / 'adapter.pt', weights_only=True)
    assert saved['config'] == C.lora_config(128) and sum(v.numel() for v in saved['lora'].values()) == 128 * C.LORA_PER_RANK
    loss = sum((p.float() ** 2).sum() for p in h['L7_PARAMS'](d)); loss.backward()
    assert h['L7_GRAD_NORM'](d) > 0
    while str(PKG) in sys.path:
        sys.path.remove(str(PKG))
    sys.path.insert(0, str(PKG))


class _Stop(Exception):
    pass


@test
def t6_eval_wrapper():
    import torch
    import l7_evaluate as E
    captured = {}

    def capture(source):
        captured['inner'] = E.L7_INNER(source); raise _Stop

    g = {'__name__': '__main__', '__file__': str(E.OUTER), 'L7_E': Path(tempfile.mkdtemp()), 'L7_INNER': capture, 'L7_LOAD': E.L7_LOAD}
    try:
        exec(compile(E.outer_source(), str(E.OUTER), 'exec'), g)
    except _Stop:
        pass
    inner = captured['inner']
    assert 'L7_LOAD(model.ea_layer,state)' in inner and "fc.weight.data.copy_" not in inner
    assert "export=NEW_E/('gate' if a.preflight else 'runs')/d/'export'" in inner   # the paper wrapper's own replacement
    compile(inner, 'inner', 'exec')
    m = torch.nn.Module(); m.fc = torch.nn.Linear(4, 3, bias=False); m.mid = torch.nn.Linear(3, 3, bias=False)
    m.register_buffer('d2t', torch.arange(5))
    s0 = {k: v.clone() for k, v in m.state_dict().items()}
    export = dict(s0); export['fc.weight'] = torch.randn(3, 4)
    m.fc.weight.data.copy_(export['fc.weight']); paper = {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(s0); E.L7_LOAD(m, export)
    assert all(torch.equal(paper[k], v) for k, v in m.state_dict().items())
    lora_like = dict(export); lora_like['mid.weight'] = s0['mid.weight'] + 1
    m.load_state_dict(s0); m.fc.weight.data.copy_(lora_like['fc.weight']); assert torch.equal(m.mid.weight, s0['mid.weight'])
    m.load_state_dict(s0); E.L7_LOAD(m, lora_like); assert torch.equal(m.mid.weight, lora_like['mid.weight'])


@test
def t7_sources_builder():
    import torch
    import l7_sources
    tmp = Path(tempfile.mkdtemp()); items = []
    for k in range(4096):
        p = [1, 2, 3, k]; full = p + list(range(10, 10 + 5 + k % 3)) + ([0] * 4100 if k == 5 else [])
        rid = f'id{k:05d}'
        torch.save({'rows': [dict(group_id=rid, prompt_token_ids=p, output_ids=full[len(p):], full_ids=full)]}, tmp / f'{k}.pt')
        items.append(dict(id=rid, path=str(tmp / f'{k}.pt'), row=0, length=min(len(full), len(p) + 4096), prompt_hash=C.digest(p)))
    rows, truncated = l7_sources.rows_for('math', dict(items=items))
    assert truncated == 1 and len(rows[5]['full_ids']) == 4 + 4096 and [r['group_id'] for r in rows] == [i['id'] for i in items]
    items[7] = dict(items[7], prompt_hash='0' * 64)
    try:
        l7_sources.rows_for('math', dict(items=items)); raise AssertionError('wrong prompt hash accepted')
    except AssertionError as e:
        assert 'accepted' not in str(e)


@test
def t8_jobs():
    for stage in ('stage', 'gate1', 'capture', 'fitgate', 'fit', 'eval', 'o3_kicad_passes'):
        r = subprocess.run([sys.executable, '-B', str(PKG / 'make_jobs.py'), '--stage', stage, '--o1'], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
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
def t10_metrics():
    from audit import paper_pass0, stats
    s42 = C.read(C.ROOT / 'experiments/eagle_seed42_passes_20260925/summary.json')
    for d in ('math', 'nanocoder'):
        st = stats(paper_pass0(d))
        assert abs(st['tps'] - s42[d]['passes'][0]['request_tps']) < 1e-9 and abs(st['tau'] - s42[d]['tau_mean']) < 1e-12
    for d in C.DOMAINS:
        st = stats(C.read(C.ROOT / C.CONTROL[d])['rows'])
        assert abs(st['tps'] - C.TABLE13[d]['unadapted_tps']) < 0.005 and abs(st['tau'] - C.TABLE13[d]['tau_unadapted']) < 5e-4, (d, st)
        assert abs(s42[d]['request_tps_mean'] / st['tps'] - C.TABLE13[d]['ratio']) < 0.005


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
