#!/usr/bin/env python3
"""X5 CPU checks (local, before any GPU job). Writes audit/test_cpu.json.
 T1 every reused paper source has its pinned SHA-256 (x5_common.PINNED)
 T2 the 4 collector substitutions and the 1 bind substitution each occur exactly once; the substituted sources compile
 T3 the learning-rate transform hits exactly fit_lora.py lines 103, 119, 162, 203
 T4 arms at initialization, with the UNCHANGED 8B classes (MapProjection, FullDelta, extracted by AST from
    dflash_qwen8b_20260913/model.py and executed as-is) on a random BF16 fusion weight of the 8B shape 4096 x 20480:
    (a) trainable parameters 83,886,080 each; (b) exports merged() -> BF16 bit-identical between the arms and equal to
    F; (c) forward under BF16 autocast: not bit-identical (5 per-stream products summed vs 1 product), max |diff| reported
 T5 dev split: 64 dev ids per target, disjoint from subsets 43/44, the Table-2 eval prompts, the warmup file
 T6 S1 data: prompt_data byte-identical to the paper's; inventories carry the paper's selection contracts
 T7 x5_stage.py's EIGHT_B / PINNED_TYPES / fetch() are byte-identical to E9's stage_adapters.py; local_meta = E9's"""
import ast, json, sys, time
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x5_common as X  # noqa: E402
out = {}


def t1():
    X.verify(); return dict(pinned=len(X.PINNED))


def t2():
    import x5_s1, x5_bind
    compile(x5_s1.substituted_source(), 'cm', 'exec'); compile(x5_bind.substituted_source(), 'bs', 'exec')
    return dict(collector=len(x5_s1.SUBSTITUTIONS), bind=1)


def t3():
    import x5_fit
    x5_fit.lr_tree(); return dict(lines=x5_fit.LR_LINES)


def t4():
    import torch
    from torch import nn
    from torch.nn import functional as F
    src = (X.Q8 / 'model.py').read_text()
    tree = ast.parse(src)
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ('MapProjection', 'FullDelta')]
    assert len(cls) == 2
    ns = dict(torch=torch, nn=nn, F=F)
    exec(compile(ast.Module(body=cls, type_ignores=[]), str(X.Q8 / 'model.py'), 'exec'), ns)
    torch.manual_seed(0); torch.set_num_threads(16)
    W = (torch.randn(4096, 20480) * 0.02).to(torch.bfloat16)
    maps, delta = ns['MapProjection'](W, 0, False), ns['FullDelta'](W)
    pm, pd = sum(p.numel() for p in maps.parameters()), sum(p.numel() for p in delta.parameters())
    em, ed = maps.merged().detach().to(torch.bfloat16), delta.merged().detach().to(torch.bfloat16)
    export_identical = torch.equal(em, ed) and torch.equal(em, W)
    x = torch.randn(4, 20480).to(torch.bfloat16)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        ym, yd = maps(x), delta(x)
    diff = (ym.float() - yd.float()).abs()
    r = dict(params_maps=pm, params_delta=pd, export_bit_identical=export_identical, forward_bit_identical=bool(torch.equal(ym, yd)),
             forward_max_abs_diff=float(diff.max()), forward_max_abs=float(yd.float().abs().max()),
             forward_rel_l2=float((ym.float() - yd.float()).norm() / yd.float().norm()))
    assert pm == pd == X.PARAMS and export_identical
    return r


def t5():
    prov = X.read(PKG / 'data/dev/dev_provenance.json')
    E2 = X.ROOT / 'experiments/paper_expansion_20260919/prompt_data'; Q = X.ROOT / 'experiments/dflash_ready_20260913/setup/qwen8b_data'
    r = {}
    for d in X.DOMAINS:
        rows = X.read(X.ROOT / X.DEV[d]); dev = [x['group_id'] for x in rows[0::2]]
        assert len(rows) == 128 and dev == prov[d]['dev_group_ids'] and len(set(x['group_id'] for x in rows)) == 128
        assert X.sha(X.ROOT / X.DEV[d]) == prov[d]['file_sha256']
        used = set()
        for s in (43, 44):
            used |= {x['group_id'] for x in X.read(E2 / f'8b_{d}_subset{s}.json')['rows']}
        for n in ('eval', 'train'):
            used |= {x['group_id'] for x in X.read(Q / f'{d}_{n}.json')}
        assert not used & {x['group_id'] for x in rows}
        r[d] = dict(dev=len(dev), candidates=prov[d]['candidates'])
    return r


def t6():
    r = {}
    for d in X.DOMAINS:
        scope = X.SCOPES[d]
        for s in (43, 44):
            a = X.S1_DATA / f'prompt_data/{scope}_subset{s}.json'
            assert X.sha(a) == X.PINNED[f'experiments/paper_expansion_20260919/prompt_data/{scope}_subset{s}.json']
            inv = X.read(X.S1_DATA / f'cache_inventory/{scope}_subset{s}.json'); sel = X.read(a)
            assert inv['selection_contract'] == sel['contract']
            assert inv['missing_ids'] == (sorted(x['group_id'] for x in sel['rows']) if s == 43 else [])
        rv = X.read(X.S1_DATA / f'reuse/{scope}_empty_reuse.json')
        assert rv['inventory_sha256'] == {str(s): X.sha(X.S1_DATA / f'cache_inventory/{scope}_subset{s}.json') for s in (43, 44)}
        r[scope] = 'ok'
    return r


def t7():
    e9 = X.ROOT / 'rebuttal/runs/e9_new_targets_20261107'
    src, mine = (e9 / 'stage_adapters.py').read_text(), (PKG / 'x5_stage.py').read_text()
    for a, b in [('EIGHT_B = {', 'PINNED_TYPES = '), ('def fetch(', 'def put(')]:
        seg = src[src.index(a):src.index(b)].rstrip()
        assert mine.count(seg) == 1, a
    assert "PINNED_TYPES = {'.safetensors', '.bin', '.model', '.json', '.txt', '.jinja'}" in src and "PINNED_TYPES = {'.safetensors', '.bin', '.model', '.json', '.txt', '.jinja'}" in mine
    import x5_stage
    n = 0
    for rel, s in x5_stage.EIGHT_B.items():
        for name, want in s['local'].items():
            p = PKG / 'local_meta' / rel.split('model_staging/')[1] / name
            assert X.sha(p) == want == X.sha(e9 / 'local_meta' / rel.split('model_staging/')[1] / name); n += 1
    return dict(spec='identical', local_meta=n)


def main():
    ok = True
    for name, f in [('T1', t1), ('T2', t2), ('T3', t3), ('T4', t4), ('T5', t5), ('T6', t6), ('T7', t7)]:
        t = time.time()
        try:
            out[name] = dict(passed=True, result=f())
        except Exception as e:  # noqa: BLE001
            out[name] = dict(passed=False, error=repr(e)); ok = False
        print(name, out[name], f'{time.time() - t:.1f}s', flush=True)
    X.write(PKG / 'audit/test_cpu.json', dict(passed=ok, tests=out, package=X.package_hashes(), timestamp=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    print('X5 TEST_CPU', 'PASS' if ok else 'FAIL')


if __name__ == '__main__':
    main()
