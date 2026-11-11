#!/usr/bin/env python3
"""CPU tests for X6 (run locally before any GPU job). Writes tests/cpu_test_result.json."""
import copy
import json
import random
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6 as X  # noqa: E402
import features_x6 as FX  # noqa: E402
import fit_x6  # noqa: E402
import audit_x6  # noqa: E402

RESULTS = []


def check(name, cond, detail=''):
    RESULTS.append(dict(test=name, passed=bool(cond), detail=str(detail)[:500]))
    print('PASS' if cond else 'FAIL', name, detail if not cond else '')


def main():
    import torch
    FX.phase2()
    import interfaces
    original_initial = interfaces.initial_maps
    # 1-2: seed shims
    for seed in (42, 43, 44):
        im, shim = fit_x6.seed_shims(interfaces, seed)
        a = im(32, 48, 42)
        b = original_initial(32, 48, seed)
        check(f'initial_maps shim seed {seed} == initial_maps(seed)', torch.equal(a, b))
        orders_shim, orders_ref = [], []
        for e in range(3):
            p = list(range(16384)); shim.Random(42 + e).shuffle(p); orders_shim.extend(p)
            q = list(range(16384)); random.Random(seed + e).shuffle(q); orders_ref.extend(q)
        check(f'shuffle shim seed {seed} == Random(seed+epoch)', orders_shim == orders_ref)
        check(f'audit expected_order seed {seed}', audit_x6.expected_order(16384, seed) == orders_ref)
    im42, shim42 = fit_x6.seed_shims(interfaces, 42)
    check('seed 42 full-size maps bit-identical to paper', torch.equal(im42(2560, 4096, 42), original_initial(2560, 4096, 42)))
    p = list(range(16384)); random.Random(42).shuffle(p)
    q = list(range(16384)); shim42.Random(42).shuffle(q)
    check('seed 42 order identical to paper', p == q)
    im43, _ = fit_x6.seed_shims(interfaces, 43)
    check('seed 43 maps differ from seed 42', not torch.equal(im43(32, 48, 42), original_initial(32, 48, 42)))
    try:
        im43(32, 48, 7)
        check('shim refuses non-paper seed argument', False)
    except RuntimeError:
        check('shim refuses non-paper seed argument', True)
    # 3: first-update loss and gradient with seed 42 through the shim == original, for every Eq. 5 mode
    import t1o_losses as L
    g = torch.Generator().manual_seed(0)
    ds, dt, B, P = 16, 24, 2, 7
    fusion = torch.randn(ds, 5 * ds, generator=g)
    x = torch.randn(B, P, 5 * dt, generator=g)
    y = torch.randn(B, P, 5 * ds, generator=g)
    mask = torch.ones(B, P); mask[1, 5:] = 0
    gain = torch.rand(ds, generator=g) + .5
    for mode in ('both', 'per_stream', 'fused'):
        L.install_eq5(mode)
        res = []
        for use_shim in (False, True):
            interfaces.initial_maps = im42 if use_shim else original_initial
            itf = interfaces.Interface(fusion, dt, 'fivew')
            rec = interfaces.Reconstruction(itf, gain, 1e-6)
            loss = rec(x, y, mask)
            loss.backward()
            res.append((loss.detach().clone(), itf.W.grad.clone()))
        interfaces.initial_maps = original_initial
        check(f'first-update loss bit-identical seed 42 ({mode})', torch.equal(res[0][0], res[1][0]), (res[0][0], res[1][0]))
        check(f'first-update grad bit-identical seed 42 ({mode})', torch.equal(res[0][1], res[1][1]))
    # 4: injected cell = paper cell with only id + rebuttal
    man = X.read(X.T.MSE25 / 'manifest.json')
    for arm in X.ARMS:
        base = next(f for f in man['fits'] if f['id'] == X.ARMS[arm]['base_cell'])
        cell = fit_x6.injected_cell(copy.deepcopy(man), arm)
        diff = sorted(k for k in set(cell) | set(base) if cell.get(k) != base.get(k))
        rdiff = sorted(k for k in set(cell['recipe']) | set(base['recipe']) if cell['recipe'].get(k) != base['recipe'].get(k))
        want = ['id', 'rebuttal'] if X.ARMS[arm]['examples'] == base['recipe']['examples'] else ['id', 'rebuttal', 'recipe']
        check(f'injected cell {arm} differs only in id/rebuttal(/examples)', diff == want and rdiff in ([], ['examples']), (diff, rdiff))
        check(f'{arm} updates rule 3n/8', X.updates(arm) == cell['recipe']['examples'] * cell['recipe']['epochs'] // 8)
    check('cells unique', len({a['cell'] for a in X.ARMS.values()}) == len(X.ARMS))
    # 5: contracts computable (pins + T1o data release present locally)
    for arm in X.ARMS:
        check(f'arm contract {arm}', len(X.arm_contract(arm)) == 64)
    for st in X.STAGE_CODE:
        check(f'stage contract {st}', len(X.stage_contract(st)) == 64)
    # 6: jobs
    jobs = sorted((PKG / 'jobs').glob('*.sbatch'))
    check('jobs rendered', len(jobs) >= 14, len(jobs))
    for j in jobs:
        r = subprocess.run(['bash', '-n', str(j)], capture_output=True, text=True)
        t = j.read_text()
        gpus = int(t.split('gpu:')[1].split()[0]) if 'gpu:' in t else 0
        node = 'node09' if j.stem.endswith('_n09') else 'node08'
        check(f'bash -n {j.name}', r.returncode == 0 and gpus <= 2 and f'--nodelist={node}' in t, r.stderr)
    # 7b: eval translation (fresh process: the canonical evaluate/common modules must not collide with phase2's)
    code = ("import sys,json; sys.path.insert(0,%r); import x6_eval, common_x6 as X; out={}\n"
            "for ck in X.checkpoints(): out[ck]=x6_eval.translate(['--ckpt',ck,'--task','math'])\n"
            "A=type('A',(),dict(pair='T1',task='code',method='mapped',size=None))()\n"
            "out['_case']=x6_eval.resolve_case(A); out['_file']=x6_eval.canonical.__file__; print(json.dumps(out))") % str(PKG)
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=str(X.ROOT))
    try:
        res = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        res = {}
        check('x6_eval import', False, r.stderr[-400:])
    for ck in X.checkpoints():
        argv = res.get(ck, [])
        ok = bool(argv) and argv[argv.index('--checkpoint') + 1] == X.checkpoints()[ck] and argv[-1] == '4'
        check(f'x6_eval translate {ck}', ok, argv)
    if res:
        check('x6_eval dev case + canonical evaluator', res['_case']['eval'] == X.T.DEV_FILES['code'] and
              res['_case']['cohort'] == X.T.DEV_MARKER and res['_file'].endswith('paper_expansion_20260919/evaluate.py'), res['_case'])
    # 7: S3 sequences receipt
    rc = X.read(PKG / 'data/s3_sequences_receipt.json')
    check('s3 sequences sha256', X.sha(PKG / 'data/s3_sequences.json') == rc['sha256'])
    ok = sum(r['passed'] for r in RESULTS)
    out = dict(passed=ok == len(RESULTS), n=len(RESULTS), ok=ok, results=RESULTS)
    (PKG / 'tests/cpu_test_result.json').write_text(json.dumps(out, indent=2) + '\n')
    print(f'{ok}/{len(RESULTS)}')


if __name__ == '__main__':
    main()
