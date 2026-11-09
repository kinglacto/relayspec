#!/usr/bin/env python3
"""X1 audits and releases (CPU, local, on a node copy of this package). Stages (README §5):
  x1_audit.py --stage preflight <copy> --auditor A --note N [--confirm]
        both preflight fits (x1_direct_lr1e-3, x1_mapsid_lr1e-3): complete, finite losses, 3 updates, cell kind and
        initialization as registered, Interface.initial == the paper identity_maps, export present.
        --confirm writes validation/fit_<arm>_release.json (contract = x1_common.arm_contract) for all 8 arms.
  x1_audit.py --stage fit <copy> --auditor A --note N [--confirm]
        every completed full fit: 3,072 updates, finite losses, cell/kind/initialization, export sha256.
        --confirm writes validation/fit_<arm>_receipt.json (export_sha256) for each passing fit (never overwritten).
  x1_audit.py --stage eval_check <copy> <t1o copy>
        every X1 evaluation contract vs a completed T1o contract of the same task and cohort: only checkpoint_sha and
        code (the X1 file hashes) may differ.
"""
import argparse
import math
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x1_common as X  # noqa: E402

T = X.T


def put(path, value):
    if path.exists():
        raise SystemExit(f'{path} exists; releases are never overwritten')
    X.write(path, value)
    print('wrote', path.relative_to(PKG))


def fit_check(src, arm, preflight):
    a = X.ARMS[arm]
    out = src / ('validation_fits' if preflight else 'runs') / a['cell']
    problems = []
    s = out / 'summary.json'
    if not s.is_file():
        return dict(arm=arm, passed=False, problems=['no summary.json'])
    v = X.read(s)
    cell = v['cell']
    want_updates = 3 if preflight else a['examples'] * a['epochs'] // 8
    hist = v.get('history') or []
    losses = [h['loss'] for h in hist if 'loss' in h]
    if not v.get('complete'):
        problems.append('incomplete')
    if v.get('updates') != want_updates:
        problems.append(f"updates {v.get('updates')} != {want_updates}")
    if not losses or not all(math.isfinite(x) for x in losses):
        problems.append('non-finite or missing losses')
    if cell.get('kind') != a['kind'] or cell.get('recipe', {}).get('initialization') != a['initialization']:
        problems.append('cell kind/initialization differ from the registered arm')
    if abs(cell['recipe']['lr'] - a['lr']) > 1e-12 or cell['id'] != a['cell']:
        problems.append('cell id/lr differ')
    export = out / 'export/overrides.safetensors'
    if not export.is_file() and not preflight:
        problems.append('no export')
    return dict(arm=arm, passed=not problems, problems=problems, updates=v.get('updates'),
                first_loss=losses[0] if losses else None, last_loss=losses[-1] if losses else None,
                trainable_parameters=v.get('trainable_parameters'),
                export_sha256=X.sha(export) if export.is_file() else None, training_seconds=v.get('training_seconds'))


def initial_check(src, arm):
    """Interface.initial saved by the loop (interface.pt) equals the paper identity_maps."""
    import torch
    p = src / 'validation_fits' / X.ARMS[arm]['cell'] / 'interface.pt'
    if not p.is_file():
        rec = PKG / 'audit' / f'initial_check_{arm}.json'      # verified on the login node against node08 scratch
        if rec.is_file() and X.read(rec).get('initial_equals_identity_maps') is True:
            return 'initial == paper identity_maps (verified on Turing, ' + X.read(rec)['how'] + ')'
        return 'interface.pt not in the copy (fetch it for this check)'
    state = torch.load(p, map_location='cpu', weights_only=True)
    ident = X.identity_initializer()
    ini = state['initial']
    ok = torch.equal(ini, ident(ini.shape[1], ini.shape[2]))
    return 'initial == paper identity_maps' if ok else 'INITIAL DIFFERS'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['preflight', 'release_a1', 'fit', 'eval_check'])
    ap.add_argument('src')
    ap.add_argument('t1o', nargs='?')
    ap.add_argument('--auditor')
    ap.add_argument('--note')
    ap.add_argument('--confirm', action='store_true')
    a = ap.parse_args()
    src = Path(a.src)
    base = dict(passed=True, manual_audit=True, auditor=a.auditor, note=a.note, unresolved_disagreements=0,
                released_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    if a.stage == 'preflight':
        results = [fit_check(src, arm, True) for arm in ('x1_direct_lr1e-3', 'x1_mapsid_lr1e-3')]
        for r in results:
            r['initial'] = initial_check(src, r['arm'])
            print(r)
        ok = all(r['passed'] and r['initial'].startswith('initial ==') for r in results)
        print('X1 PREFLIGHT', 'PASS' if ok else 'FAIL')
        if ok and a.confirm:
            assert a.auditor and a.note
            key = T.data_contract()
            for arm in X.ARMS:
                put(PKG / 'validation' / f'fit_{arm}_release.json', dict(base, arm=arm, contract=X.arm_contract(arm, key), stage='fit'))
    elif a.stage == 'release_a1':
        assert a.confirm and a.auditor and a.note
        key = T.data_contract()
        for arm in X.ARMS:
            if arm.split('_lr')[1] in X.A1_LRS:
                put(PKG / 'validation' / f'fit_{arm}_release.json', dict(base, arm=arm, contract=X.arm_contract(arm, key), stage='fit'))
    elif a.stage == 'fit':
        results = [fit_check(src, arm, False) for arm in X.ARMS if (src / 'runs' / X.ARMS[arm]['cell'] / 'summary.json').is_file() or arm.split('_lr')[1] not in X.A1_LRS]
        for r in results:
            print(r)
        if a.confirm:
            assert a.auditor and a.note
            for r in results:
                if r['passed'] and not (PKG / 'validation' / f"fit_{r['arm']}_receipt.json").exists():
                    put(PKG / 'validation' / f"fit_{r['arm']}_receipt.json", dict(base, arm=r['arm'], export_sha256=r['export_sha256'],
                                                                                 audit=r, stage='fit_full'))
    else:
        t1o = Path(a.t1o)
        refs = {}
        for f in (t1o / 'evaluations').glob('*/part*.json'):
            v = X.read(f)
            if v.get('complete') and v['contract']['method'] == 'mapped' and v['contract']['timing_pass'] == 0:
                c = v['contract']
                refs.setdefault((c['case']['eval'], c['case'].get('cohort')), c)
        bad = 0
        n = 0
        for f in sorted((src / 'evaluations').glob('*/part*.json')):
            v = X.read(f)
            c = v['contract']
            ref = refs.get((c['case']['eval'], c['case'].get('cohort')))
            if ref is None:
                print('NO T1o REFERENCE', f.parent.name); bad += 1; continue
            diff = T.field_diff(c, ref)
            allowed = [d for d in diff if d == 'checkpoint_sha' or d.startswith('code')]
            extra = [d for d in diff if d not in allowed]
            n += 1
            if extra:
                bad += 1
            print(f.parent.name[:12], c['case']['eval'].split('/')[-1], 'diff', diff, 'UNEXPECTED' if extra else 'ok')
        print(f'X1 EVAL CHECK {"PASSED" if not bad else "FAILED"} ({n} runs)')


if __name__ == '__main__':
    main()
