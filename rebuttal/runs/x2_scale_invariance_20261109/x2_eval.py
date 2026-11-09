#!/usr/bin/env python3
"""X2 dev evaluation: L1's wrapper (l1_eval.py) and the canonical evaluator, UNCHANGED, on the L1 64-prompt dev split
(rows[0::2], --workers 2 --worker 0), greedy. Rebinds: HERE -> this package; guard -> X2 policy; release -> X2 gate (the
checkpoint is the export of a released X2 fit whose receipt sha256 matches); source_hashes -> + X2 files.
  x2_eval.py --arm <x2 arm>
"""
import sys
from pathlib import Path
PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import x2_common as X  # noqa: E402
import l1_eval as E  # noqa: E402  (imported, not run: its own argv handling is skipped)
canonical = E.canonical
STATE = {}


def require_release(path, key):
    r = X.read(PKG / 'validation' / f"fit_{STATE['arm']}_receipt.json")
    if not (r.get('passed') and r.get('manual_audit')) or r['export_sha256'] != X.sha(X.ROOT / X.export_rel(STATE['arm'])):
        raise RuntimeError('X2 checkpoint is not a released X2 fit')


E.SPLIT = 'dev'
canonical.HERE = PKG
canonical.execution_guard = lambda preflight=False: X.guard('x2_eval_dev_authorized')
canonical.require_release = require_release
canonical.source_hashes = lambda: dict(E.source_hashes(), **X.package_hashes())

if __name__ == '__main__':
    argv = sys.argv[1:]
    arm = argv[argv.index('--arm') + 1] if '--arm' in argv else None
    if arm not in X.ARMS or len(argv) != 2:
        raise SystemExit('usage: x2_eval.py --arm <x2 arm>')
    STATE['arm'] = arm
    import pinned
    pinned.verify('eval')
    sys.argv = ['evaluate.py', '--domain', X.ARMS[arm]['domain'], '--method', 'mapped', '--checkpoint', X.export_rel(arm),
                '--temperature', '0', '--timing-pass', '0', '--workers', '2', '--worker', '0']
    canonical.main()
