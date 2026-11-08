#!/usr/bin/env python3
"""Stage-2 binding (CPU, local; gate G7, after the stage-1 dev selection). Writes validation/s2_binding.json.

  python3 -B l1b_bind.py

Binds each stage-2 method's dev-selected LR per target, exactly as L45's bind_l1.py binds L1's LRs for L4:
  mapsdelta_r180, mapsdelta_r384 -> this package's selection.json (stage-1 dev selection, L1's rule)
  body_r16, body_r64             -> L1's selection.json (pinned SHA-256; L1 gate G7)
and records the SHA-256 of both selection files (the aggregate refuses if either changes later). Also binds the
L1 test keys/values used as stage-2 endpoints and denominators (L1 validation/test_plan.json, results.json; pinned).
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1b import L1, DOMAINS, S2_KINDS, DELTA_KINDS, read, sha, write, verify_pins, require  # noqa: E402


def main():
    verify_pins(('l1_node', 'l1_local'))
    ours = require(PKG / 'selection.json', 'run l1b_select.py first (gate G4)')
    l1 = read(L1 / 'selection.json')
    lr = {k: {d: (ours if k in DELTA_KINDS else l1)['chosen'][k][d] for d in DOMAINS} for k in S2_KINDS}
    write(PKG / 'validation/s2_binding.json', dict(lr=lr, l1b_selection_sha256=sha(PKG / 'selection.json'),
                                                  l1_selection_sha256=sha(L1 / 'selection.json'),
                                                  l1_test_plan_sha256=sha(L1 / 'validation/test_plan.json'),
                                                  l1_results_sha256=sha(L1 / 'results.json')))
    for k in S2_KINDS:
        print(k, lr[k])
    print('S2 BOUND')


if __name__ == '__main__':
    main()
