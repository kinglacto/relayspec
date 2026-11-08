#!/usr/bin/env python3
"""Node-side prerequisite check, run by every L6 job right after bundle extraction and UNDER the extraction lock, with
retries (a concurrent re-extraction of another package's bundle briefly removes files). CPU only; reads, writes nothing.

  python rebuttal/runs/l6_crossmodel_lora_20261107/node_check.py --role {solve,fit,export,eval} [--checkpoint <rel>]

all roles : the reused sources of the role's group have their pinned SHA-256.
solve/fit : t1o's S2 release (G1b) is passed + manually audited; the T1 cohort file has its pinned SHA-256 and its first
            8,192 IDs are exactly the solve manifest's IDs (= the records the t1_sweep loop's Cache(c, 8192) trains on);
            every one of those records exists in the t1o half cache (solve) / dense cache (fit) under p2digest(id).pt.
eval      : the checkpoint (if given) exists (evaluate.py hashes it into the contract; the audited release binds it).
L6b (README Amendment A3): l6b_fit = fit + the paper initializer pin; l6b_export = the fit-group pins + the initializer and
L1's pre-A3 export_index.py (the bytes of L6's pin; L1's current export_index.py was edited by L1 A3, so role export
would refuse it).
"""
import argparse
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402

GROUP = {'solve': 'solve', 'fit': 'fit', 'export': 'export', 'eval': 'eval', 'l6b_fit': 'fit', 'l6b_export': 'fit'}


def check(role, checkpoint):
    C.verify_pins(GROUP[role])
    if role.startswith('l6b_'):
        import common_l6b as B
        B.verify_pins('export' if role == 'l6b_export' else 'fit')
    if role in ('solve', 'fit', 'l6b_fit'):
        C.t1o_data_contract()
        assert C.sha(C.COHORT) == C.COHORT_SHA256, 'T1 cohort file changed'
        rows = C.read(C.COHORT)['rows'][:C.N_TRAIN]
        ids = [r['id'] for r in C.read(C.ROOT / C.SOLVE_MANIFEST)['items']]
        assert [r['id'] for r in rows] == ids, 'solve manifest order differs from the cohort order'
        folder = C.HALF if role == 'solve' else C.DENSE
        missing = [i for i in ids if not (folder / f'{C.p2digest(i)}.pt').is_file()]
        assert not missing, f'{len(missing)} records missing in {folder}'
    if role == 'eval' and checkpoint:
        assert (C.ROOT / checkpoint).is_file(), checkpoint


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--role', choices=sorted(GROUP), required=True)
    ap.add_argument('--checkpoint')
    a = ap.parse_args()
    for attempt in range(4):
        try:
            check(a.role, a.checkpoint); print('NODE_CHECK_OK', a.role); return
        except (AssertionError, FileNotFoundError, RuntimeError, KeyError) as e:
            if attempt == 3:
                raise SystemExit(f'node check failed: {e!r}')
            time.sleep(10)


if __name__ == '__main__':
    main()
