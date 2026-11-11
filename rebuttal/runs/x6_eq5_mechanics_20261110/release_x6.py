#!/usr/bin/env python3
"""Manual release receipts (local, CPU). Requires the fetched machine audit to have passed; never overwrites a receipt.

  release_x6.py --stage preflight <copy> --auditor A --note N --confirm-zero-unresolved-disagreements
      -> validation/fit_<arm>_release.json for the 7 fit arms (contract = arm_contract(arm)),
         validation/s1_release.json, s3_capture_release.json (contract = stage_contract(stage))
  release_x6.py --stage s3_eval|s4_analysis <copy> ...   (after audit/fits_audit.json passed for the needed fits)
<copy> = local copy of the node package's audit/ directory (audit/*.json).
"""
import argparse
import datetime
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_x6 as X  # noqa: E402


def put(name, value):
    path = PKG / 'validation' / name
    if path.exists():
        raise SystemExit(f'{path} exists; receipts are never overwritten')
    X.write(path, value)
    print('wrote', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['preflight', 's3_eval', 's4_analysis'])
    ap.add_argument('src', type=Path)
    ap.add_argument('--auditor', required=True)
    ap.add_argument('--note', required=True)
    ap.add_argument('--confirm-zero-unresolved-disagreements', action='store_true', required=True)
    a = ap.parse_args()
    base = dict(passed=True, manual_audit=True, auditor=a.auditor, note=a.note, unresolved_disagreements=0,
                released_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if a.stage == 'preflight':
        audit = X.read(a.src / 'audit/preflight_audit.json')
        if not audit['passed']:
            raise SystemExit('preflight audit did not pass')
        for arm in X.ARMS:
            put(f'fit_{arm}_release.json', dict(base, stage='fit', arm=arm, contract=X.arm_contract(arm)))
        for st in ('s1', 's3_capture'):
            put(f'{st}_release.json', dict(base, stage=st, contract=X.stage_contract(st)))
    else:
        audit = X.read(a.src / 'audit/fits_audit.json')
        if not audit['passed']:
            raise SystemExit('fits audit did not pass')
        need = X.FIT_ARMS if a.stage == 's3_eval' else ('s4_perstream_s42',)
        missing = [k for k in need if audit['info'].get(k) == 'not present']
        if missing:
            raise SystemExit(f'fits not audited yet: {missing}')
        put(f'{a.stage}_release.json', dict(base, stage=a.stage, contract=X.stage_contract(a.stage)))


if __name__ == '__main__':
    main()
