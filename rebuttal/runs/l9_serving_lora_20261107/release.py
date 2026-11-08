#!/usr/bin/env python3
"""Manual release receipts (local). Refuses unless the stage's machine audit passed; never overwrites a receipt.

  python3 -B release.py --stage {bind_dry,bind_main,preflight,gate,micro,full,o1,o2} --auditor NAME --note "what was inspected"
                        --confirm-zero-unresolved-disagreements

bind_* receipts carry the audited bank-file sha256s that l9_serve.py / l9_micro.py verify before loading a bank.
Rebuild and copy the bundle after every receipt (README section 6).
"""
import argparse
import datetime
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l9 as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['bind_dry', 'bind_main', 'preflight', 'gate', 'micro', 'full', 'o1', 'o2'])
    ap.add_argument('--auditor', required=True)
    ap.add_argument('--note', required=True)
    ap.add_argument('--confirm-zero-unresolved-disagreements', action='store_true', required=True)
    a = ap.parse_args()
    audit = C.read(HERE / 'audit' / f'{a.stage}_audit.json')
    if not audit.get('passed'):
        raise SystemExit(f'{a.stage}: machine audit did not pass: {audit.get("problems")}')
    dest = HERE / 'validation' / f'{a.stage}_release.json'
    if dest.exists():
        raise SystemExit(f'{dest} exists; releases are immutable (write a README amendment instead)')
    receipt = dict(passed=True, manual_audit=True, stage=a.stage, auditor=a.auditor, note=a.note,
                   timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(), audit_sha256=C.sha(HERE / 'audit' / f'{a.stage}_audit.json'))
    if a.stage.startswith('bind_'):
        receipt.update(files=audit['files'], targets=audit['targets'], dry_run_only=audit['dry_run_only'])
    C.write(dest, receipt)
    print('RELEASED', dest)


if __name__ == '__main__':
    main()
