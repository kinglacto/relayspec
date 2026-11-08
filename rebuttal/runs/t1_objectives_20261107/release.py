#!/usr/bin/env python3
"""Manual release receipts (CPU, local). Each stage requires the machine audit to have passed, an auditor, a note
describing what was inspected, and --confirm-zero-unresolved-disagreements. Receipts are never overwritten.

  release.py --stage s2_preflight <copy> ...  -> validation/s2_dense_release.json (capture.py's gate: contract_sha256 =
                                                 revision(T1.json), code_sha256 = the node's code map from the preflight
                                                 summary) and s2/half/validation/T1_prompt_response_approved.json
                                                 (capture_phase2.py's own gate)
  release.py --stage s2_full <copy> ...       -> validation/s2_full_release.json (contract = the full audit's data key)
  release.py --stage fit_preflight [--set core|mse32|t4] <copy> ... -> validation/fit_<arm>_release.json (contract = arm_contract(arm, data key))
                                                 for every arm that passed the preflight audit; mse25_view/validation/
                                                 T1_prompt_response_approved.json (the mse25 loop's gate); optional T4 arms:
                                                 validation/<run_id>_release.json (fit_cross's own gate, contract from the
                                                 2-update preflight summary)
  release.py --stage fit_full --arm A <copy> ...  -> validation/fit_<arm>_receipt.json (export sha256 + audit digest),
                                                 used by the evaluation audit to map checkpoints to arms
<copy> = rsync copy of the node package directory (audit/*.json, summaries).
"""
import argparse
import datetime
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402


def put(path, value):
    path = Path(path)
    if path.exists():
        raise SystemExit(f'{path} exists; receipts are never overwritten')
    T.write(path, value)
    print('wrote', path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['s2_preflight', 's2_full', 'fit_preflight', 'fit_full'])
    ap.add_argument('src', type=Path)
    ap.add_argument('--arm')
    ap.add_argument('--set', default='core', choices=['core', 'mse32', 't4'], help='fit_preflight: which preflight audit')
    ap.add_argument('--auditor', required=True)
    ap.add_argument('--note', required=True)
    ap.add_argument('--confirm-zero-unresolved-disagreements', action='store_true', required=True)
    a = ap.parse_args()
    base = dict(passed=True, manual_audit=True, auditor=a.auditor, note=a.note, unresolved_disagreements=0,
                released_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if a.stage == 's2_preflight':
        audit = T.read(a.src / 'audit/s2_preflight_audit.json')
        if not audit['passed']:
            raise SystemExit('S2 preflight audit did not pass')
        summary = T.read(a.src / 's2/dense/T1/preflight/summary.json')
        if summary['contract_sha256'] != T.CONFIG_REVISION:
            raise SystemExit('dense preflight contract differs')
        dense = dict(base, contract=T.digest(dict(config_revision=T.CONFIG_REVISION, code=summary['code_sha256'])),
                     contract_sha256=T.CONFIG_REVISION, code_sha256=summary['code_sha256'], stage='s2_dense',
                     machine_audit_data_key=audit['data_key'])
        put(PKG / 'validation/s2_dense_release.json', dense)
        put(T.HALF_GATE, dict(base, dense_release=dense['contract'], stage='s2_half', machine_audit_data_key=audit['data_key']))
    elif a.stage == 's2_full':
        audit = T.read(a.src / 'audit/s2_full_audit.json')
        if not audit['passed'] or audit['records'] != T.N_ALL:
            raise SystemExit('S2 full audit did not pass')
        put(PKG / 'validation/s2_full_release.json', dict(base, contract=audit['data_key'], stage='s2_full',
                                                           bytes=audit['bytes'], records=audit['records']))
    elif a.stage == 'fit_preflight':
        audit = T.read(a.src / 'audit' / f'fit_preflight_{a.set}.json')
        if not audit['passed']:
            raise SystemExit('fit preflight audit did not pass')
        key = T.data_contract()
        for arm in audit['arms']:
            if T.ARMS[arm]['trainer'] == 'fit_cross':
                run_id = Path(T.run_dir(arm)).name
                contract = T.read(a.src / 'preflight' / run_id / 'summary.json')['contract']
                put(PKG / 'validation' / f'{run_id}_release.json', dict(base, contract=contract, arm=arm, stage='fit'))
            else:
                put(PKG / 'validation' / f'fit_{arm}_release.json', dict(base, contract=T.arm_contract(arm, key), arm=arm,
                                                                         data=key, stage='fit'))
        if not T.MSE25_GATE.exists():
            put(T.MSE25_GATE, dict(base, data=key, stage='mse25_train'))
    else:
        if a.arm not in T.ARMS:
            raise SystemExit('--arm required')
        audit = T.read(a.src / 'audit' / f'fit_full_{a.arm}.json')
        if not audit['passed']:
            raise SystemExit('fit audit did not pass')
        put(PKG / 'validation' / f'fit_{a.arm}_receipt.json', dict(base, arm=a.arm, export_sha256=audit['export_sha256'],
                                                                   export=T.export_rel(a.arm), audit_digest=T.digest(audit),
                                                                   stage='fit_full'))


if __name__ == '__main__':
    main()
