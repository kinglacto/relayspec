#!/usr/bin/env python3
"""E2b gates G1/G2 (manual part): record the human review of a passing machine audit and stage the release that the
next full stage requires. Run LOCALLY on the machine-audit JSON fetched from the node; writes only into this package's
validation/ (shipped to the node by the next code bundle). Never flips execution_policy.json.

--stage collection  (G1)  input: fetched validation/T2_codealpaca_collection_machine_audit.json
    requires: machine audit passed, 6 records, zero disagreements, contract identical to the paper's 61575f88...,
    identical selection; if any of the 6 outputs differs from the paper's preflight text, --acknowledge-output-differences.
    writes validation/pair_collection_T2_codealpaca_<key>_release.json in the ORIGINAL release_preflight.py schema
    (the original main() requires 12 records = 2 domains; E2b audits the one CodeAlpaca domain), and the reviewed copy
    validation/T2_codealpaca_collection_machine_audit.json (manual_audit_complete, auditor, note).
--stage fit  (G2)  input: fetched validation/T2_codealpaca_fit_machine_audit.json
    requires: machine audit passed with no issues (incl. E2b manifest/contract gates); then runs the ORIGINAL
    experiments/dflash_matched_domain_t2_t4_20260923/release_fit_eval_preflight.py main() unchanged (HERE -> package),
    which writes validation/T2_subsetmatched_codealpaca_20260922_fivew_release.json.
Usage:
  e2b_release.py --stage collection --machine-audit <file> --auditor NAME --note TEXT --confirm-zero-unresolved-disagreements [--acknowledge-output-differences]
  e2b_release.py --stage fit --machine-audit <file> --note TEXT --confirm-zero-unresolved-disagreements
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import PAPER_COLLECTION_CONTRACT, PKG, T24, load_original, read, write  # noqa: E402


def collection(a, audit):
    checks = audit.get('e2b_checks', {})
    if not (audit.get('passed') and not audit.get('disagreements') and audit.get('sample_count') == 6
            and len(audit.get('domains', [])) == 1 and audit['domains'][0]['domain'] == 'codealpaca'):
        raise SystemExit('Machine preflight is incomplete or contains an unresolved discrepancy')
    if not (checks.get('contract_identical') and checks.get('contract') == PAPER_COLLECTION_CONTRACT and checks.get('selection_identical')):
        raise SystemExit('Collection contract/selection is not identical to the paper; amend README before any release')
    same = int(checks['paper_output_identical_records'].split('/')[0])
    if same != 6 and not a.acknowledge_output_differences:
        raise SystemExit(f"{checks['paper_output_identical_records']} preflight outputs identical to the paper; "
                         'review paper_comparison and rerun with --acknowledge-output-differences')
    domain = audit['domains'][0]
    release = {'passed': True, 'manual_audit': True, 'contract': domain['contract'], 'pair': 'T2', 'domain': 'codealpaca',
               'auditor': a.auditor, 'manual_audit_note': a.note, 'audited_preflight_records': len(domain['samples']),
               'unresolved_disagreements': 0}
    out = PKG / f"validation/pair_collection_T2_codealpaca_{domain['contract']}_release.json"
    write(out, release)
    reviewed = dict(audit, manual_audit_complete=True, auditor=a.auditor, manual_audit_note=a.note)
    write(PKG / 'validation/T2_codealpaca_collection_machine_audit.json', reviewed)
    print('RELEASED', out)


def fit(a, audit):
    if not (audit.get('passed') and not audit.get('issues') and audit.get('stage') == 'fit'):
        raise SystemExit('Fit machine audit has not passed cleanly')
    checks = audit.get('e2b_checks', {})
    if not (checks.get('manifest_matches_paper') and checks.get('contract_recomputed_matches_summary') and checks.get('fresh_disjoint')):
        raise SystemExit('E2b fit gates not satisfied')
    target = PKG / 'validation/T2_codealpaca_fit_machine_audit.json'
    if target.exists() and read(target) != audit:
        raise SystemExit(f'{target} exists with different content')
    write(target, audit)
    original = load_original(T24 / 'release_fit_eval_preflight.py', 'e2b_release_fit_eval_preflight')
    original.HERE = PKG
    sys.argv = [str(T24 / 'release_fit_eval_preflight.py'), '--stage', 'fit', '--pair', 'T2', '--domain', 'codealpaca',
                '--manual-review-note', a.note, '--confirm-zero-unresolved-disagreements']
    original.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['collection', 'fit'])
    ap.add_argument('--machine-audit', required=True)
    ap.add_argument('--auditor', default='E2b manual review')
    ap.add_argument('--note', required=True)
    ap.add_argument('--confirm-zero-unresolved-disagreements', action='store_true')
    ap.add_argument('--acknowledge-output-differences', action='store_true')
    a = ap.parse_args()
    if not a.confirm_zero_unresolved_disagreements:
        raise SystemExit('Manual release requires explicit zero-disagreement confirmation')
    audit = json.loads(Path(a.machine_audit).read_text())
    (collection if a.stage == 'collection' else fit)(a, audit)


if __name__ == '__main__':
    main()
