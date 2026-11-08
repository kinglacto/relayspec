#!/usr/bin/env python3
"""E2b gate G1 (machine part): audit the bounded T2/CodeAlpaca collection preflight. CPU only (<= 2 CPUs, no GPU).

Runs the ORIGINAL experiments/dflash_matched_domain_t2_t4_20260923/audit_preflight.py::audit_domain('T2', 'codealpaca')
unchanged (HERE rebound to the package dir being audited): 6 records, contract/full_ids/length/finish checks, decoded
outputs, one-token boundary skipped, feature fingerprints, shapes (12800 / 20480), finite values, equal position counts,
and the exact T2 25% sampling recomputation. The original main() audits both domains and the original release requires
12 records; E2b fits CodeAlpaca only, so the same per-domain function is called once (6 records).

E2b additions (gates):
  contract_identical   preflight contract.json == reference/paper_collection_contract.json field by field and its
                       digest == the paper's released key 61575f88... (unchanged code, models, data, settings, versions)
  selection_identical  the 6 preflight ids and caps == the paper's 6 preflight records
Informational (reviewed at release; a difference must be acknowledged explicitly):
  per record: output token count, finish reason and decoded text vs the paper's preflight audit

Output: <src>/validation/T2_codealpaca_collection_machine_audit.json   (exit 1 if the gate fails)
Usage: e2b_audit_collection.py [--src <package dir>]   (default: this package, i.e. the node copy inside a job)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import PKG, T24, digest, field_diff, load_original, read, write  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--src', default=str(PKG)); a = ap.parse_args()
    src = Path(a.src).resolve()
    original = load_original(T24 / 'audit_preflight.py', 'e2b_audit_preflight')
    original.HERE = src
    report, disagreements = original.audit_domain('T2', 'codealpaca')

    contract = read(Path(report['folder']) / 'contract.json')
    ref = read(PKG / 'reference/paper_collection_contract.json')
    diff = field_diff(contract, ref['contract'])
    artifact_diff = sorted(k for k in set(contract.get('artifacts', {})) | set(ref['contract']['artifacts'])
                           if contract.get('artifacts', {}).get(k) != ref['contract']['artifacts'].get(k))
    contract_identical = (report['contract'] == ref['digest'] == digest(contract)) and not diff

    paper = {s['id']: s for s in read(PKG / 'reference/paper_preflight_samples.json')['samples']}
    ours = {s['id']: s for s in report['samples']}
    selection_identical = set(ours) == set(paper) and all(ours[i]['cap'] == paper[i]['cap'] for i in paper)
    comparison = []
    for i in sorted(paper, key=lambda k: paper[k]['cap']):
        o, p = ours.get(i), paper[i]
        comparison.append(dict(id=i, cap=p['cap'], source_row_id=p['source_row_id'],
                               output_tokens=[o and o['output_tokens'], p['output_tokens']],
                               finish_reason=[o and o['finish_reason'], p['finish_reason']],
                               same_tokens=bool(o) and o['output_tokens'] == p['output_tokens'],
                               same_finish=bool(o) and o['finish_reason'] == p['finish_reason'],
                               same_text=bool(o) and o['decoded_output'] == p['decoded_output']))
    text_identical = sum(c['same_text'] and c['same_tokens'] and c['same_finish'] for c in comparison)
    passed = not disagreements and contract_identical and selection_identical
    result = dict(pair='T2', domain='codealpaca', passed=passed, manual_audit_complete=False,
                  sample_count=len(report['samples']), domains=[report], disagreements=disagreements,
                  e2b_checks=dict(contract=report['contract'], paper_contract=ref['digest'], contract_identical=contract_identical,
                                  contract_field_differences=diff, artifact_differences=artifact_diff,
                                  selection_identical=selection_identical,
                                  paper_output_identical_records=f'{text_identical}/{len(paper)}', paper_comparison=comparison))
    out = src / 'validation/T2_codealpaca_collection_machine_audit.json'
    write(out, result)
    print(f"original audit_domain: {'PASS' if not disagreements else 'FAIL'} ({len(report['samples'])} records)")
    print(f"contract {report['contract'][:12]} vs paper {ref['digest'][:12]}: {'IDENTICAL' if contract_identical else 'DIFFERENT ' + str(diff + artifact_diff)}")
    print(f"selection identical: {selection_identical}; outputs identical to the paper preflight: {text_identical}/{len(paper)} (informational)")
    print(out)
    if not passed:
        raise SystemExit('G1 machine audit FAILED')
    print('G1_MACHINE_AUDIT_PASSED')


if __name__ == '__main__':
    main()
