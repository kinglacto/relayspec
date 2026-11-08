#!/usr/bin/env python3
"""OPTIONAL T4 arms (CPU, runs inside the T4 fit jobs on node08): package copies of E3's released T4 mixed-domain fit
manifest, one per Eq. 5 arm. Items (ids, feature paths into E3's collection, fraction, segment, order) are byte-identical;
only subset_seed changes (fit_cross derives the run directory from it) and a provenance block is added.
Refuses unless E3's fit release receipt is in the bundle and E3's fit on the node is complete with that contract.
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402


def main():
    T.guard('fit_preflight_authorized', 'optional_t4_e6_authorized')
    source = T.ROOT / T.T4_E3_MANIFEST
    release = T.read(T.E3 / 'validation' / f'{T.T4_E3_RUN_ID}_release.json')
    summary = T.read(T.E3 / 'fits' / T.T4_E3_RUN_ID / 'summary.json')
    if not (release.get('passed') and release.get('manual_audit') and summary.get('complete')
            and summary.get('contract') == release.get('contract') and not summary.get('preflight')):
        raise RuntimeError('E3 T4 mixed fit is not released/complete; the optional T4 E6 arms depend on it')
    base = T.read(source)
    if base['pair'] != 'T4' or len(base['items']) != T.N_ALL or base['fraction'] != .25:
        raise RuntimeError('unexpected E3 manifest')
    for arm in T.T4_ARMS:
        a = T.ARMS[arm]
        value = dict(base, subset_seed=a['subset_seed'],
                     t1o=dict(arm=arm, eq5=a['eq5'], source_manifest=T.T4_E3_MANIFEST, source_sha256=T.sha(source),
                              e3_fit_contract=release['contract'], note='items identical to E3; only subset_seed differs'))
        if value['items'] != base['items']:
            raise RuntimeError('items changed')
        T.write(PKG / 'manifests' / f"T4_e6_{a['eq5']}.json", value)
        print('T4 manifest', arm, a['subset_seed'], flush=True)


if __name__ == '__main__':
    main()
