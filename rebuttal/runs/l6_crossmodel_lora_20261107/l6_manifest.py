#!/usr/bin/env python3
"""Build the two least-squares manifests (CPU, local; run once at preparation, before any output):

  python3 -B l6_manifest.py            -> manifests/T1_numina8192_ls.json, manifests/T1_numina16_ls_preflight.json
  python3 -B l6_manifest.py --check    -> verify the committed files equal a fresh build (used by test_cpu.py)

Records: the FIRST 8,192 items of the paper's canonical T1 manifest experiments/paper_expansion_20260919/manifests/
T1_canonical.json (the manifest fit_cross.py reads for the canonical T1 cohort; its item order equals the paper's
half-capture worker order, checked in test_cpu.py, and the cohort order, checked on node08 by node_check.py). These are
exactly the Table 22 / E10b training trajectories, i.e. the same records every L6 AUF fit trains on. Each item keeps its
id and its half-cache file name (p2digest(id).pt); only the folder prefix changes from the purged paper cache
(experiments/dflash_mse50_20260914/cache/...) to the S2 re-capture of the t1_objectives package. The reader is the paper's
own cross_data.pair_record (50% record -> canonical 25% positions), bound by l6_solve.py.
Fields required by the unchanged closed-form solver: pair, domain, fraction 0.25, segment prompt_response, preflight_only.
"""
import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402

CANONICAL = C.EXPANSION / 'manifests/T1_canonical.json'


def build(n, preflight):
    src = C.read(CANONICAL)
    assert src['pair'] == 'T1' and src['fraction'] == 0.25 and len(src['items']) == 16384
    items = []
    for it in src['items'][:n]:
        p = it['paired_path']
        assert p.startswith(C.HALF_PAPER_PREFIX) and p.endswith(C.p2digest(it['id']) + '.pt'), it
        items.append(dict(id=it['id'], paired_path=C.HALF_L6_PREFIX + p[len(C.HALF_PAPER_PREFIX):]))
    m = dict(pair='T1', domain=C.SOLVE_DOMAIN, fraction=0.25, segment='prompt_response', preflight_only=preflight,
             source_manifest=str(CANONICAL.relative_to(C.ROOT)), source_manifest_sha256=C.sha(CANONICAL),
             source_manifest_contract=src['contract'], selection=f'first {n} items of T1_canonical (cohort order)',
             data_package=C.T1O_REL, items=items)
    m['contract'] = C.digest({k: v for k, v in m.items() if k != 'contract'})
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--check', action='store_true'); a = ap.parse_args()
    out = {C.SOLVE_MANIFEST: build(C.N_TRAIN, False), C.SOLVE_PF_MANIFEST: build(C.SOLVE_PF_RECORDS, True)}
    for rel, m in out.items():
        path = C.ROOT / rel
        if a.check:
            assert C.read(path) == m, f'{rel} differs from a fresh build'
        else:
            C.write(path, m)
        print(rel, len(m['items']), m['contract'][:16])
    print('MANIFESTS_OK')


if __name__ == '__main__':
    main()
