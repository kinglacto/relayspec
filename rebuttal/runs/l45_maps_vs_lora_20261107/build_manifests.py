#!/usr/bin/env python3
"""Build the nested L4 training manifests (CPU, local). Run once before any L4 output exists.

  python3 build_manifests.py <directory holding L1's node manifests 4b_<d>_subset43.json>

Rule (the paper's small-data study, experiments/dflash_small_scaling_20260916: prepare.py / prepare_512.py and
p1/setup/<d>_<N>.json, which are exact prefixes of the 4,096-example manifests; verified by test_cpu.py T4): the
N-example manifest is the FIRST N items of the 4,096-item manifest in its stored order, with presentations =
unique_examples = N and every other field unchanged. Here the 4,096-item manifest is L1's S1 subset-43 manifest
(the data of L1's sweep; contract equal to L1's audited S1 receipt). Its item order is E2's seeded random sample
(prepare_prompt_pools.select: random.Random(43)), so every prefix is a seeded random subset. Feature paths are
L1's node paths (read-only; the features stay on node08).

Writes manifests/4b_<d>_subset43_n<N>.json for N in 16/128/512/2048 and data/manifest_index.json.
"""
import copy
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l45 import DOMAINS, SIZES, SUBSET, FULL, L1_MANIFEST, digest, read, sha, write  # noqa: E402

RULE = ('first N items of the L1 S1 subset-43 manifest in its stored order; presentations = unique_examples = N; '
        'other fields unchanged (rule of experiments/dflash_small_scaling_20260916/prepare_512.py)')


def prefix(source, n):
    m = copy.deepcopy({k: v for k, v in source.items() if k != 'contract'})
    m['items'] = source['items'][:n]
    assert len({e['id'] for e in m['items']}) == n
    m['presentations'] = m['unique_examples'] = n
    m['l45_prefix'] = n
    m['l45_source_manifest_contract'] = source['contract']
    m['l45_rule'] = RULE
    m['contract'] = digest(m)
    return m


def main():
    src = Path(sys.argv[1])
    index = {}
    for d in DOMAINS:
        source = read(src / f'4b_{d}_subset{SUBSET}.json')
        assert digest({k: v for k, v in source.items() if k != 'contract'}) == source['contract'] == L1_MANIFEST[d], \
            f'{d}: not the audited L1 S1 manifest'
        assert len(source['items']) == FULL and source['presentations'] == FULL and source['subset_seed'] == SUBSET
        prev = None
        for n in SIZES:
            m = prefix(source, n)
            if prev is not None:
                assert m['items'][:len(prev['items'])] == prev['items'], 'not nested'
            path = PKG / f'manifests/4b_{d}_subset{SUBSET}_n{n}.json'
            write(path, m)
            index[f'{d}_n{n}'] = dict(domain=d, n=n, contract=m['contract'], file_sha256=sha(path),
                                      l1_manifest_contract=source['contract'], updates=n // 8,
                                      ids_digest=digest([e['id'] for e in m['items']]),
                                      summed_lengths=sum(e['length'] for e in m['items']),
                                      mean_length=sum(e['length'] for e in m['items']) / n)
            prev = m
            print(d, n, m['contract'][:12], f"mean length {index[f'{d}_n{n}']['mean_length']:.0f}")
        index[f'{d}_n{FULL}'] = dict(domain=d, n=FULL, contract=source['contract'], updates=FULL // 8,
                                     ids_digest=digest([e['id'] for e in source['items']]),
                                     mean_length=sum(e['length'] for e in source['items']) / FULL,
                                     note='L1 subset-43 manifest itself (the N = 4,096 point is L1\'s own fit)')
    write(PKG / 'data/manifest_index.json', dict(rule=RULE, manifests=index))
    print('MANIFESTS_OK')


if __name__ == '__main__':
    main()
