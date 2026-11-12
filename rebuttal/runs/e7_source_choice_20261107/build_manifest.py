#!/usr/bin/env python3
"""E7 stage B (runs at the start of each fit job): the explicit 16,384-record fit manifest of one pair.

Item format of dflash_matched_domain_t2_t4_20260923/build_fit_manifest.py / E3 build_manifest.py:
items = {id, target_path, source_path, fraction 0.25, segment prompt_response}. Items are in the ORIGINAL prompts.json
order for BOTH pairs (the paper's T3 fit order), so fit_cross's seed-42 epoch shuffles present the same records at the
same update in both fits. Feature sources: <generation folder>/capture_<pair>/features. Requires the capture release.

  build_manifest.py --pair {T3,T5}
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402


def generation_folder():
    rel = sorted((HERE / 'validation').glob(f'pair_collection_{E.GEN_PAIR}_{E.DOMAIN}_*_release.json'))
    assert len(rel) == 1, rel
    return HERE / 'pair_collection' / E.GEN_PAIR / E.DOMAIN / E.read(rel[0])['contract']


def manifest_path(pair):
    return HERE / 'manifests' / f'{pair}_{E.SUBSET}.json'


def build(pair):
    gen = generation_folder()
    rel = E.require_release(f'capture_{pair}_release.json', collection_contract=gen.name)
    folder = gen / f'capture_{pair}'
    cap = E.read(folder / 'capture_summary.json')
    if not (cap.get('complete') and cap.get('records') == E.COUNT and cap.get('contract') == gen.name and not cap.get('skipped')):
        raise RuntimeError(f'capture incomplete: {cap}')
    ids = [r['id'] for r in E.read(HERE / 'data/frozen/math_train.json')['rows']]
    items, missing = [], []
    for rid in ids:
        s = E.stem(rid)
        t, src = folder / 'features' / f'{s}_target.pt', folder / 'features' / f'{s}_source.pt'
        if not (t.is_file() and t.stat().st_size and src.is_file() and src.stat().st_size):
            missing.append(rid); continue
        items.append({'id': rid, 'target_path': str(t), 'source_path': str(src), 'fraction': 0.25, 'segment': 'prompt_response'})
    if missing or len(items) != E.COUNT:
        raise RuntimeError(f'{len(missing)} feature records missing; first {missing[:5]}')
    m = {'pair': pair, 'cohort': 'numinamath_t3_prompts_e7', 'fraction': 0.25, 'subset_seed': E.SUBSET, 'items': items,
         'preflight_only': False, 'collection_contract': gen.name, 'capture_release_sha256': E.sha(HERE / 'validation' / f'capture_{pair}_release.json'),
         'order': 'experiments/dflash_phase2_remaining_20260915/prompts.json rows[:16384] (= paper T3 fit order)',
         'frozen_sha256': E.sha(HERE / 'data/frozen/math_train.json'), 'capture_release_audit': rel.get('audit_sha256')}
    dest = manifest_path(pair)
    if dest.exists():   # A3: an existing manifest is verified, never rewritten
        if E.read(dest) != m:
            raise RuntimeError(f'{dest} exists with different content')
        return m
    E.write(dest, m)
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--pair', choices=E.ALL_PAIRS, required=True); a = ap.parse_args()
    E.verify_pins()
    m = build(a.pair)
    print(manifest_path(a.pair), len(m['items']))


if __name__ == '__main__':
    main()
