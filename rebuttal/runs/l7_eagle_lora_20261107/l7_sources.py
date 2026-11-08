#!/usr/bin/env python3
"""CPU staging (2 threads) of the EAGLE training trajectories: the exact L1 S1 subset-43 records (E2 subset 43; the same
token sequences every L1/L4/L5 DFlash arm trains on), written as 128 x 32-row shards in the row format that the UNCHANGED
capture_eagle.py reads (rows[j] = {group_id, prompt_token_ids, output_ids, full_ids}; the format of
eagle_repeats_20260925/build_sources.py).

  python rebuttal/runs/l7_eagle_lora_20261107/l7_sources.py --domain {math,nanocoder,kicad} [--check-only]

Source: L1's node manifest rebuttal/runs/l1_lora_sweep_20261107/manifests/4b_<d>_subset43.json (contract must equal L1's
audited S1 receipt) and, per item, rows[0] of its S1 feature record (opened with mmap; only the pickled token rows are
read). Each record must match the manifest id / prompt hash / full-sequence prefix; sequences are cut to the manifest
length min(full, prompt + 4,096), exactly the prefix the DFlash fits consume. Order = L1/E2 manifest order (shard k holds
items 32k..32k+31). KiCad: the shards are additionally compared row by row with L1's staged E2 KiCad shards
(s1/kicad_sources/kicad_subset43, = eagle_repeats sources), which must be token-identical.
Writes sources/<d>/NNNNN.pt and audit/sources_<d>.json (shard sha256, counts, length checks). No GPU, no network.
"""
import argparse
import hashlib
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l7 as C  # noqa: E402


def manifest(d):
    m = C.read(C.L1 / f'manifests/4b_{d}_subset{C.SUBSET}.json')
    assert m['contract'] == C.L1_MANIFEST[d] == C.digest({k: v for k, v in m.items() if k != 'contract'}), d
    assert (m['domain'], m['subset_seed'], m['presentations'], m['response_cap']) == (d, C.SUBSET, 4096, 4096)
    return m


def rows_for(d, m):
    import torch
    out, truncated = [], 0
    for it in m['items']:
        shard = torch.load(C.ROOT / it['path'].replace(C.NODE_ROOT + '/', ''), mmap=True, weights_only=True, map_location='cpu')
        r = shard['rows'][it.get('row', 0)]
        p, full = r['prompt_token_ids'], r['full_ids']
        assert r['group_id'] == it['id'] and C.digest(p) == it['prompt_hash'] and full[:len(p)] == p, it['id']
        n = it['length']; assert n == min(len(full), len(p) + 4096) and n > len(p) + 1
        truncated += int(len(full) != n)
        out.append(dict(group_id=it['id'], prompt_token_ids=p, output_ids=full[len(p):n], full_ids=full[:n]))
    assert len(out) == 4096 and len({r['group_id'] for r in out}) == 4096
    assert len({hashlib.sha256(str(r['full_ids']).encode()).hexdigest() for r in out}) == 4096
    return out, truncated


def kicad_identity(rows):
    import torch
    ref = sorted((C.L1 / f's1/kicad_sources/kicad_subset{C.SUBSET}').glob('*.pt'))
    assert len(ref) == 128
    old = [r for f in ref for r in torch.load(f, weights_only=True, map_location='cpu')['rows']]
    return sum(a['group_id'] == b['group_id'] and a['full_ids'] == b['full_ids'] and a['prompt_token_ids'] == b['prompt_token_ids']
               for a, b in zip(rows, old))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--domain', choices=C.DOMAINS, required=True)
    ap.add_argument('--check-only', action='store_true'); a = ap.parse_args()
    C.guard('stage_authorized', C.domain_flags(a.domain))
    import torch
    torch.set_num_threads(2)
    m = manifest(a.domain)
    rows, truncated = rows_for(a.domain, m)
    report = dict(domain=a.domain, subset=C.SUBSET, l1_manifest_contract=m['contract'], records=len(rows), truncated=truncated,
                  response_tokens=sum(len(r['output_ids']) for r in rows), order='L1/E2 manifest order; shard k = items 32k..32k+31')
    if a.domain == 'kicad':
        report['identical_to_e2_kicad_shards'] = kicad_identity(rows)
        assert report['identical_to_e2_kicad_shards'] == 4096, report
    if not a.check_only:
        out = PKG / 'sources' / a.domain
        out.mkdir(parents=True, exist_ok=True)
        assert not any(out.glob('*.pt')) or len(list(out.glob('*.pt'))) == 128
        for k in range(128):
            dest = out / f'{k:05d}.pt'
            if dest.exists():
                continue
            torch.save({'rows': rows[32 * k:32 * k + 32], 'domain': a.domain, 'subset_seed': C.SUBSET,
                        'manifest_contract': m['contract']}, dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)
        report['shard_sha256'] = {f.name: C.sha(f) for f in sorted(out.glob('*.pt'))}
    C.write(PKG / 'audit' / f'sources_{a.domain}.json', report)
    print({k: v for k, v in report.items() if k != 'shard_sha256'})


if __name__ == '__main__':
    main()
