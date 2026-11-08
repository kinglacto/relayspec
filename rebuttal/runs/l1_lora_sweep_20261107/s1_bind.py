#!/usr/bin/env python3
"""S1 binding (CPU only, <=2 threads): write the six fit manifests consumed by the unchanged fit_lora.py.

  python rebuttal/runs/l1_lora_sweep_20261107/s1_bind.py --domain {math,kicad,nanocoder}

Item order, IDs, prompt-token hashes and the length rule min(len(full), len(prompt)+4096) are those of the exact
reconstruction of the paper's E2 manifest (data/reference/e2_manifests; bind_selected.py's item rule). Only the
feature location changes (one S1 capture folder for every record, row 0). Every feature file is opened (mmap) and
checked as bind_selected.py / prepare_subsets.py check them: group ID, prompt token IDs, full-sequence prefix,
tensor shape (len(full), 12800), and length > prompt + 1. The manifest keeps every field fit_lora.py asserts
(contract digest, size 4b, response_cap 4096, presentations 4096, not preflight_only) plus S1 provenance fields.
Writes manifests/4b_<d>_subset<s>.json and validation/s1_bind_<d>.json.
"""
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
from common_l1 import DOMAINS, digest, read, write  # noqa: E402
import common_l1  # noqa: E402
from s1_capture import reference_manifest  # noqa: E402


def main():
    i = sys.argv.index('--domain'); d = sys.argv[i + 1]; assert d in DOMAINS
    common_l1.guard('s1_authorized')
    import torch
    torch.set_num_threads(2)
    capture = sorted((PKG / f's1/capture/4b_{d}').glob('*/capture_summary.json'))
    assert len(capture) == 1, f'expected one completed S1 capture folder for {d}, found {len(capture)}'
    summary = read(capture[0]); folder = capture[0].parent
    assert summary['complete'] and not summary['preflight']
    contract = read(folder / 'contract.json'); assert digest(contract) == summary['contract']
    report = dict(domain=d, capture_contract=summary['contract'], subsets={})
    checked = {}
    for s in (43, 44):
        ref = reference_manifest(d, s)
        items = []
        equal = 0
        for it in ref['items']:
            rid = it['id']
            path = folder / 'features' / f'{digest(rid)}_target.pt'
            if rid not in checked:
                shard = torch.load(path, mmap=True, weights_only=True, map_location='cpu')
                row, h = shard['rows'][0], shard['features'][0]
                p, full = row['prompt_token_ids'], row['full_ids']
                assert shard['fingerprint'] == summary['contract']
                assert row['group_id'] == rid and digest(p) == it['prompt_hash'] and full[:len(p)] == p
                assert full == p + row['output_ids'] and h.shape == (len(full), 12800) and h.dtype == torch.bfloat16
                n = min(len(full), len(p) + 4096); assert n > len(p) + 1
                checked[rid] = dict(id=rid, path=str(path), row=0, length=n, prompt_hash=it['prompt_hash'])
            item = checked[rid]; equal += int(item['length'] == it['length'])
            items.append(item)
        m = dict(subset_seed=s, items=items, selected_prompt_contract=ref['selected_prompt_contract'],
                 paper_manifest_contract=ref['contract'], collection_contract=summary['contract'],
                 s1_generation_contract=common_l1.PAPER_COLLECTION[d] if d in common_l1.REGENERATE else None,
                 response_cap=4096, preflight_only=False, size='4b', domain=d, presentations=4096, unique_examples=4096,
                 initialization_seed=42, shuffle_seed=42, anchor_seed=42, schema='l1_s1_dense_lora_features')
        assert [x['id'] for x in items] == [x['id'] for x in ref['items']] and len({x['id'] for x in items}) == 4096
        m['contract'] = digest(m)
        write(PKG / f'manifests/4b_{d}_subset{s}.json', m)
        report['subsets'][s] = dict(contract=m['contract'], paper_contract=ref['contract'], items=len(items),
                                    length_equal_to_paper=equal, summed_lengths=sum(x['length'] for x in items),
                                    paper_summed_lengths=sum(x['length'] for x in ref['items']))
        print(d, s, m['contract'][:12], 'length equal to E2:', equal, '/ 4096', flush=True)
    write(PKG / f'validation/s1_bind_{d}.json', report)


if __name__ == '__main__':
    main()
