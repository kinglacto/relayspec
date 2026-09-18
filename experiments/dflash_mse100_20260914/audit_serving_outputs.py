"""Inventory every saved serving disagreement; never approve or waive one."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(p):
    return json.loads(p.read_text())

def compare(left, right):
    a, b = left['output_ids'], right['output_ids']
    if a == b:
        return None
    pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return {'id': left.get('id'), 'first_mismatch': pos,
            'ar_token': a[pos] if pos < len(a) else None,
            'spec_token': b[pos] if pos < len(b) else None,
            'ar_length': len(a), 'spec_length': len(b),
            'common_output_prefix': a[:pos], 'status': 'unresolved'}

def main():
    family = 'dflash_mse100_20260914'
    files = {}
    provenance = {}
    for node in ('node08', 'node09'):
        for p in (ROOT / 'results' / node / family / 'validation_serving').glob('*.json'):
            data = read(p)
            if data.get('complete'):
                key = (data['method'], data['clients'])
                assert key not in files, f'Duplicate serving result: {key}'
                files[key] = data
                provenance[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    checks = []
    for (method, clients), data in sorted(files.items()):
        ar = files.get(('ar', clients))
        if not ar or method == 'ar':
            continue
        refs = {x['id']: x for x in ar['rows']}
        assert set(refs) == {x['id'] for x in data['rows']}
        bad = [item for x in data['rows'] if (item := compare(refs[x['id']], x))]
        checks.append({'method': method, 'clients': clients, 'prompts': len(data['rows']),
                       'exact': len(data['rows']) - len(bad), 'disagreements': bad})
    contracts = {}
    for node in ('node08', 'node09'):
        for p in (ROOT / 'results' / node / family / 'validation').glob('serving_contract_*.json'):
            d = read(p)
            if d.get('complete'):
                assert d['method'] not in contracts
                contracts[d['method']] = d
                provenance[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    contract_checks = []
    if 'ar' in contracts:
        ref = {x['name']: x for x in contracts['ar']['valid_cases']}
        for method, data in sorted(contracts.items()):
            bad = [dict(item, case=x['name']) for x in data['valid_cases']
                   if (item := compare(ref[x['name']], x))]
            contract_checks.append({'method': method, 'coverage_complete': data['coverage_complete'],
                                    'disagreements': bad,
                                    'cases': [{'name': x['name'], 'tokens': len(x['output_ids']),
                                               'finish_reasons': x['finish_reasons']} for x in data['valid_cases']]})
    result = {'full_serving_approved': False, 'source_sha256': provenance,
              'completed_small_configs': len(files), 'required_small_configs': 20,
              'comparisons': checks, 'contracts': contract_checks,
              'note': 'Every disagreement needs target-logit/verification review. BF16 or batch dependence is a hypothesis, not a waiver. A valid earlier EOS may require a replacement cap test.'}
    dest = ROOT / 'validation'; dest.mkdir(exist_ok=True)
    (dest / 'serving_output_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(len(files), 'small configurations;', sum(len(x['disagreements']) for x in checks),
          'unresolved matched-concurrency output disagreements; full serving remains unapproved')

if __name__ == '__main__':
    main()
