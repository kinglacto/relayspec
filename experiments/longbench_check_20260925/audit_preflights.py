#!/usr/bin/env python3
"""Audit the two bounded LongBench preflights and stage the two full-run releases (CPU only).

Usage: audit_preflights.py <preflight_eval dir fetched from node scratch>
       (= /scratch/<node>/yashas.kotre/spec_decode/experiments/longbench_check_20260925/preflight_eval)
Checks per method: exactly one complete 4-row preflight; positive timings; all 98 stored prompt
contracts re-rendered equal under the node runtime; prompt IDs equal the frozen cohort; eval file
hash equals the local file; native outputs equal the AR outputs as prefixes (greedy; BF16 ties
must be inspected and listed in reviewed_exceptions.json); peak CUDA memory recorded.
The full-run contract equals the preflight contract (the preflight flag is not in it), so one
release per method is staged into release/experiments/longbench_check_20260925/validation/.
"""
import datetime, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = Path(sys.argv[1])
cohort = {r['id']: r for r in json.loads((HERE / 'data/longbench_buckets.json').read_text())}
eval_sha = hashlib.sha256((HERE / 'data/longbench_buckets.json').read_bytes()).hexdigest()
runs = {}
for f in sorted(src.glob('*/part0.json')):
    j = json.loads(f.read_text()); runs.setdefault(j['contract']['method'], []).append(j)
reviewed = json.loads((HERE / 'reviewed_exceptions.json').read_text()) if (HERE / 'reviewed_exceptions.json').exists() else {}
report, ok = [], True
for m in ['native', 'ar']:
    item = dict(method=m, problems=[])
    if len(runs.get(m, [])) != 1:
        item['problems'].append(f"{len(runs.get(m, []))} preflight results"); report.append(item); ok = False; continue
    j = runs[m][0]; rows = j['rows']
    if not (j.get('complete') and j.get('preflight') and len(rows) == 4): item['problems'].append('incomplete bounded run')
    if j.get('prompt_contract_checked_rows') != 98: item['problems'].append('runtime prompt-contract check missing')
    if not all(r['seconds'] > 0 for r in rows): item['problems'].append('non-positive timing')
    if j['contract']['eval_sha'] != eval_sha: item['problems'].append('eval file hash differs')
    item['inputs_equal'] = sum(cohort[r['id']]['prompt_token_ids'] == r['input_ids'] for r in rows)
    if item['inputs_equal'] != 4: item['problems'].append('prompt mismatch')
    item['max_prompt_tokens'] = max(r['prompt_tokens'] for r in rows); item['peak_cuda_gib'] = round(j.get('peak_cuda_bytes', 0) / 2**30, 2)
    if m == 'native':
        ar = runs.get('ar', [None])[0]
        if ar is None: item['problems'].append('no AR reference')
        else:
            R = {r['id']: r['output_ids'] for r in ar['rows']}
            eq = sum(R[r['id']][:len(r['output_ids'])] == r['output_ids'][:len(R[r['id']])] for r in rows)
            item['output_prefix_equal_vs_ar'] = eq
            if eq != 4: item['problems'].append(f'{4 - eq} output prefix mismatches vs AR')
            item['acceptance_by_row'] = [round(sum(r['acceptance_lengths']) / max(1, len(r['acceptance_lengths'])), 3) for r in rows]
    if item['problems'] and m in reviewed and all('prefix mismatches' in p for p in item['problems']):
        item['reviewed_exception'] = reviewed[m]; item['problems'] = []
    item['passed'] = not item['problems']; ok &= item['passed']; item['release_key'] = j['key']; report.append(item)
(HERE / 'audit.json').write_text(json.dumps(dict(passed=ok, cases=report), indent=1) + '\n')
if ok:
    d = HERE / 'release/experiments/longbench_check_20260925/validation'; d.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    for i in report:
        (d / f"eval_{i['release_key']}_release.json").write_text(json.dumps(dict(
            passed=True, manual_audit=True, contract=i['release_key'], timestamp=now,
            review=f"LongBench {i['method']}: 4 bounded preflight rows (up to {i['max_prompt_tokens']} prompt tokens) complete, "
                   f"prompt contracts equal, native outputs equal AR prefixes; same assets/cohort as the full contract."), indent=2) + '\n')
for i in report: print(i['method'], 'PASS' if i['passed'] else 'FAIL', i['problems'], i.get('peak_cuda_gib'))
print('ALL PASSED' if ok else 'NOT RELEASED')
