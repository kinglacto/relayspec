#!/usr/bin/env python3
"""Audit the 5 temperature-1 AR preflights and stage per-contract releases (CPU only).

Usage: audit_preflights.py <preflight_eval dir fetched from node08 scratch>
Each <key>/part0.json is matched to its plan cell by (target, eval file). Checks:
- one complete bounded 8-row preflight per cell; positive timings; method ar; temperature 1, top-p 1,
  top-k 0, cap 2048, timing pass 0;
- the contract's case, eval-file sha, target/draft configs, upstream code, asset hashes and package
  versions equal those of the canonical temperature-1 unadapted-drafter run of the same cell
  (experiments/paper_expansion_20260919/evaluations), so AR runs on the identical setup;
- every prompt's token IDs equal that canonical run's token IDs for the same prompt;
- AR semantics: first token from prefill, then exactly one 1-token step per further token; non-empty outputs within cap.
Sampled outputs are not compared with any reference (temperature 1). The full contract differs from the
preflight only by --preflight, which is not part of the contract, so the release key is the preflight key.
"""
import datetime, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'experiments/paper_expansion_20260919'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    src = Path(sys.argv[1])
    plan = json.loads((HERE / 'plan.json').read_text())
    canon = {}
    for f in EXP.glob('evaluations/*/part0.json'):
        j = json.loads(f.read_text()); c = j['contract']
        if c.get('temperature') == 1.0 and c['method'] == 'native' and not c['case'].get('pair') and j.get('complete') \
                and c['timing_pass'] == 0 and len(j['rows']) == 128:
            canon[(c['case']['target'], c['case']['eval'])] = j
    found = {}
    for f in sorted(src.glob('*/part0.json')):
        j = json.loads(f.read_text()); found.setdefault((j['contract']['case']['target'], j['contract']['case']['eval']), []).append(j)
    report, releases, ok = [], [], True
    for p in plan:
        pair = 'model_staging/dflash_qwen3_4b' if p['size'] == '4b' else 'model_staging/dflash_qwen3_8b'
        ref = next(v for (t, e), v in canon.items() if t == pair + '/target' and p['domain'] in e.split('/')[-1].split('_')[0]
                   and (('qwen8b_data' in e) == (p['size'] == '8b')))
        key_ = (ref['contract']['case']['target'], ref['contract']['case']['eval'])
        runs = found.get(key_, []); item = dict(tag=p['tag'], problems=[], reference_key=ref['key'])
        if len(runs) != 1:
            item['problems'].append(f'{len(runs)} preflight results'); ok = False; report.append(item); continue
        j = runs[0]; c = j['contract']; rc = ref['contract']; rows = j['rows']
        if not (j.get('complete') and j.get('preflight') and len(rows) == 8): item['problems'].append('incomplete bounded run')
        if not all(r['seconds'] > 0 for r in rows): item['problems'].append('non-positive timing')
        if (c['method'], c['temperature'], c['top_p'], c['top_k'], c['cap'], c['timing_pass']) != ('ar', 1.0, 1, 0, 2048, 0):
            item['problems'].append('not a temperature-1 AR pass-0 contract')
        for k in ['case', 'eval_sha', 'target_config_sha', 'draft_config_sha', 'upstream_sha', 'artifact_sha256', 'versions',
                  'warmup_sha', 'seed', 'sampling_seed_policy', 'timer_contract', 'precision', 'attention', 'engine']:
            if c.get(k) != rc.get(k): item['problems'].append(f'{k} differs from the canonical T=1 run')
        if c['eval_sha'] != sha(ROOT / c['case']['eval']): item['problems'].append('eval file hash differs from local copy')
        R = {r['id']: r['input_ids'] for r in ref['rows']}
        item['inputs_equal'] = sum(R.get(r['id']) == r['input_ids'] for r in rows)
        if item['inputs_equal'] != 8: item['problems'].append('prompt token IDs differ from the canonical run')
        # AR: the first token comes from prefill, then one verification step per further token, each emitting 1 token.
        if not all(set(r['acceptance_lengths']) <= {1} and len(r['acceptance_lengths']) == len(r['output_ids']) - 1
                   and 0 < len(r['output_ids']) <= r['cap'] for r in rows):
            item['problems'].append('AR semantics violated (acceptance != 1 or empty/over-cap output)')
        item['passed'] = not item['problems']; ok &= item['passed']
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        releases.append(dict(passed=True, manual_audit=True, contract=j['key'], preflight_key=j['key'], timestamp=now,
                             review=f"T=1 AR {p['tag']}: 8 length-stratified bounded outputs; case, assets, code, versions and prompt "
                                    f"token IDs equal the canonical T=1 unadapted-drafter run {ref['key'][:12]}; AR emits one token per step."))
        item['release_key'] = j['key']; report.append(item)
    (HERE / 'audit.json').write_text(json.dumps(dict(passed=ok, cases=report), indent=1) + '\n')
    if ok:
        d = HERE / 'release/experiments/ar_t1_lora_20260926/validation'; d.mkdir(parents=True, exist_ok=True)
        for r in releases: (d / f"eval_{r['contract']}_release.json").write_text(json.dumps(r, indent=2) + '\n')
    for i in report: print(i['tag'], 'PASS' if i.get('passed') else 'FAIL', i.get('inputs_equal'), i['problems'])
    print('ALL PASSED' if ok else 'NOT RELEASED', len(releases) if ok else 0, 'releases staged')


if __name__ == '__main__':
    main()
