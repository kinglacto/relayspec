#!/usr/bin/env python3
"""Machine audits of every E7 gate (local, CPU, read-only node copy). Writes audit/<stage>_audit.json; release.py then
records the manual review. A passing machine audit is necessary, not sufficient (README section 7).

  python3 -B audit_e7.py --stage {collection_preflight,generation,alignment_preflight,alignment_full,capture_T3,capture_T5,
                                  fit_preflight,fit_T3,fit_T5,proxy,eval_preflight,eval} <copy> [--out DIR]
<copy> = node copy of this package folder (rsync without features/, alignment_cache/, *.pt except preflight features;
README "Fetching").
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

WIDTH = {'T3': (15360, 20480), 'T5': (15360, 12800)}


def gen_folder(copy, preflight=False):
    base = Path(copy) / ('preflight_pair_collection' if preflight else 'pair_collection') / E.GEN_PAIR / E.DOMAIN
    keys = sorted(p for p in base.glob('*') if p.is_dir()) if base.exists() else []
    if len(keys) != 1:
        raise RuntimeError(f'expected one collection contract under {base}, found {[k.name for k in keys]}')
    return keys[0]


def check_rollouts(folder, key, expect, problems, caps=None):
    files = sorted((folder / 'rollouts').glob('*.json'))
    if len(files) != expect:
        problems.append(f'{len(files)} rollouts, expected {expect}')
    lengths, cap_hits = [], 0
    for f in files:
        r = E.read(f)
        if r['contract'] != key or r['full_ids'] != r['prompt_token_ids'] + r['output_ids'] or r['finish_reason'] not in ('stop', 'length'):
            problems.append(f'rollout {f.name} malformed'); continue
        cap = r.get('cap', 4096)
        if not 0 < len(r['output_ids']) <= cap or (r['finish_reason'] == 'length' and len(r['output_ids']) != cap):
            problems.append(f'rollout {f.name} length/finish')
        lengths.append(len(r['output_ids'])); cap_hits += r['finish_reason'] == 'length'
    return dict(rollouts=len(files), mean_response_tokens=sum(lengths) / max(1, len(lengths)), cap_hits=cap_hits,
                short_responses=sum(l < 2 for l in lengths))


def contract_checks(folder, problems):
    c = E.read(folder / 'contract.json')
    if E.digest(c) != folder.name:
        problems.append('contract digest != folder key')
    if c.get('e7_rendering', {}).get('date_string') != E.LLAMA_DATE or c['pair'] != E.GEN_PAIR or c['selected_count'] != E.COUNT:
        problems.append('contract rendering/pair/count')
    if c['train_manifest_sha256'] != E.sha(HERE / 'data/frozen/math_train.json'):
        problems.append('frozen cohort hash differs')
    if c['case']['target'] != E.LLAMA3B or c['response_cap'] != 4096 or c['seed'] != 42:
        problems.append('generation case/cap/seed')
    return c


def capture_checks(cap_folder, key, preflight, pair, problems, expect):
    s = E.read(cap_folder / 'capture_summary.json')
    if not (s.get('complete') and s.get('contract') == key and s.get('records') == expect):
        problems.append(f'{pair}: capture summary {dict((k, s.get(k)) for k in ("complete", "records", "contract"))}')
    if not preflight and s.get('skipped'):
        problems.append(f'{pair}: skipped records in the full capture')
    out = dict(records=s.get('records'), skipped=len(s.get('skipped', [])))
    if preflight:
        import torch
        shapes = []
        for f in sorted((cap_folder / 'features').glob('*_target.pt')):
            t = torch.load(f, weights_only=True, map_location='cpu')
            src = torch.load(str(f).replace('_target.pt', '_source.pt'), weights_only=True, map_location='cpu')
            ok = (t['features'].shape[1], src['features'].shape[1]) == WIDTH[pair] and len(t['features']) == len(src['features']) == len(t['positions']) \
                and t['positions'] == sorted(set(t['positions'])) and t['fingerprint'] == src['fingerprint'] == key and bool(torch.isfinite(t['features']).all())
            if not ok:
                problems.append(f'{pair}: feature record {f.name} shape/positions/fingerprint')
            shapes.append([len(t['features']), t['features'].shape[1], src['features'].shape[1]])
        out['feature_shapes'] = shapes
        if len(shapes) != expect:
            problems.append(f'{pair}: {len(shapes)} feature pairs, expected {expect}')
    return out


def stage_collection_preflight(copy):
    problems = []
    folder = gen_folder(copy, True)
    c = contract_checks(folder, problems)
    roll = check_rollouts(folder, folder.name, 6, problems)
    caps = {}
    for p in E.PAIRS:
        caps[p] = capture_checks(folder / f'capture_{p}', folder.name, True, p, problems, 5)
    return dict(passed=not problems, problems=problems, contract=folder.name, rollouts=roll, captures=caps,
                artifacts=len(c['artifacts']), e7_rendering=c['e7_rendering'])


def stage_generation(copy):
    problems = []
    folder = gen_folder(copy)
    contract_checks(folder, problems)
    s = E.read(folder / 'generation_summary.json')
    if not (s.get('complete') and not s.get('preflight') and s.get('records') == E.COUNT and s.get('contract') == folder.name):
        problems.append(f'generation summary {s}')
    roll = check_rollouts(folder, folder.name, E.COUNT, problems)
    if roll['short_responses']:
        problems.append(f"{roll['short_responses']} responses shorter than 2 tokens (README 2.3 stop rule)")
    return dict(passed=not problems, problems=problems, contract=folder.name, rollouts=roll)


def stage_alignment(copy, full):
    problems = []
    folder = gen_folder(copy)
    reports = sorted((Path(copy) / 'node_reports/alignment').glob('T5_alignment_shard*.json' if full else 'T5_alignment_preflight.json'))
    if not reports:
        return dict(passed=False, problems=['no alignment report'])
    pins = {E.read(r)['pin'] for r in reports}
    if len(pins) != 1:
        problems.append(f'pins differ across reports: {pins}')
    ids, errors = [], []
    for r in reports:
        d = E.read(r)
        if d['collection_contract'] != folder.name or not d['complete']:
            problems.append(f'{r.name}: contract/complete')
        ids += d['record_ids']; errors += d['alignment_errors']
    if full:
        expected = {x['id'] for x in E.read(HERE / 'data/frozen/math_train.json')['rows']}
        if len(ids) != len(set(ids)) or set(ids) != expected:
            problems.append(f'coverage: {len(set(ids))} unique of {E.COUNT} (duplicates {len(ids) - len(set(ids))})')
        shard_counts = {E.read(r)['shard_count'] for r in reports}
        if shard_counts != {len(reports)}:
            problems.append(f'shard reports {len(reports)} vs shard_count {shard_counts}')
    if errors:
        problems.append(f'{len(errors)} records failed alignment (ineligible; README 2.3 stop rule)')
    return dict(passed=not problems, problems=problems, pin=pins.pop() if len(pins) == 1 else None, collection_contract=folder.name,
                records=len(ids), errors=errors, ineligible=[e['id'] for e in errors])


def stage_capture(copy, pair):
    problems = []
    folder = gen_folder(copy)
    out = capture_checks(folder / f'capture_{pair}', folder.name, False, pair, problems, E.COUNT)
    rep = Path(copy) / f'node_reports/capture/{pair}_full.json'
    if not rep.exists():
        problems.append('capture node report missing')
    else:
        r = E.read(rep)
        if r['config_sha256'] != E.digest(E.config(pair)) or r['generation_contract'] != folder.name:
            problems.append('capture report config/contract')
        out['pin'] = r.get('pin')
    return dict(passed=not problems, problems=problems, collection_contract=folder.name, **out)


def stage_fit(copy, pair, preflight):
    problems = []
    run = E.run_id(pair)
    fit = Path(copy) / ('preflight' if preflight else 'fits') / run
    s = E.read(fit / 'summary.json')
    want = 2 if preflight else E.STEPS
    hist = s.get('history', [])
    if not (s.get('complete') and s.get('preflight') == preflight and s.get('updates') == want):
        problems.append(f'summary {dict((k, s.get(k)) for k in ("complete", "preflight", "updates"))}')
    if not all(math.isfinite(h['loss']) for h in hist):
        problems.append('non-finite logged loss')
    if not preflight and not (hist and hist[-1]['loss'] < hist[0]['loss']):
        problems.append('loss did not decrease')
    ex = E.read(fit / 'export/export.json')
    if ex['pair'] != pair or ex['expansion_contract'] != s['contract'] or ex['layers'] != E.config(pair)['target_layers']:
        problems.append('export.json pair/contract/layers')
    snap = Path(copy) / 'proxy_snapshots' / (run + ('_preflight' if preflight else '')) / 'watch_report.json'
    w = E.read(snap) if snap.exists() else {'missing': ['report']}
    if w['missing']:
        problems.append(f"snapshot watcher missed {w['missing']}")
    man = E.read(Path(copy) / 'manifests' / f'{pair}_{E.SUBSET}.json')
    if len(man['items']) != E.COUNT or man['pair'] != pair:
        problems.append('manifest')
    return dict(passed=not problems, problems=problems, run=run, contract=s['contract'], updates=s.get('updates'),
                first_loss=hist[0]['loss'] if hist else None, last_loss=hist[-1]['loss'] if hist else None,
                training_seconds=s.get('training_seconds'), snapshots=w.get('captured'),
                export_sha256=E.sha(fit / 'export/overrides.safetensors') if (fit / 'export/overrides.safetensors').exists() else None)


def stage_fit_preflight(copy):
    res = {p: stage_fit(copy, p, True) for p in E.PAIRS}
    pf = Path(copy) / 'proxy/proxies_preflight.json'
    problems = [f'{p}: {x}' for p in E.PAIRS for x in res[p]['problems']] + ([] if pf.exists() else ['proxy preflight output missing'])
    return dict(passed=not problems, problems=problems, contracts={p: res[p]['contract'] for p in E.PAIRS}, fits=res)


def stage_proxy(copy):
    d = E.read(Path(copy) / 'proxy/proxies.json')
    problems = []
    for p in E.PAIRS:
        x = d[p]
        if not all(math.isfinite(v) for v in (x['P1'], x['P2'], x['final_objective_last10'])):
            problems.append(f'{p}: non-finite proxy')
        if len(x['probe_manifest_indices']) != E.PROBE:
            problems.append(f'{p}: probe size')
    if d['T3']['probe_ids_sha256'] != d['T5']['probe_ids_sha256']:
        problems.append('probe records differ between pairs')
    return dict(passed=not problems, problems=problems, proxies={p: {k: d[p][k] for k in ('P1', 'P2', 'final_objective_last10')} for p in E.PAIRS},
                prediction=d['prediction'], proxies_sha256=E.sha(Path(copy) / 'proxy/proxies.json'))


def stage_eval(copy, preflight):
    import verify_contracts as V
    problems, cells = [], {}
    folder = Path(copy) / ('preflight_eval' if preflight else 'evaluations')
    for f in sorted(folder.glob('*/part0.json')):
        d = E.read(f)
        c = d['contract']
        pair, task = c['case']['pair'], Path(c['case']['eval']).stem.split('_')[0]
        name = f"{pair}_{task}_{c['method']}_p{c['timing_pass']}"
        n = 8 if preflight else 128
        if not d['complete'] or len(d['rows']) != n or d['key'] != f.parent.name:
            problems.append(f'{name}: incomplete'); continue
        problems += [f'{name}: {x}' for x in V.check_contract(c)]
        if c['method'] == 'mapped' and c['checkpoint_sha'] != E.read(HERE / 'validation' / f'export_{pair}_release.json')['export_sha256']:
            problems.append(f'{name}: checkpoint is not the released export')
        cells[name] = dict(key=d['key'], rows=len(d['rows']))
    expect = 6 if preflight else 8
    if len(cells) < expect:
        problems.append(f'{len(cells)} evaluation cells, expected >= {expect}')
    return dict(passed=not problems, problems=problems, cells=cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['collection_preflight', 'generation', 'alignment_preflight', 'alignment_full', 'capture_T3',
                                                        'capture_T5', 'fit_preflight', 'fit_T3', 'fit_T5', 'proxy', 'eval_preflight', 'eval'])
    ap.add_argument('copy')
    ap.add_argument('--out', default=str(HERE / 'audit'))
    a = ap.parse_args()
    s = a.stage
    if s == 'collection_preflight':
        res = stage_collection_preflight(a.copy)
    elif s == 'generation':
        res = stage_generation(a.copy)
    elif s.startswith('alignment'):
        res = stage_alignment(a.copy, s == 'alignment_full')
    elif s.startswith('capture_'):
        res = stage_capture(a.copy, s.split('_')[1])
    elif s == 'fit_preflight':
        res = stage_fit_preflight(a.copy)
    elif s.startswith('fit_'):
        res = stage_fit(a.copy, s.split('_')[1], False)
    elif s == 'proxy':
        res = stage_proxy(a.copy)
    else:
        res = stage_eval(a.copy, s == 'eval_preflight')
    res['audit_sha256'] = E.sha(__file__)
    E.write(Path(a.out) / f'{s}_audit.json', res)
    print(s, 'MACHINE_AUDIT_PASS' if res['passed'] else 'MACHINE_AUDIT_FAIL', json.dumps(res['problems'])[:2000])
    return 0 if res['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
