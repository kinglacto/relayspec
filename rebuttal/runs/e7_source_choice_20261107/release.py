#!/usr/bin/env python3
"""Manual release receipts (local). Refuses unless the stage's machine audit passed; never overwrites a receipt.

  python3 -B release.py --stage S --auditor NAME --note "what was inspected" --confirm-zero-unresolved-disagreements [--copy <node copy>]

Receipts written (validation/):
  collection_preflight -> pair_collection_T3_math_<key>_release.json (run_pair_collection's own gate; preflight key = full key)
  generation           -> generation_release.json
  alignment_preflight  -> T5_alignment_preflight_release.json {pin}
  alignment_full       -> T5_alignment_full_release.json {pin, collection_contract}; refused if any record is ineligible
                          (README 2.3 stop rule: replacement only by a dated amendment before any capture output)
  capture_T3/T5        -> capture_<pair>_release.json {collection_contract}
  fit_preflight        -> <pair>_subsete7_20261107_fivew_release.json {contract} (fit_cross's own gate), both pairs
  fit_T3/T5            -> export_<pair>_release.json {export_sha256, contract}
  proxy                -> proxy_release.json {proxies, prediction, proxies_sha256}: the prediction is LOCKED here, before
                          any evaluation output exists (e7_eval.py refuses full mapped runs without it)
  eval_preflight       -> eval_<key>_release.json for every pass-0 cell (preflight key = full key), the pass-1/2 keys
                          (O2: timing_pass substituted) and the AR keys (O1: method 'ar', checkpoint None), derived from the
                          audited preflight contracts (--copy required)
  eval                 -> eval_release.json
  closed_form_preflight -> closed_form_preflight_release.json {runs}            (Amendment A1)
  closed_form_T3/T5     -> closed_form_<pair>_release.json {folder, CF, sha}    (Amendment A1; read by e7_proxy.py)
"""
import argparse
import copy as _copy
import datetime
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402


def put(name, value):
    dest = HERE / 'validation' / name
    if dest.exists():
        raise SystemExit(f'{dest} exists; releases are immutable (write a README amendment instead)')
    E.write(dest, value)
    print('RELEASED', dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['collection_preflight', 'generation', 'alignment_preflight', 'alignment_full', 'capture_T3',
                                                        'capture_T5', 'fit_preflight', 'fit_T3', 'fit_T5', 'proxy', 'eval_preflight', 'eval',
                                                        'closed_form_preflight', 'closed_form_T3', 'closed_form_T5', 'fit_preflight_T3', 'fit_preflight_T5',
                                                        'proxy_preflight', 'capture_T6', 'closed_form_T6', 'fit_preflight_T6', 'fit_T6',
                                                        'proxy_T6', 'eval_preflight_T6', 'eval_T6'])
    ap.add_argument('--auditor', required=True)
    ap.add_argument('--note', required=True)
    ap.add_argument('--confirm-zero-unresolved-disagreements', action='store_true', required=True)
    ap.add_argument('--copy')
    a = ap.parse_args()
    audit = E.read(HERE / 'audit' / f'{a.stage}_audit.json')
    if not audit.get('passed'):
        raise SystemExit(f'{a.stage}: machine audit did not pass: {audit.get("problems")}')
    base = dict(passed=True, manual_audit=True, stage=a.stage, auditor=a.auditor, note=a.note,
                timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(), audit_sha256=E.sha(HERE / 'audit' / f'{a.stage}_audit.json'))
    s = a.stage
    if s == 'proxy_T6':   # Amendment A3.4: lock T6's proxies + every proxy's predicted 3-way ranking (lowest value = best)
        locked = E.read(HERE / 'validation/proxy_release.json')
        vals = {p: dict(locked['proxies'][p]) for p in ('T3', 'T5')}
        vals['T6'] = audit['proxies_T6']
        names = {'P1': 'P1', 'CF': 'CF', 'P2': 'P2', 'P1_step256': 'P1_step256', 'final_objective': 'final_objective_last10'}
        rankings = {n: sorted(E.E7B_PAIRS, key=lambda p: vals[p][k]) for n, k in names.items()}
        put(E.E7B_PROXY_RELEASE, dict(base, proxies=vals, predicted_ranking_best_first=rankings, primary='P1',
                                      rule='README Amendment A3.5: lower proxy value -> higher final HM TPS and mean tau; scored pairwise with the E7 section 2.5 rule',
                                      e7_proxy_release_sha256=E.sha(HERE / 'validation/proxy_release.json'),
                                      proxies_T6_sha256=audit['proxies_T6_sha256']))
        return
    if s == 'eval_preflight_T6':   # Amendment A3: pass-0 keys of the four T6 cells only (no O2, no AR)
        if not a.copy:
            raise SystemExit('--copy is required')
        n = 0
        for f in sorted((Path(a.copy) / 'preflight_eval').glob('*/part0.json')):
            c = E.read(f)['contract']
            if c['case']['pair'] != 'T6':
                continue
            assert c['timing_pass'] == 0 and c['method'] == 'mapped'
            key = E.digest(c)
            put(f'eval_{key}_release.json', dict(base, contract=key, derived_from=f.parent.name,
                                                 fields=dict(pair='T6', eval=c['case']['eval'], method='mapped', timing_pass=0)))
            n += 1
        assert n == 4, n
        return
    if s == 'eval_T6':
        put('eval_T6_release.json', base)
        return
    if s == 'collection_preflight':
        put(f"pair_collection_{E.GEN_PAIR}_{E.DOMAIN}_{audit['contract']}_release.json", dict(base, contract=audit['contract']))
    elif s == 'generation':
        put('generation_release.json', dict(base, contract=audit['contract'], rollouts=audit['rollouts']))
    elif s == 'alignment_preflight':
        put('T5_alignment_preflight_release.json', dict(base, pin=audit['pin'], collection_contract=audit['collection_contract']))
    elif s == 'alignment_full':
        if audit['ineligible']:
            raise SystemExit('ineligible records present: stop rule (README 2.3)')
        put('T5_alignment_full_release.json', dict(base, pin=audit['pin'], collection_contract=audit['collection_contract'], ineligible=[]))
    elif s.startswith('capture_'):
        put(f'{s}_release.json', dict(base, collection_contract=audit['collection_contract'], pin=audit.get('pin')))
    elif s.startswith('fit_preflight_'):   # A1: one pair (fit_cross's own gate)
        pair = s.split('_')[-1]
        put(f'{E.run_id(pair)}_release.json', dict(base, contract=audit['contract']))
    elif s == 'proxy_preflight':
        put('proxy_preflight_release.json', dict(base, proxies=audit['proxies']))
    elif s == 'fit_preflight':
        for pair, contract in audit['contracts'].items():
            put(f'{E.run_id(pair)}_release.json', dict(base, contract=contract))
    elif s.startswith('fit_'):
        pair = s.split('_')[1]
        put(f'export_{pair}_release.json', dict(base, export_sha256=audit['export_sha256'], contract=audit['contract'], run=audit['run']))
    elif s == 'proxy':
        put('proxy_release.json', dict(base, proxies=audit['proxies'], prediction=audit['prediction'], proxies_sha256=audit['proxies_sha256']))
    elif s == 'closed_form_preflight':   # Amendment A1
        put('closed_form_preflight_release.json', dict(base, runs=audit['runs']))
    elif s.startswith('closed_form_'):    # Amendment A1: closed_form_T3 / closed_form_T5
        pair = s.split('_')[-1]
        put(f'closed_form_{pair}_release.json', dict(base, **audit['runs'][pair]))
    elif s == 'eval_preflight':
        if not a.copy:
            raise SystemExit('--copy is required for eval_preflight')
        audited = {}
        for f in sorted((Path(a.copy) / 'preflight_eval').glob('*/part0.json')):
            c = E.read(f)['contract']
            audited[(c['case']['pair'], Path(c['case']['eval']).stem.split('_')[0])] = (f.parent.name, c)
        keys = []
        for pair in E.PAIRS:
            src_name, src = next(v for k, v in sorted(audited.items()) if k[0] == pair)
            for task in E.TASKS:
                origin, c = audited.get((pair, task), (None, None))
                if c is None:   # T3 gsm/code: the audited contract of the same pair with case.eval / eval_sha substituted
                    rel = f'experiments/dflash_phase2_20260913/data/workloads/llama/{task}_confirmation.json'
                    c = _copy.deepcopy(src)
                    c['case']['eval'], c['eval_sha'] = rel, E.PINS[rel]
                    origin = f'{src_name} (eval substituted)'
                if c['timing_pass'] != 0:
                    raise SystemExit(f'preflight contract {origin} is not pass 0')
                variants = [dict(_copy.deepcopy(c), timing_pass=r) for r in (0, 1, 2)]
                if pair == 'T3':
                    variants.append(dict(_copy.deepcopy(c), method='ar', checkpoint_sha=None))
                for v in variants:
                    key = E.digest(v)
                    keys.append(key)
                    put(f'eval_{key}_release.json', dict(base, contract=key, derived_from=origin,
                                                         fields=dict(pair=pair, eval=v['case']['eval'], method=v['method'], timing_pass=v['timing_pass'])))
        print(len(keys), 'evaluation releases staged')
    else:
        put('eval_release.json', base)


if __name__ == '__main__':
    main()
