#!/usr/bin/env python3
"""Gate G3 (CPU, local): audit the bounded evaluation preflights and stage per-contract releases.
Adapted from e3_t4_mixed_20261107/audit_eval_preflights.py (itself from e2a audit_preflights.py).

  audit_eval.py <copy of the node package dir> --dry-run
  audit_eval.py <copy> --auditor NAME --note TEXT --confirm-zero-unresolved-disagreements [--e6-extra-passes] [--t4]
                [--mse32-lr1e4]      (optional cells only when their optional flag was set and they were run)

<copy> needs only <node pkg>/preflight_eval/*/part0.json (rsync from /scratch/node08/yashas.kotre/spec_decode/rebuttal/
runs/t1_objectives_20261107/preflight_eval on the login node). Every planned cell (arm x task; native x task) must have
exactly one complete 8-row bounded preflight with caps 1/16/64/64/64/64/64/2048, finite positive timings, valid
acceptance traces, prompt token IDs equal to the original cohort file, the canonical T1 (or T4) case, eval/warmup
hashes = the original files, cap 2048, temperature 0, seed 0, pass 0, the pinned evaluator code, and (mapped) the
checkpoint sha256 recorded in that arm's fit receipt (validation/fit_<arm>_receipt.json). Mapped-vs-native greedy
output agreement is informational (listed for manual review).
Releases (only if every cell passes; never overwritten): validation/eval_<key>_release.json for
  native: confirmation passes 0/1/2; mapped arms: confirmation pass 0 (+ passes 1/2 for E6 arms with --e6-extra-passes);
  E5 arms additionally the dev-subset key (development file, rows[0::4]) used for the lambda selection.
"""
import argparse
import copy
import datetime
import math
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402

CAPS = [1, 16, 64, 64, 64, 64, 64, 2048]


def plan_cells(t4, mse32_lr1e4=False):
    cells = []
    arms = [k for k, v in T.ARMS.items() if v['pair'] == 'T1' and not v.get('optional')]
    arms += ['e10_mse32_lr1e-4'] if mse32_lr1e4 else []
    arms += list(T.T4_ARMS) if t4 else []
    for arm in arms + ['native'] + (['native_t4'] if t4 else []):
        pair = 'T4' if arm in T.T4_ARMS or arm == 'native_t4' else 'T1'
        for task in T.TASKS:
            cells.append(dict(arm=arm, task=task, pair=pair, method='native' if arm.startswith('native') else 'mapped'))
    return cells


def receipts():
    out = {}
    for arm in T.ARMS:
        p = PKG / 'validation' / f'fit_{arm}_receipt.json'
        if p.is_file():
            out[arm] = T.read(p)['export_sha256']
    return out


def expected_case(cell):
    cfg = T.read(T.OLD / f"configs/{cell['pair']}.json")
    native = cell['method'] == 'native'
    return dict(target=cfg['target_model'], adapter=None, tokenizer=cfg['target_model'],
                draft=cfg['native_draft'] if native else cfg['source_draft'], source_model=cfg['source_model'],
                layers=cfg['native_layers'] if native else cfg['target_layers'], eval=cfg['eval'][cell['task']],
                warmup=cfg['warmup'], pair=cell['pair'])


def release_keys(cell, contract, e6_extra):
    def key(**changes):
        cc = copy.deepcopy(contract)
        cc.update(changes)
        return T.digest(cc)
    passes = [0, 1, 2] if cell['method'] == 'native' else ([0, 1, 2] if (e6_extra and cell['arm'] in T.E6_ARMS) else [0])
    keys = [('confirmation', r, key(timing_pass=r)) for r in passes]
    if cell['arm'] in T.E5_ARMS:
        dev = T.DEV_FILES[cell['task']]
        keys.append(('dev', 0, key(timing_pass=0, case=dict(contract['case'], eval=dev, cohort=T.DEV_MARKER),
                                   eval_sha=T.sha(T.ROOT / dev))))
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--auditor')
    ap.add_argument('--note')
    ap.add_argument('--confirm-zero-unresolved-disagreements', action='store_true')
    ap.add_argument('--e6-extra-passes', action='store_true')
    ap.add_argument('--t4', action='store_true')
    ap.add_argument('--mse32-lr1e4', action='store_true')
    a = ap.parse_args()
    if not a.dry_run and not (a.auditor and a.note and a.confirm_zero_unresolved_disagreements):
        raise SystemExit('a release needs --auditor, --note and --confirm-zero-unresolved-disagreements (or --dry-run)')
    pins = T.PINS
    shas = receipts()
    results = [T.read(f) for f in sorted((a.src / 'preflight_eval').glob('*/part0.json'))]
    cells = plan_cells(a.t4, a.mse32_lr1e4)

    def matches(cell, v):
        c = v['contract']
        if c['case'].get('pair') != cell['pair'] or c['case'].get('eval') != expected_case(cell)['eval'] or c['method'] != cell['method']:
            return False
        return cell['method'] == 'native' or c['checkpoint_sha'] == shas.get(cell['arm'])

    report, releases, ok = [], [], True
    native = {}
    for cell in cells:
        found = [v for v in results if matches(cell, v)]
        item = dict(arm=cell['arm'], task=cell['task'], problems=[])
        if cell['method'] == 'mapped' and cell['arm'] not in shas:
            item['problems'].append('no fit receipt (validation/fit_<arm>_receipt.json)')
        if len(found) != 1:
            item['problems'].append(f'{len(found)} preflight results')
            item['passed'] = False
            ok = False
            report.append(item)
            continue
        v = found[0]
        c, rows = v['contract'], v['rows']
        if not (v.get('complete') and v.get('preflight') and len(rows) == 8 and v.get('workers') == 1):
            item['problems'].append('incomplete bounded run')
        if [r['cap'] for r in rows] != CAPS:
            item['problems'].append('caps')
        for r in rows:
            if not r['output_ids'] or len(r['output_ids']) > r['cap']:
                item['problems'].append(f"{r['id']}: output length")
            if not (math.isfinite(r['seconds']) and r['seconds'] > 0):
                item['problems'].append(f"{r['id']}: timing")
            acc = r.get('acceptance_lengths', [])
            if r['cap'] == 1:
                if acc:
                    item['problems'].append(f"{r['id']}: cap-1 acceptance trace")
            elif not acc or not all(math.isfinite(x) and 1 <= x <= 16 for x in acc):
                item['problems'].append(f"{r['id']}: acceptance trace")
        want = expected_case(cell)
        if c['case'] != want:
            item['problems'].append(f"case differs from the canonical {cell['pair']} case")
        if c['eval_sha'] != T.sha(T.ROOT / want['eval']) or c['warmup_sha'] != T.sha(T.ROOT / want['warmup']):
            item['problems'].append('eval/warmup hash differs from the original file')
        if c['timing_pass'] != 0 or c['cap'] != 2048 or c['temperature'] != 0.0 or c['seed'] != 0 or c.get('timing_smoke'):
            item['problems'].append('timing pass / cap / temperature / seed / smoke')
        if c['code'].get('evaluate.py') != pins['experiments/paper_expansion_20260919/evaluate.py'] or \
                c['code'].get('common.py') != pins['experiments/paper_expansion_20260919/common.py']:
            item['problems'].append('canonical evaluator code differs from the pinned file')
        cohort = {r['id']: r.get('prompt_token_ids') for r in T.read(T.ROOT / want['eval'])}
        item['inputs_equal'] = sum(cohort.get(r['id']) == r['input_ids'] for r in rows)
        if item['inputs_equal'] != 8:
            item['problems'].append('prompt mismatch with the original cohort')
        item['samples'] = [dict(id=r['id'], cap=r['cap'], output_tokens=len(r['output_ids']), text=r['text'][:400])
                           for r in (rows[1], rows[-1])] if len(rows) == 8 else []
        item['tau_bounded'] = (sum(sum(r['acceptance_lengths']) for r in rows) /
                               max(1, sum(len(r['acceptance_lengths']) for r in rows)))
        if cell['method'] == 'native':
            native[(cell['pair'], cell['task'])] = {r['id']: r['output_ids'] for r in rows}
        item['_contract'], item['_key'] = c, v['key']
        item['passed'] = not item['problems']
        ok &= item['passed']
        report.append(item)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    for item, cell in zip(report, cells):
        if '_contract' not in item:
            continue
        ref = native.get((cell['pair'], cell['task']))
        if cell['method'] == 'mapped' and ref:
            rows = [r for r in results if r['key'] == item['_key']][0]['rows']
            item['info_output_equal_vs_native'] = sum(ref.get(r['id']) == r['output_ids'] for r in rows)
        keys = release_keys(cell, item.pop('_contract'), a.e6_extra_passes)
        if keys[0][2] != item.pop('_key'):
            raise SystemExit('pass-0 confirmation key must equal the preflight key')
        item['release_keys'] = [dict(cohort=k[0], timing_pass=k[1], key=k[2]) for k in keys]
        for cohort, r, k in keys:
            releases.append(dict(passed=True, manual_audit=True, contract=k, preflight_key=keys[0][2], cohort=cohort,
                                 timing_pass=r, arm=cell['arm'], task=cell['task'], timestamp=now, reviewer=a.auditor,
                                 review_note=a.note, unresolved_disagreements=0))
    T.write(PKG / 'audit/eval_preflight_audit.json', dict(passed=ok, dry_run=a.dry_run, cells=report))
    for i in report:
        print(f"{i['arm']:<20} {i['task']:<5} {'PASS' if i['passed'] else 'FAIL'} inputs={i.get('inputs_equal')} "
              f"tau8={i.get('tau_bounded', float('nan')):.2f} eq_native={i.get('info_output_equal_vs_native')} {i['problems'][:2]}")
    written = 0
    if ok and not a.dry_run:
        for r in releases:   # existing receipts (e.g. core cells when optional cells are added later) are kept, never rewritten
            path = PKG / 'validation' / f"eval_{r['contract']}_release.json"
            if path.exists():
                if T.read(path).get('contract') != r['contract']:
                    raise SystemExit(f'{path} exists with a different contract')
                continue
            T.write(path, r)
            written += 1
    print('ALL PASSED' if ok else 'NOT RELEASED', f"{len(releases) if ok else 0} release keys "
          f"{'computed (dry run)' if a.dry_run else f'({written} new receipts written, existing ones kept)'}")


if __name__ == '__main__':
    main()
