#!/usr/bin/env python3
"""E2b gate G3: audit the 8 bounded evaluation preflights and stage the per-contract releases (CPU only, LOCAL).

Usage: e2b_audit_eval.py <fetched package copy> --reviewer NAME --note TEXT --confirm-zero-unresolved-disagreements [--dry-run]
       (<fetched package copy> = <dest>/rebuttal/runs/e2b_t2_refit_20261107 written by the eval_fetch_pf job; it holds
        preflight_eval/, preflight_evaluations/ and validation/ incl. T2_codealpaca_fit_receipt.json)
Per plan cell (plan.json, 4 cohorts x native/mapped), all must pass:
  * exactly one complete bounded 8-row preflight at timing pass 0, caps [1,16,64,64,64,64,64,2048] in order, outputs
    non-empty and <= cap, positive finite timings
  * acceptance traces as checked by the ORIGINAL audit_fit_eval_preflight.py::audit_eval: empty at cap 1, speculative
    lengths finite in [1, 16] otherwise
  * the 8 prompts are exactly the harness's own length-stratified selection from the intended cohort file, and every
    input_ids list equals the cohort's frozen prompt token IDs
  * contract: matched -> code_sha256 == ORIGINAL harness (b9c7e39c...), warmup == original matched warmup, eval file hash
    == cohort file, no timing_pass field; canonical -> eval file/path == cohort, warmup == canonical warmup, timing_pass 0,
    temperature 0, cap 2048; mapped -> checkpoint hash == the E2b refit (fit receipt), native -> no checkpoint
Informational only (never a gate, never reported as a result): mapped-vs-native greedy output prefix agreement.
Releases (written only if every cell passes and the reviewer confirms): validation/eval_<key>_release.json
  matched   one key per cell (the harness's contract has no timing pass; the same release serves passes 0/1/2)
  canonical one key per timing pass 0/1/2 (timing_pass is part of the canonical contract), as in E2a.
"""
import argparse
import copy
import datetime
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import (CANONICAL_WARMUP_SHA, COHORTS, ORIGINAL_HARNESS_SHA, ORIGINAL_WARMUP_SHA, PKG, PREFLIGHT_CAPS,  # noqa: E402
                        ROOT, digest, read, sha, write)

PICK = [0, 18, 36, 54, 72, 90, 108, 127]


def cohort_path(cohort):
    return ROOT / COHORTS[cohort]['file']


def expected_prompts(cohort):
    """(ids in harness order, id -> frozen prompt ids) exactly as the harness selects its bounded preflight."""
    if COHORTS[cohort]['harness'] == 'matched':
        rows = read(cohort_path(cohort))['rows']
        ordered = sorted(rows, key=lambda r: r['prompt_tokens_by_family']['qwen'])
        return [ordered[i]['id'] for i in PICK], {r['id']: r['prompt_token_ids_by_family']['qwen'] for r in rows}
    rows = read(cohort_path(cohort))
    ordered = sorted(rows, key=lambda r: len(json.dumps(r)))
    rid = lambda r: r.get('group_id', r.get('id'))
    return [rid(ordered[i]) for i in PICK], {rid(r): r['prompt_token_ids'] for r in rows}


def load_results(src):
    out = [('canonical', f, read(f)) for f in sorted((src / 'preflight_eval').glob('*/part0.json'))]
    out += [('matched', f, read(f)) for f in sorted((src / 'preflight_evaluations').glob('*/pass0.json'))]
    return out


def matches(p, kind, j):
    c = j['contract']
    if kind != p['harness'] or c.get('method') != p['method']:
        return False
    if kind == 'canonical':
        return c['case'].get('pair') == 'T2' and c['case'].get('eval') == COHORTS[p['cohort']]['file']
    return c.get('pair') == 'T2' and c.get('domain') == 'codealpaca' and c.get('eval_sha256') == sha(cohort_path(p['cohort']))


def audit_cell(p, j, refit_sha):
    c, rows, problems = j['contract'], j['rows'], []
    if not (j.get('complete') and j.get('preflight') and len(rows) == 8):
        problems.append('incomplete bounded run')
    if [r['cap'] for r in rows] != PREFLIGHT_CAPS:
        problems.append(f"caps {[r['cap'] for r in rows]}")
    for r in rows:
        if not r['output_ids'] or len(r['output_ids']) > r['cap']:
            problems.append(f"{r['id'][:10]} output_length")
        if not math.isfinite(r['seconds']) or r['seconds'] <= 0:
            problems.append(f"{r['id'][:10]} timing")
        flat = r.get('acceptance_lengths', [])
        if r['cap'] == 1:
            if flat:
                problems.append(f"{r['id'][:10]} unexpected_cap1_acceptance")
        elif not flat or not all(math.isfinite(x) and 1 <= x <= 16 for x in flat):
            problems.append(f"{r['id'][:10]} speculative_acceptance")
    ids, prompts = expected_prompts(p['cohort'])
    if [r['id'] for r in rows] != ids:
        problems.append('preflight selection differs from the harness selection on the intended cohort')
    inputs_equal = sum(prompts.get(r['id']) == r['input_ids'] for r in rows)
    if inputs_equal != 8:
        problems.append(f'prompt token mismatch ({inputs_equal}/8)')
    mapped = p['method'] == 'mapped'
    if p['harness'] == 'matched':
        if c.get('code_sha256') != ORIGINAL_HARNESS_SHA: problems.append('harness code differs from the ORIGINAL file')
        if c.get('warmup_sha256') != ORIGINAL_WARMUP_SHA: problems.append('warmup differs from the original matched warmup')
        if c.get('eval_sha256') != sha(cohort_path(p['cohort'])): problems.append('eval file hash')
        if 'timing_pass' in c: problems.append('matched contract must not carry a timing pass')
        if c.get('checkpoint_sha256') != (refit_sha if mapped else None): problems.append('checkpoint identity')
        if digest(c) != j['key']: problems.append('key != digest(contract)')
    else:
        if c.get('eval_sha') != sha(cohort_path(p['cohort'])): problems.append('eval file hash')
        if c.get('warmup_sha') != CANONICAL_WARMUP_SHA: problems.append('warmup differs from the canonical warmup')
        if c.get('timing_pass') != 0 or c.get('temperature') != 0.0 or c.get('cap') != 2048: problems.append('pass/temperature/cap')
        if c.get('checkpoint_sha') != (refit_sha if mapped else None): problems.append('checkpoint identity')
        if ('fresh_cohort' in c['case']) != (p['cohort'] == 'code_fresh'): problems.append('fresh_cohort marker')
        if digest(c) != j['key']: problems.append('key != digest(contract)')
    return problems, inputs_equal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('--reviewer'); ap.add_argument('--note')
    ap.add_argument('--confirm-zero-unresolved-disagreements', action='store_true'); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out', default=str(PKG / 'audit_eval.json'), help='audit record (default: this package)')
    a = ap.parse_args(); src = Path(a.src).resolve()
    plan = read(PKG / 'plan.json')
    receipt = read(src / 'validation/T2_codealpaca_fit_receipt.json')
    if not receipt.get('passed'):
        raise SystemExit('fit receipt missing or failed: evaluation preflights cannot be audited')
    refit_sha = receipt['checkpoint_sha256']
    results = load_results(src)
    found = {p['tag']: [(f, j) for kind, f, j in results if matches(p, kind, j)] for p in plan}
    native = {p['cohort']: (found[p['tag']] or [(None, None)])[0][1] for p in plan if p['method'] == 'native'}
    report, releases, ok = [], [], True
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    for p in plan:
        item = dict(tag=p['tag'], harness=p['harness'], problems=[])
        runs = found[p['tag']]
        if len(runs) != 1:
            item.update(problems=[f'{len(runs)} preflight results'], passed=False); report.append(item); ok = False; continue
        f, j = runs[0]
        item['problems'], item['inputs_equal'] = audit_cell(p, j, refit_sha)
        item['file'] = str(f.relative_to(src)); item['key'] = j['key']
        if p['method'] == 'mapped' and native.get(p['cohort']):
            ref = {r['id']: r['output_ids'] for r in native[p['cohort']]['rows']}
            item['info_output_prefix_equal_vs_native'] = sum(
                ref[r['id']][:len(r['output_ids'])] == r['output_ids'][:len(ref[r['id']])] for r in j['rows'] if r['id'] in ref)
        item['passed'] = not item['problems']; ok &= item['passed']
        if p['harness'] == 'canonical':
            keys = []
            for r in p['passes']:
                cc = copy.deepcopy(j['contract']); cc['timing_pass'] = r; keys.append(digest(cc))
            assert keys[0] == j['key']
        else:
            keys = [j['key']]
        for k in keys:
            releases.append(dict(passed=True, manual_audit=True, contract=k, preflight_key=j['key'], timestamp=now,
                                 reviewer=a.reviewer, review_note=a.note, unresolved_disagreements=0,
                                 review=f"E2b {p['tag']} ({p['harness']}): 8 length-stratified bounded outputs, prompts identical to "
                                        f"the frozen cohort, refit checkpoint {refit_sha[:12] if p['method'] == 'mapped' else 'n/a'}, "
                                        'original harness code, original warmup.'))
        item['release_keys'] = keys; report.append(item)
    write(Path(a.out), dict(passed=ok, refit_checkpoint_sha256=refit_sha, cases=report))
    for i in report:
        print(f"{i['tag']:<28} {i['harness']:<9} {'PASS' if i['passed'] else 'FAIL'} inputs={i.get('inputs_equal')} "
              f"info_prefix_eq={i.get('info_output_prefix_equal_vs_native')} {i['problems']}")
    if not ok:
        raise SystemExit('NOT RELEASED: preflight audit failed')
    if a.dry_run:
        print('DRY RUN: all cells passed;', len(releases), 'releases NOT written'); return
    if not (a.confirm_zero_unresolved_disagreements and a.reviewer and a.note):
        raise SystemExit('Releases need --reviewer, --note and --confirm-zero-unresolved-disagreements after manual review')
    for r in releases:
        write(PKG / f"validation/eval_{r['contract']}_release.json", r)
    print('ALL PASSED', len(releases), 'releases staged in validation/ (ship with the next code bundle)')


if __name__ == '__main__':
    main()
