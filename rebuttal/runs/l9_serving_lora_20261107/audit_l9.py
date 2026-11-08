#!/usr/bin/env python3
"""Machine audits of every L9 gate (local, CPU, on a read-only node copy). Writes audit/<stage>[_<bankset>]_audit.json.
A passing machine audit is necessary but not sufficient: release.py records the manual review (README section 6).

  python3 -B audit_l9.py --stage bind --bankset {dry,main} <copy>
  python3 -B audit_l9.py --stage {preflight,gate,micro,full,o1,o2} <copy>

<copy> is a node copy of this package folder (rsync without banks/*.pt, banks/*/targets, cache/; README "Fetching").

Amendments (2026-11-08, README section 11):
  A1  body kernel checks must carry a passing l9_oracle record (merged-export module oracle for every adapted module
      type, compiled/CUDA-graph path vs eager path, hooks in the executed graph). G3b reads runs/l9_main_a1/ (C.trial).
  A2  the G3 tau comparisons are evaluated per request on matched output prefixes: for each pair of rows that served
      the same prompt (mixing: c1 row i vs c32 rows j with j % 8 == i; negative control: body c32 row j vs permuted c32
      row j; equivalence: KiCad rows i vs i), only the leading output tokens the two cells generated identically count,
      and on each side only the engine steps that lie entirely inside that common prefix (per-request records from
      l9_serve.install_request_recorder; the first, prefill step excluded). tau_side = tokens / steps over all pairs.
      Why: the pre-registered aggregate tau is draft-weighted and dominated by one 8,192-token KiCad request whose
      continuation differs between cells (batch-variant numerics: common prefix 104-2,916 of 8,192 tokens between c1
      and c32), so it compared different text -- the paper's own mapped arm 'failed' mixing by 7.5% on 2026-11-07.
      Aggregate tau values are still reported (reported_aggregate), not gated.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l9 as C  # noqa: E402

PAPER = C.read(HERE / 'data/reference/paper_serving_cells.json')
PAPER_CFG = next(c['resolved_configuration'] for c in PAPER['cells'] if c['method'] == 'mapped' and c['concurrency'] == 32)
MODE = {'native': 'native', 'mapped': 'mapped', 'body': 'body', 'body_r16': 'body', 'pooled_body': 'pooled', 'pooled_maps': 'pooled'}


def tau(m):
    counts = {k: v - m['before']['counts'].get(k, 0) for k, v in m['after']['counts'].items() if isinstance(v, (int, float))}
    return 1 + counts['num_accepted_tokens'] / counts['num_drafts'] if counts.get('num_drafts') else None


def load_cell(copy, bankset, arm, tag, clients, variant='full384'):
    trial = C.trial(bankset, tag)
    cell = Path(copy) / 'runs' / trial / (f'{arm}_{tag}_c{clients}' + ('' if variant == 'full384' else f'_{variant}'))
    meas = cell / 'measurements' / f'{trial}_{tag}_oracle_{MODE[arm]}_c{clients}.json'
    receipts = sorted(cell.glob('cell_receipt_*.json'))
    return cell, (C.read(meas) if meas.exists() else None), (C.read(receipts[-1]) if receipts else None)


def runtime_contract(receipt, problems, name):
    rt = (receipt or {}).get('runtime', {})
    for k, v in C.VERSIONS.items():
        if rt.get('versions', {}).get(k) != v:
            problems.append(f'{name}: version {k}={rt.get("versions", {}).get(k)}')
    for k, v in C.VLLM_SOURCES.items():
        if rt.get('vllm_source_sha256', {}).get(k) != v:
            problems.append(f'{name}: vLLM source {k} differs')
    for k, v in C.PAPER_FILES.items():
        if rt.get('paper_files', {}).get(k) != v:
            problems.append(f'{name}: paper file {k} differs')
    env = rt.get('env', {})
    for k, v in dict(SD_MAX_NUM_SEQS='32', SD_PERFORMANCE_PROFILE='optimized', VLLM_BATCH_INVARIANT='0', SD_ROUTE_MODE='oracle',
                     SD_WARMUP_MAX_ATTEMPTS='3', VLLM_USE_V2_MODEL_RUNNER='0').items():
        if env.get(k) != v:
            problems.append(f'{name}: env {k}={env.get(k)}')
    for k in ('SD_WARMUP_ALL_PREFILLS', 'SD_STOP_ON_COLD', 'SD_VERIFIER_AUDIT'):
        if k in env:
            problems.append(f'{name}: forbidden env {k}')


def common_checks(m, receipt, name, problems, tag, clients, rows_expected=None):
    if m is None:
        problems.append(f'{name}: measurement missing')
        return
    if not m.get('complete') or m['concurrency'] != clients or m['route_policy'] != 'oracle':
        problems.append(f'{name}: incomplete or mislabeled')
    cfg = m['before'].get('resolved_configuration', {})
    if cfg.get('compilation') != PAPER_CFG['compilation'] or cfg.get('scheduler') != PAPER_CFG['scheduler']:
        problems.append(f'{name}: resolved engine configuration differs from the paper mapped c32 cell')
    if m['after']['counts'].get('num_spec_tokens') != C.SPEC_TOKENS:
        problems.append(f'{name}: num_spec_tokens != 15')
    if rows_expected is not None and len(m['rows']) != rows_expected:
        problems.append(f'{name}: {len(m["rows"])} rows, expected {rows_expected}')
    if any(r['finish_reason'] not in ('stop', 'length') for r in m['rows']):
        problems.append(f'{name}: invalid finish reason')
    runtime_contract(receipt, problems, name)


def kernel(cell, mode, problems, name):
    f = cell / 'validation' / f'kernel_check_oracle_{mode}.json'
    rec = C.read(f) if f.exists() else None
    # the paper runtime writes a list of check records (one per check invocation); every record must pass
    recs = rec if isinstance(rec, list) else ([rec] if rec else [])
    if not recs or not all(isinstance(x, dict) and x.get('passed') for x in recs):
        problems.append(f'{name}: kernel check missing or failed')
        return None
    if mode == 'body' and not all(isinstance(x.get('l9_oracle'), dict) and x['l9_oracle'].get('passed') for x in recs):
        problems.append(f'{name}: A1 merged-export / graph-path oracle missing or failed')     # amendment A1
        return None
    return recs[0] if len(recs) == 1 else dict(passed=True, records=recs)


def audit_bind(copy, bankset):
    r = C.read(Path(copy) / 'banks' / bankset / 'bind_receipt.json')
    problems = []
    if r['dry_run_only'] != (bankset == 'dry'):
        problems.append('dry_run flag wrong')
    for arm in ['mapped', 'body']:
        for d in C.DOMAINS:
            row = r['arms'].get(arm, {}).get(d)
            if row is None:
                problems.append(f'{arm}/{d} missing'); continue
            if arm == 'mapped' and bankset == 'main' and not (row['maps_reconstruction_relative_error'] < 1e-4):
                problems.append(f'{arm}/{d} reconstruction')
            if arm != 'mapped':
                bad = [m for m, c in row['factor_check'].items() if abs(c['ls_scale'] - 1) >= 0.05]
                if bad:
                    problems.append(f'{arm}/{d} factor scale {bad[:3]}')
                if row['frozen_tensors_exact'] < 1:
                    problems.append(f'{arm}/{d} frozen check')
            if bankset == 'main':
                b = C.read(HERE / 'validation/l1_binding.json')['arms'][arm][d]
                if row['source']['run'] != b['run'] or row['source']['l1_release_contract'] != b['l1_release_contract']:
                    problems.append(f'{arm}/{d} not the bound L1 run')
    need = {'triple_bank.pt', 'body_bank_r128.pt'}
    if not need <= set(r['files']):
        problems.append(f'bank files missing: {need - set(r["files"])}')
    return dict(passed=not problems, problems=problems, files=r['files'], targets=r['targets'], dry_run_only=r['dry_run_only'],
                worst_maps_reconstruction=max((r['arms']['mapped'][d].get('maps_reconstruction_relative_error') or 0) for d in C.DOMAINS),
                worst_factor_scale_dev=max(abs(c['ls_scale'] - 1) for d in C.DOMAINS for c in r['arms']['body'][d]['factor_check'].values()))


def audit_gates(copy, bankset, cells, extra):
    problems, out = [], {}
    for arm, clients in cells:
        cell, m, rc = load_cell(copy, bankset, arm, 'gate', clients)
        name = f'{arm}_gate_c{clients}'
        common_checks(m, rc, name, problems, 'gate', clients, rows_expected=max(8, clients))
        k = kernel(cell, MODE[arm], problems, name) if MODE[arm] in ('mapped', 'body') else None
        out[name] = dict(tau=tau(m) if m else None, kernel=k is not None, jit=m and m.get('jit_events_during_measurement'))
    extra(copy, bankset, out, problems)
    return dict(passed=not problems, problems=problems, cells=out)


def request_records(m):
    """A2: the timed pass's per-request engine-step records joined to m['rows'] (None where a row has no record)."""
    after = m['after']['counts'].get('l9_requests')
    if after is None:
        return None
    pool = {}
    for r in after[len(m['before']['counts'].get('l9_requests') or []):]:
        dom = C.DOMAINS.index(r['lora']) if r.get('lora') in C.DOMAINS else None
        pool.setdefault((dom, r['ids_sha256']), []).append(r)
    return [(pool.get((row['domain'], C.ids_digest(row['output_ids']))) or [None]).pop(0) for row in m['rows']]


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def prefix_steps(steps, length):
    """Tokens and decode steps (after the first engine step) lying entirely inside the first `length` output tokens."""
    if not steps:
        return 0, 0
    cum, tokens, drafts = steps[0], 0, 0
    for s in steps[1:]:
        if cum + s > length:
            break
        cum += s
        tokens += s
        drafts += 1
    return tokens, drafts


def matched_tau(ref, test, pairs, name, problems):
    """A2: per-request tau of two cells on the output prefixes they generated identically (pairs of row indices)."""
    if ref is None or test is None:
        problems.append(f'{name}: measurement missing')
        return None
    rr, tr = request_records(ref), request_records(test)
    if rr is None or tr is None:
        problems.append(f'{name}: per-request records missing (A2 recorder not active)')
        return None
    tot = dict(ref_tokens=0, ref_steps=0, test_tokens=0, test_steps=0, matched_tokens=0, output_tokens=0, pairs=0)
    for i, j in pairs:
        a, b = ref['rows'][i], test['rows'][j]
        if a['domain'] != b['domain'] or a['group_id'] != b['group_id']:
            problems.append(f'{name}: rows {i}/{j} are different prompts')
            return None
        if rr[i] is None or tr[j] is None:
            problems.append(f'{name}: no per-request record for row {i if rr[i] is None else j}')
            return None
        length = common_prefix(a['output_ids'], b['output_ids'])
        for side, rec in (('ref', rr[i]), ('test', tr[j])):
            t, d = prefix_steps(rec['steps'], length)
            tot[f'{side}_tokens'] += t
            tot[f'{side}_steps'] += d
        tot['matched_tokens'] += length
        tot['output_tokens'] += max(len(a['output_ids']), len(b['output_ids']))
        tot['pairs'] += 1
    if min(tot['ref_steps'], tot['test_steps']) < C.MIN_MATCHED_DRAFTS:
        problems.append(f"{name}: inconclusive, only {min(tot['ref_steps'], tot['test_steps'])} matched decode steps")
        return dict(tot, tau_ref=None, tau_test=None, deviation=None)
    tref, ttest = tot['ref_tokens'] / tot['ref_steps'], tot['test_tokens'] / tot['test_steps']
    return dict(tot, tau_ref=tref, tau_test=ttest, deviation=(ttest - tref) / tref, coverage=tot['matched_tokens'] / tot['output_tokens'])


def gate_extra(copy, bankset, out, problems):
    out['reported_aggregate'] = {}      # pre-registered aggregate comparisons, reported only after A2
    cells = {}
    for arm in ('mapped', 'body'):
        t1, t32 = out[f'{arm}_gate_c1']['tau'], out[f'{arm}_gate_c32']['tau']
        if t1 and t32:
            out['reported_aggregate'][f'{arm}_mixing_deviation'] = abs(t32 - t1) / t1
        m1, m32 = load_cell(copy, bankset, arm, 'gate', 1)[1], load_cell(copy, bankset, arm, 'gate', 32)[1]
        cells[arm, 32] = m32
        if m1 is not None:
            pairs = [(j % len(m1['rows']), j) for j in range(len(m32['rows']))] if m32 else []
            r = matched_tau(m1, m32, pairs, f'{arm} mixing (A2)', problems)
            out[f'{arm}_mixing_matched'] = r
            if r and r['deviation'] is not None and abs(r['deviation']) > C.MIX_TOL:
                problems.append(f"{arm}: mixed-batch matched-prefix tau deviates {r['deviation']:+.3f} (|.| > {C.MIX_TOL})")
        else:
            problems.append(f'{arm} mixing (A2): c1 measurement missing')
    eq, eqm = {}, {}
    for arm in ('body', 'pooled_body', 'mapped', 'pooled_maps'):
        cell, m, rc = load_cell(copy, bankset, arm, 'gate', 1, 'kicad')
        common_checks(m, rc, f'{arm}_kicad', problems, 'gate', 1, rows_expected=3)
        if m and any(r['domain'] != 1 for r in m['rows']):
            problems.append(f'{arm}_kicad: non-KiCad rows')
        if arm == 'body':
            kernel(cell, 'body', problems, 'body_kicad')
        eq[arm] = tau(m) if m else None
        eqm[arm] = m
    out['equivalence_tau'] = eq
    if eq['body'] and eq['pooled_body']:
        out['reported_aggregate']['body_vs_merged_export'] = abs(eq['body'] - eq['pooled_body']) / eq['pooled_body']
    if eq['mapped'] and eq['pooled_maps']:
        out['reported_aggregate']['mapped_vs_merged_export'] = abs(eq['mapped'] - eq['pooled_maps']) / eq['pooled_maps']
    r = matched_tau(eqm['pooled_body'], eqm['body'], [(i, i) for i in range(3)], 'body equivalence (A2)', problems)
    out['body_vs_merged_export_matched'] = r
    if r and r['deviation'] is not None and abs(r['deviation']) > C.EQUIV_TOL:
        problems.append(f"body Punica vs merged export matched-prefix tau deviates {r['deviation']:+.3f} (|.| > {C.EQUIV_TOL})")
    ref_problems = []     # mapped vs merged maps export: reference, not gating
    out['mapped_vs_merged_export_matched'] = matched_tau(eqm['pooled_maps'], eqm['mapped'], [(i, i) for i in range(3)],
                                                         'mapped equivalence (reference)', ref_problems)
    out['reference_notes'] = ref_problems
    cell, m, rc = load_cell(copy, bankset, 'body', 'gate', 32, 'permuted')
    common_checks(m, rc, 'body_permuted', problems, 'gate', 32, rows_expected=32)
    out['body_permuted_tau'] = tau(m) if m else None
    if out['body_permuted_tau'] and out['body_gate_c32']['tau']:
        out['reported_aggregate']['permuted_over_body_c32'] = out['body_permuted_tau'] / out['body_gate_c32']['tau']
    r = matched_tau(cells['body', 32], m, [(j, j) for j in range(32)], 'negative control (A2)', problems)
    out['body_permuted_matched'] = r
    if r and r['deviation'] is not None and not r['deviation'] < -C.MIX_TOL:
        problems.append('negative control: permuted body bank does not lower matched-prefix tau by more than '
                        f"{C.MIX_TOL}; the mixing check is not sensitive")


def audit_preflight(copy):
    res = audit_gates(copy, 'dry', [('mapped', 4), ('body', 4)], lambda *a: None)
    micro = sorted((Path(copy) / 'micro/dry').glob('micro_preflight_*.json'))
    if not micro or not all(C.read(micro[-1]).get(k) for k in ('M1', 'M2', 'M5')):
        res['problems'].append('micro preflight output missing')
    res['passed'] = not res['problems']
    return res


def audit_micro(copy):
    f = sorted((Path(copy) / 'micro/main').glob('micro_[0-9]*.json'))
    problems = [] if f else ['micro output missing']
    if f:
        m = C.read(f[-1])
        if m['preflight'] or m['bind_receipt_dry_run_only']:
            problems.append('not a full main-bank micro run')
        for R in C.CLIENTS:
            if f'R{R}' not in m['M5']:
                problems.append(f'M5 R{R} missing')
    return dict(passed=not problems, problems=problems, file=str(f[-1].name) if f else None)


def audit_full(copy, arms):
    problems, out = [], {}
    for arm in arms:
        for c in C.all_arms(True)[arm]['clients'] if arm != 'native_c1' else [1]:
            a = 'native' if arm == 'native_c1' else arm
            cell, m, rc = load_cell(copy, 'main', a, 'full', c)
            name = f'{a}_full_c{c}'
            common_checks(m, rc, name, problems, 'full', c, rows_expected=C.REQUESTS)
            if m is None:
                continue
            if m['jit_events_during_measurement'] != 0:
                problems.append(f'{name}: timed pass has JIT events')
            dom = [sum(r['domain'] == d for r in m['rows']) for d in range(3)]
            if dom != [128, 128, 128]:
                problems.append(f'{name}: domain counts {dom}')
            if c >= 3 and not m.get('mixed_steps'):
                problems.append(f'{name}: no mixed-target drafter steps recorded')
            out[name] = dict(tau=tau(m), seconds=m['elapsed_seconds'], mixed_steps=m.get('mixed_steps'), three_domain_steps=m.get('three_domain_steps'))
    return dict(passed=not problems, problems=problems, cells=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['bind', 'preflight', 'gate', 'micro', 'full', 'o1', 'o2'])
    ap.add_argument('--bankset', choices=['dry', 'main'])
    ap.add_argument('copy')
    ap.add_argument('--out', default=str(HERE / 'audit'))
    a = ap.parse_args()
    if a.stage == 'bind':
        res, name = audit_bind(a.copy, a.bankset), f'bind_{a.bankset}'
    elif a.stage == 'preflight':
        res, name = audit_preflight(a.copy), 'preflight'
    elif a.stage == 'gate':
        res, name = audit_gates(a.copy, 'main', [('mapped', 1), ('mapped', 32), ('body', 1), ('body', 32)], gate_extra), 'gate'
    elif a.stage == 'micro':
        res, name = audit_micro(a.copy), 'micro'
    elif a.stage == 'full':
        res, name = audit_full(a.copy, ['mapped', 'body', 'native']), 'full'
    elif a.stage == 'o1':
        res, name = audit_full(a.copy, ['body_r16']), 'o1'
    else:
        res, name = audit_full(a.copy, ['native_c1']), 'o2'
    # Amendment A3: a problem can only be waived by an exact-text entry in reviewed_exceptions.json {stage: {problem: note}};
    # waived problems stay in the record with the reviewer's note.
    rx = HERE / 'reviewed_exceptions.json'
    reviewed = C.read(rx).get(name, {}) if rx.exists() else {}
    waived = {p: reviewed[p] for p in res['problems'] if p in reviewed}
    if waived:
        res['reviewed_exceptions'] = waived
        res['problems'] = [p for p in res['problems'] if p not in waived]
        res['passed'] = not res['problems']
    res['audit_sha256'] = C.sha(__file__)
    C.write(Path(a.out) / f'{name}_audit.json', res)
    print(name, 'MACHINE_AUDIT_PASS' if res['passed'] else 'MACHINE_AUDIT_FAIL', json.dumps(res['problems'])[:2000])
    return 0 if res['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
