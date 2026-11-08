#!/usr/bin/env python3
"""L6 machine audits + manual release receipts (local, CPU; reads a read-only node copy, never Turing directly).

  python3 -B audit.py --stage bind [--auditor NAME --note TEXT --confirm]      (G1: bind t1o's S2 release key)
  python3 -B audit.py --stage preflight <copy> [--auditor NAME --note TEXT --confirm]
  python3 -B audit.py --stage solve     <copy> [--auditor ... --confirm]
  python3 -B audit.py --stage fit       <copy> --arm <arm> [--auditor ... --confirm]
  python3 -B audit.py --stage fallback  <copy> --kind {native,reference} [--t1o-copy <dir>] [--auditor ... --confirm]

Without --confirm the audit only prints its findings (dry run). With --auditor/--note/--confirm (the manual release) it
writes receipts into validation/ that the wrappers and the unchanged evaluator require; receipts are never overwritten.

preflight: CPU audits of the solve preflight and both fit preflights passed (audit/*.json); every fit-preflight cell equals
           the paper's Table 22 AUF cell T1_sweep_auf_n8192_a32_e3 except id (and lr for O1) plus the 'rebuttal' block;
           the loop's code map equals the paper's except the two later-added T2 files; the 8 evaluation-preflight contracts
           equal the paper's T1 contract of the same task (experiments/paper_expansion_20260919/evaluations, subset-43
           checkpoint, pass 0) except checkpoint_sha and the allowed code entries; every preflight row finished with a
           positive time. Writes: solve_release.json, fit_<xavier arm>_release.json (core; O1 arms if authorized),
           eval_templates.json (per task), and the lsq_only-preflight-free template check.
solve:     audit/solve.json passed (paper contract structure, fold, residuals) -> fit_<lsq arm>_release.json bound to the
           lsq binding, and the lsq_only evaluation releases (template with the export's checkpoint_sha).
fit:       audit/export_<arm>.json passed -> evaluation releases of that arm (confirmation; + dev under O1).
fallback:  native: evaluation preflight of the native drafter passed -> native releases for passes 0-2;
           reference: releases for the four t1o reference exports (sha256 computed from a t1o node copy).

L6b (README Amendment A3; arms in common_l6b.ARMS):
  python3 -B audit.py --stage l6b_preflight <copy> [--auditor ... --note ... --confirm]
  python3 -B audit.py --stage l6b_fit       <copy> --arm <L6b arm> [--auditor ... --confirm]
  python3 -B audit.py --stage l6b_native    <copy> [--auditor ... --confirm]          (optional same-campaign natives)
l6b_preflight: both L6b fit-preflight export audits passed; both preflight cells equal the paper cell
           T1_sweep_auf_n8192_a32_e3 except id and recipe.initialization (+ the rebuttal block); the 8 L6b evaluation-
           preflight contracts equal L6's audited template of their task except checkpoint_sha (= the audited preflight
           export) and exactly the two added code entries l6/l6b_eval.py, l6/common_l6b.py (current hashes); vs the paper
           contract only checkpoint_sha and allowed code entries differ; 8 rows each, positive times. Writes the four L6b
           fit releases and validation/l6b_eval_templates.json.
l6b_fit:   audit/export_<arm>.json passed + cell check -> confirmation and dev evaluation releases of that arm.
l6b_native: for each task and pass 0-2, L6's audited native record (same harness, node08) with the two L6b code entries
           added -> native releases for l6b_eval.py --arm native (a node whose staged files differ yields another key
           and the evaluator refuses).
"""
import argparse
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import common_l6b as B  # noqa: E402

PAPER_EVAL = {   # paper T1 NuminaMath mapped cells (subset-43 checkpoint 3565bc6a, pass 0), canonical evaluator contracts
    'math': '93117b5b8b3af5758fb27eab3354fa315b0250ee36bd1f817ff3e80d37aad76c',
    'gsm': 'bbb7be486575e208be4379630c76894ba0b2f08270f4f5c55f9d95c4800b317f',
    'code': '0f332d0ae86b14424dcf83bb15a03a14e179cf430f90ade3ad0eed0b4d7889bb',
    'chat': '28fddf1d11b5ed162b91467c8486a28dff43c157868b6ae307977fb6d3c49ed3',
}
PAPER_NATIVE_EVAL = {   # paper T1 native cells (canonical evaluator), used only by the native fallback
    'math': '98c5ec1e0e795469726cc643dc74c8a680fde337477758e949a174b5773269cf',
    'gsm': '8c5a888353dab11bb0e71d6d2df7ee490b9f58876ef8b89006212d7875f935ba',
    'code': 'a38193a99290a349637fba23140495720eafe9bcfdd91a1aa4f002da2f0327b4',
    'chat': '118cdfc4a1fa7a12913eb348ba210df890d54b4928c02c26118371a5be662ca1',
}
# code-map entries that differ between today's paper_expansion directory and the paper's T1 contracts (files added or
# edited after those evaluations; none is imported by evaluate.py), plus this package's two recorded files
ALLOWED_CODE = {'monitor_e2.py', 'restore_t4_native.py', 'restore_t4_target.py', 'test_timing.py', 'timing_matrix.py',
                'l6/l6_eval.py', 'l6/common_l6.py'}
# phase2 code_hashes() entries that differ from the paper's T1 fit records (the two T2 files added later; = t1o finding)
ALLOWED_FIT_CODE = {'experiments/dflash_phase2_20260913/finalize_t2.py', 'experiments/dflash_phase2_20260913/generate_t2.py'}
L6B_CODE = {f'l6/{n}' for n in B.CODE}                 # the two code entries every L6b evaluation contract adds
ALLOWED_CODE_L6B = ALLOWED_CODE | L6B_CODE


def is_l6b(contract):
    return bool(L6B_CODE & set(contract.get('code', {})))


def paper_contract(task, native=False):
    key = (PAPER_NATIVE_EVAL if native else PAPER_EVAL)[task]
    return C.read(C.EXPANSION / 'evaluations' / key / 'part0.json')['contract']


def contract_diff(new, ref):
    """Field paths that differ, with the code map compared entry by entry."""
    fields = [k for k in C.field_diff({k: v for k, v in new.items() if k != 'code'}, {k: v for k, v in ref.items() if k != 'code'})]
    code = sorted(k for k in set(new['code']) | set(ref['code']) if new['code'].get(k) != ref['code'].get(k))
    return fields, code


def receipt(name, contract, evidence, a):
    path = PKG / 'validation' / name
    if path.exists():
        old = C.read(path)
        if old.get('contract') == contract:
            print('exists', name); return
        raise SystemExit(f'{path} exists with another contract; receipts are never overwritten')
    if not a.confirm:
        print('DRY RUN would write', name, contract[:16]); return
    assert a.auditor and a.note, '--auditor and --note are required for a manual release'
    C.write(path, dict(passed=True, manual_audit=True, contract=contract, auditor=a.auditor, note=a.note,
                       time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), evidence=evidence))
    print('wrote', name)


def eval_release(contract, a, evidence):
    key = C.digest(contract)
    receipt(f'eval_{key}_release.json', key, dict(evidence, contract=contract), a)
    return key


def preflight_contracts(copy):
    out = {}
    for f in sorted((copy / 'preflight_eval').glob('*/part0.json')):
        r = C.read(f)
        c = r['contract']
        out[r['key']] = dict(contract=c, rows=r['rows'], complete=r['complete'])
    return out


def check_fit_cell(copy, arm, preflight=True):
    l6b = arm in B.ARMS                      # L6b arms also carry recipe.initialization = 'rectangular_identity'
    spec = B.ARMS[arm] if l6b else C.ARMS[arm]
    s = C.read(copy / ('validation_fits' if preflight else 'runs') / spec['cell'] / 'summary.json')
    paper = C.read(C.T1O / 'reference/paper_reference.json')['fits']['T1_sweep_auf_n8192_a32_e3']
    cell = dict(s['cell']); reb = cell.pop('rebuttal', None)
    diff = C.field_diff(cell, paper['cell'])
    if l6b and (cell['recipe'].get('initialization') != B.INIT or (reb or {}).get('interface_trainable') is not spec['map_trainable']):
        diff = diff + ['L6B_INITIALIZATION_OR_TRAINABLE_SET']
    allowed = {'id'} | ({'recipe.lr'} if spec['lr'] != C.PAPER_LR else set()) | ({'recipe.initialization'} if l6b else set())
    code_diff = sorted(k for k in set(s['code_sha256']) | set(paper['code_sha256'])
                       if s['code_sha256'].get(k) != paper['code_sha256'].get(k))
    return dict(cell_diff=diff, cell_ok=set(diff) <= allowed and reb is not None and reb['arm'] == arm,
                code_diff=code_diff, code_ok=set(code_diff) <= ALLOWED_FIT_CODE, contract_ok=s['contract_sha256'] == C.CONFIG_REVISION)


def stage_bind(a):
    """G1 (local): bind t1o's released S2 data key (t1o validation/s2_full_release.json, gate G1b) into L6's own receipt."""
    t1o = C.read(C.T1O_S2_RELEASE)
    assert t1o.get('passed') and t1o.get('manual_audit'), 't1o S2 release is not passed/manually audited'
    if C.T1O_BINDING.exists():
        assert C.read(C.T1O_BINDING)['contract'] == t1o['contract']; print('exists', C.T1O_BINDING.name); return
    if not a.confirm:
        print('DRY RUN would bind t1o S2 contract', t1o['contract'][:16]); return
    C.write(C.T1O_BINDING, dict(passed=True, manual_audit=True, contract=t1o['contract'], source=str(C.T1O_S2_RELEASE.relative_to(C.ROOT)),
                                source_sha256=C.sha(C.T1O_S2_RELEASE), auditor=a.auditor, note=a.note,
                                time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    print('wrote', C.T1O_BINDING.name)


def stage_preflight(copy, a):
    findings = {}
    for name in ('solve_preflight', 'export_xavier_r128_lr1e-4_preflight', 'export_lsq_r128_lr1e-4_preflight'):
        r = C.read(copy / 'audit' / f'{name}.json'); findings[name] = r['passed']
    for arm in ('xavier_r128_lr1e-4', 'lsq_r128_lr1e-4'):
        findings[f'cell:{arm}'] = check_fit_cell(copy, arm)
    templates, evidence = {}, {}
    pcs = preflight_contracts(copy)
    for key, r in pcs.items():
        c = r['contract']; task = next(t for t in C.TASKS if c['case']['eval'] == C.CONF_FILES[t])
        fields, code = contract_diff(c, paper_contract(task))
        ok = r['complete'] and set(fields) <= {'checkpoint_sha'} and set(code) <= ALLOWED_CODE and \
            all(row['seconds'] > 0 for row in r['rows']) and c['method'] == 'mapped' and len(r['rows']) == 8
        evidence[key] = dict(task=task, fields=fields, code=code, ok=ok)
        templates.setdefault(task, {k: v for k, v in c.items() if k != 'checkpoint_sha'})
        assert templates[task] == {k: v for k, v in c.items() if k != 'checkpoint_sha'}, 'preflight contracts disagree'
    findings['eval_preflights'] = evidence
    ok = all(v if isinstance(v, bool) else (v.get('cell_ok') and v.get('code_ok') and v.get('contract_ok'))
             for k, v in findings.items() if k != 'eval_preflights') and len(pcs) == 8 and \
        all(e['ok'] for e in evidence.values()) and set(templates) == set(C.TASKS)
    print('PREFLIGHT', 'PASS' if ok else 'FAIL'); print(findings)
    if not ok:
        raise SystemExit(1)
    data_key = C.t1o_data_contract()
    receipt('solve_release.json', C.solve_contract(False, data_key), dict(stage='preflight', findings=findings), a)
    for arm, v in C.ARMS.items():
        if v['interface'] == 'xavier' and (v['core'] or C.policy().get('o1_lr_grid_authorized')):
            receipt(f'fit_{arm}_release.json', C.arm_contract(arm, data_key, None), dict(stage='preflight'), a)
    if a.confirm and not (PKG / 'validation/eval_templates.json').exists():
        C.write(PKG / 'validation/eval_templates.json', dict(templates=templates, source='audited evaluation preflights'))


def template(task):
    return dict(C.read(PKG / 'validation/eval_templates.json')['templates'][task])


def stage_solve(copy, a):
    r = C.read(copy / 'audit/solve.json')
    if not r['passed']:
        raise SystemExit(f'solve audit failed: {r["checks"]}')
    data_key = C.t1o_data_contract()
    for arm, v in C.ARMS.items():
        if v['interface'] == 'lsq' and (v['core'] or C.policy().get('o1_lr_grid_authorized')):
            receipt(f'fit_{arm}_release.json', C.arm_contract(arm, data_key, r['lsq_key']), dict(stage='solve', binding=r['binding']), a)
    for t in C.TASKS:
        eval_release(dict(template(t), checkpoint_sha=r['binding']['export_sha256']), a, dict(arm=C.LSQ_ONLY, task=t))


def stage_fit(copy, arm, a):
    r = C.read(copy / 'audit' / f'export_{arm}.json')
    cell = check_fit_cell(copy, arm, preflight=False)
    if not (r['passed'] and cell['cell_ok'] and cell['code_ok'] and cell['contract_ok']):
        raise SystemExit(f'fit audit failed: {r["checks"]} {cell}')
    o1 = C.policy().get('o1_lr_grid_authorized')
    for t in C.TASKS:
        base = dict(template(t), checkpoint_sha=r['export_sha256'])
        eval_release(base, a, dict(arm=arm, task=t, cohort='confirmation'))
        if o1:
            dev = dict(base, case=dict(base['case'], eval=C.DEV_FILES[t], cohort=C.DEV_MARKER),
                       eval_sha=C.PINS[C.DEV_FILES[t]])
            eval_release(dev, a, dict(arm=arm, task=t, cohort='dev'))


def stage_fallback(copy, kind, t1o_copy, a):
    if kind == 'native':
        pcs = preflight_contracts(copy)
        natives = {next(t for t in C.TASKS if r['contract']['case']['eval'] == C.CONF_FILES[t]): r
                   for r in pcs.values() if r['contract']['method'] == 'native'}
        assert set(natives) == set(C.TASKS) and all(r['complete'] for r in natives.values())
        for t, r in natives.items():
            fields, code = contract_diff(r['contract'], paper_contract(t, native=True))
            assert set(fields) <= {'timing_pass'} and set(code) <= ALLOWED_CODE, (fields, code)
            for p in (0, 1, 2):
                eval_release(dict(r['contract'], timing_pass=p), a, dict(arm='native', task=t, timing_pass=p))
    else:
        assert t1o_copy, '--t1o-copy required (directory holding runs/<cell>/export/overrides.safetensors)'
        for ref, cell in C.T1O_REF_CELLS.items():
            sha = C.sha(Path(t1o_copy) / 'runs' / cell / 'export/overrides.safetensors')
            for t in C.TASKS:
                eval_release(dict(template(t), checkpoint_sha=sha), a, dict(arm=f'ref:{ref}', task=t))


def l6b_template(task):
    return dict(C.read(B.TEMPLATES)['templates'][task])


def stage_l6b_preflight(copy, a):
    """L6b gate b1 (README A3): fit preflights, export audits and evaluation preflights of both L6b arms."""
    findings, exports = {}, {}
    for arm in B.PREFLIGHT_ARMS:
        r = C.read(copy / 'audit' / f'export_{arm}_preflight.json'); findings[f'export:{arm}'] = bool(r['passed'])
        exports[r['export_sha256']] = arm
        findings[f'cell:{arm}'] = check_fit_cell(copy, arm)
    l6_templates = C.read(PKG / 'validation/eval_templates.json')['templates']
    want_code = B.source_entries()
    templates, evidence = {}, {}
    pcs = {k: v for k, v in preflight_contracts(copy).items() if is_l6b(v['contract'])}
    for key, r in pcs.items():
        c = r['contract']; task = next(t for t in C.TASKS if c['case']['eval'] == C.CONF_FILES[t])
        f_l6, code_l6 = contract_diff(c, l6_templates[task])
        f_paper, code_paper = contract_diff(c, paper_contract(task))
        ok = r['complete'] and C.digest(c) == key and set(f_l6) <= {'checkpoint_sha'} and set(code_l6) == L6B_CODE and \
            all(c['code'][k] == v for k, v in want_code.items()) and set(f_paper) <= {'checkpoint_sha'} and \
            set(code_paper) <= ALLOWED_CODE_L6B and c['checkpoint_sha'] in exports and c['method'] == 'mapped' and \
            len(r['rows']) == 8 and all(row['seconds'] > 0 for row in r['rows'])
        evidence[key] = dict(task=task, arm=exports.get(c['checkpoint_sha']), fields_vs_l6_template=f_l6, code_vs_l6_template=code_l6,
                             fields_vs_paper=f_paper, code_vs_paper=code_paper, ok=ok)
        templates.setdefault(task, {k: v for k, v in c.items() if k != 'checkpoint_sha'})
        assert templates[task] == {k: v for k, v in c.items() if k != 'checkpoint_sha'}, 'L6b preflight contracts disagree'
    findings['eval_preflights'] = evidence
    covered = {(e['task'], e['arm']) for e in evidence.values()}
    ok = all(v if isinstance(v, bool) else (v.get('cell_ok') and v.get('code_ok') and v.get('contract_ok'))
             for k, v in findings.items() if k != 'eval_preflights') and len(pcs) == 8 and \
        all(e['ok'] for e in evidence.values()) and covered == {(t, arm) for t in C.TASKS for arm in B.PREFLIGHT_ARMS}
    print('L6B PREFLIGHT', 'PASS' if ok else 'FAIL'); print(findings)
    if not ok:
        raise SystemExit(1)
    data_key = C.t1o_data_contract()
    for arm in B.ARMS:
        receipt(f'fit_{arm}_release.json', B.arm_contract(arm, data_key), dict(stage='l6b_preflight', amendment=B.AMENDMENT), a)
    if a.confirm and not B.TEMPLATES.exists():
        C.write(B.TEMPLATES, dict(templates=templates, amendment=B.AMENDMENT,
                                  source='audited L6b evaluation preflights (= L6 templates + l6/l6b_eval.py, l6/common_l6b.py)'))


def stage_l6b_fit(copy, arm, a):
    r = C.read(copy / 'audit' / f'export_{arm}.json')
    cell = check_fit_cell(copy, arm, preflight=False)
    if not (r['passed'] and cell['cell_ok'] and cell['code_ok'] and cell['contract_ok']):
        raise SystemExit(f'L6b fit audit failed: {r["checks"]} {cell}')
    for t in C.TASKS:
        base = dict(l6b_template(t), checkpoint_sha=r['export_sha256'])
        eval_release(base, a, dict(arm=arm, task=t, cohort='confirmation', amendment=B.AMENDMENT))
        dev = dict(base, case=dict(base['case'], eval=C.DEV_FILES[t], cohort=C.DEV_MARKER), eval_sha=C.PINS[C.DEV_FILES[t]])
        eval_release(dev, a, dict(arm=arm, task=t, cohort='dev', amendment=B.AMENDMENT))


def stage_l6b_native(copy, a):
    want = B.source_entries()
    found = {}
    for f in sorted((copy / 'evaluations').glob('*/part0.json')):
        r = C.read(f); c = r['contract']
        if c['method'] != 'native' or is_l6b(c) or not r['complete'] or len(r['rows']) != 128:
            continue
        if not (PKG / 'validation' / f'eval_{r["key"]}_release.json').is_file():
            continue                                    # only L6's own audited native releases
        task = next(t for t in C.TASKS if c['case']['eval'] == C.CONF_FILES[t])
        assert (task, c['timing_pass']) not in found, ('two audited L6 natives', task, c['timing_pass'])
        found[(task, c['timing_pass'])] = c
    assert set(found) == {(t, p) for t in C.TASKS for p in (0, 1, 2)}, sorted(found)
    for (t, p), c in sorted(found.items()):
        eval_release(dict(c, code=dict(c['code'], **want)), a, dict(arm='native', task=t, timing_pass=p, amendment=B.AMENDMENT,
                                                                       derived_from=C.digest(c)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['bind', 'preflight', 'solve', 'fit', 'fallback', 'l6b_preflight', 'l6b_fit',
                                                       'l6b_native'])
    ap.add_argument('copy', nargs='?'); ap.add_argument('--arm', choices=sorted(C.ARMS) + sorted(B.ARMS))
    ap.add_argument('--kind', choices=['native', 'reference'])
    ap.add_argument('--t1o-copy'); ap.add_argument('--auditor'); ap.add_argument('--note'); ap.add_argument('--confirm', action='store_true')
    a = ap.parse_args(); copy = Path(a.copy) if a.copy else None
    if a.stage == 'bind':
        stage_bind(a)
    elif a.stage == 'preflight':
        stage_preflight(copy, a)
    elif a.stage == 'solve':
        stage_solve(copy, a)
    elif a.stage == 'fit':
        assert a.arm in C.ARMS, '--arm <L6 arm> required'; stage_fit(copy, a.arm, a)
    elif a.stage == 'l6b_preflight':
        stage_l6b_preflight(copy, a)
    elif a.stage == 'l6b_fit':
        assert a.arm in B.ARMS, '--arm <L6b arm> required'; stage_l6b_fit(copy, a.arm, a)
    elif a.stage == 'l6b_native':
        stage_l6b_native(copy, a)
    else:
        assert a.kind, '--kind required'; stage_fallback(copy, a.kind, a.t1o_copy, a)


if __name__ == '__main__':
    main()
