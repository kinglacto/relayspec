#!/usr/bin/env python3
"""L6d machine audits + manual release receipts (README Amendment A5; a copy of l6c_audit.py with the L6d module, the frozen-map cell check and the gd binding; local, CPU; reads a read-only node copy).

  python3 -B l6d_audit.py --stage l6d_preflight <copy> [--auditor NAME --note TEXT --confirm]
  python3 -B l6d_audit.py --stage l6d_fit       <copy> --arm <L6d arm> [--auditor ... --confirm]

Same receipt mechanism as audit.py (receipt(), eval_release(), contract_diff(), preflight_contracts(), paper_contract(),
imported unchanged); receipts are never overwritten.
l6d_preflight: the L6d fit-preflight export audit passed; the preflight cell equals the paper cell T1_sweep_auf_n8192_a32_e3
           except id (+ the rebuttal block); the loop's code map equals the paper's except the two later-added T2 files;
           the 4 L6d evaluation-preflight contracts equal L6's audited template of their task except checkpoint_sha (= the
           audited preflight export) and exactly the two code entries l6/l6d_eval.py, l6/common_l6d.py (current hashes);
           vs the paper contract only checkpoint_sha and allowed code entries differ; 8 rows each, positive times.
           Writes the two L6d fit releases and validation/l6d_eval_templates.json.
l6d_fit:   audit/export_<arm>.json passed + cell check -> confirmation and dev evaluation releases of that arm.
"""
import argparse
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import common_l6d as X  # noqa: E402
import audit as AU  # noqa: E402  (helpers only; importing has no side effects)

L6C_CODE = {f'l6/{n}' for n in X.CODE}
ALLOWED_CODE_L6C = AU.ALLOWED_CODE | L6C_CODE


def is_l6d(contract):
    return bool(L6C_CODE & set(contract.get('code', {})))


def check_fit_cell(copy, arm, preflight=True):
    spec = X.ARMS[arm]
    s = C.read(copy / ('validation_fits' if preflight else 'runs') / spec['cell'] / 'summary.json')
    paper = C.read(C.T1O / 'reference/paper_reference.json')['fits']['T1_sweep_auf_n8192_a32_e3']
    cell = dict(s['cell']); reb = cell.pop('rebuttal', None)
    diff = C.field_diff(cell, paper['cell'])
    allowed = {'id'} | ({'recipe.lr'} if spec['lr'] != C.PAPER_LR else set())
    code_diff = sorted(k for k in set(s['code_sha256']) | set(paper['code_sha256'])
                       if s['code_sha256'].get(k) != paper['code_sha256'].get(k))
    return dict(cell_diff=diff, cell_ok=set(diff) <= allowed and reb is not None and reb['arm'] == arm
                and reb.get('interface_trainable') is False and reb.get('study') == 'L6d' and reb.get('gd') == X.GD_BINDING,
                code_diff=code_diff, code_ok=set(code_diff) <= AU.ALLOWED_FIT_CODE, contract_ok=s['contract_sha256'] == C.CONFIG_REVISION)


def stage_preflight(copy, a):
    findings, exports = {}, {}
    for arm in X.PREFLIGHT_ARMS:
        r = C.read(copy / 'audit' / f'export_{arm}_preflight.json'); findings[f'export:{arm}'] = bool(r['passed'])
        exports[r['export_sha256']] = arm
        findings[f'cell:{arm}'] = check_fit_cell(copy, arm)
    l6_templates = C.read(PKG / 'validation/eval_templates.json')['templates']
    want_code = X.source_entries()
    templates, evidence = {}, {}
    pcs = {k: v for k, v in AU.preflight_contracts(copy).items() if is_l6d(v['contract'])}
    for key, r in pcs.items():
        c = r['contract']; task = next(t for t in C.TASKS if c['case']['eval'] == C.CONF_FILES[t])
        f_l6, code_l6 = AU.contract_diff(c, l6_templates[task])
        f_paper, code_paper = AU.contract_diff(c, AU.paper_contract(task))
        ok = r['complete'] and C.digest(c) == key and set(f_l6) <= {'checkpoint_sha'} and set(code_l6) == L6C_CODE and \
            all(c['code'][k] == v for k, v in want_code.items()) and set(f_paper) <= {'checkpoint_sha'} and \
            set(code_paper) <= ALLOWED_CODE_L6C and c['checkpoint_sha'] in exports and c['method'] == 'mapped' and \
            len(r['rows']) == 8 and all(row['seconds'] > 0 for row in r['rows'])
        evidence[key] = dict(task=task, arm=exports.get(c['checkpoint_sha']), fields_vs_l6_template=f_l6, code_vs_l6_template=code_l6,
                             fields_vs_paper=f_paper, code_vs_paper=code_paper, ok=ok)
        templates.setdefault(task, {k: v for k, v in c.items() if k != 'checkpoint_sha'})
        assert templates[task] == {k: v for k, v in c.items() if k != 'checkpoint_sha'}, 'L6d preflight contracts disagree'
    findings['eval_preflights'] = evidence
    covered = {(e['task'], e['arm']) for e in evidence.values()}
    ok = all(v if isinstance(v, bool) else (v.get('cell_ok') and v.get('code_ok') and v.get('contract_ok'))
             for k, v in findings.items() if k != 'eval_preflights') and len(pcs) == 4 and \
        all(e['ok'] for e in evidence.values()) and covered == {(t, arm) for t in C.TASKS for arm in X.PREFLIGHT_ARMS}
    print('L6C PREFLIGHT', 'PASS' if ok else 'FAIL'); print(findings)
    if not ok:
        raise SystemExit(1)
    data_key = C.t1o_data_contract()
    for arm in X.ARMS:
        AU.receipt(f'fit_{arm}_release.json', X.arm_contract(arm, data_key), dict(stage='l6d_preflight', amendment=X.AMENDMENT), a)
    if a.confirm and not X.TEMPLATES.exists():
        C.write(X.TEMPLATES, dict(templates=templates, amendment=X.AMENDMENT,
                                  source='audited L6d evaluation preflights (= L6 templates + l6/l6d_eval.py, l6/common_l6d.py)'))


def stage_fit(copy, arm, a):
    r = C.read(copy / 'audit' / f'export_{arm}.json')
    cell = check_fit_cell(copy, arm, preflight=False)
    print({k: v for k, v in r['checks'].items() if not k.startswith('merge:')}, cell,
          'first/last loss', r['first_loss'], r['last_loss'], 'gd source', r['gd_source'])
    if not (r['passed'] and cell['cell_ok'] and cell['code_ok'] and cell['contract_ok']):
        raise SystemExit(f'L6d fit audit failed: {r["checks"]} {cell}')
    tmpl = C.read(X.TEMPLATES)['templates']
    for t in C.TASKS:
        base = dict(tmpl[t], checkpoint_sha=r['export_sha256'])
        AU.eval_release(base, a, dict(arm=arm, task=t, cohort='confirmation', amendment=X.AMENDMENT))
        dev = dict(base, case=dict(base['case'], eval=C.DEV_FILES[t], cohort=C.DEV_MARKER), eval_sha=C.PINS[C.DEV_FILES[t]])
        AU.eval_release(dev, a, dict(arm=arm, task=t, cohort='dev', amendment=X.AMENDMENT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['l6d_preflight', 'l6d_fit'])
    ap.add_argument('copy'); ap.add_argument('--arm', choices=sorted(X.ARMS))
    ap.add_argument('--auditor'); ap.add_argument('--note'); ap.add_argument('--confirm', action='store_true')
    a = ap.parse_args(); copy = Path(a.copy)
    if a.stage == 'l6d_preflight':
        stage_preflight(copy, a)
    else:
        assert a.arm, '--arm required'; stage_fit(copy, a.arm, a)


if __name__ == '__main__':
    main()
