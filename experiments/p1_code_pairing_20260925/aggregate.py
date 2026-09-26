#!/usr/bin/env python3
"""Aggregate P1: pair the code comparison.

Usage: aggregate.py <dir of fetched results (full_raw)>
LCB   : CodeAlpaca in-domain fits on LiveCodeBench; denominator = E2 three-pass native LCB mean.
CA    : NuminaMath fits on CodeAlpaca; denominator = fresh three-pass native CodeAlpaca mean
        (same evaluator). The in-domain CodeAlpaca fits (matched-domain summaries) are re-expressed
        against the same fresh denominator so both columns of the paired comparison share it.
Per cell: passes averaged, then the three fits weighted equally; SD across fits.
"""
import glob, json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
raw = Path(sys.argv[1])
plan = json.loads((HERE / 'plan.json').read_text())
cells = json.loads((HERE / 'cells.json').read_text())


def tps(rows):
    return st.mean(len(r['output_ids']) / r['seconds'] for r in rows)


def acc(rows):
    a = [x for r in rows for x in r['acceptance_lengths']]
    return st.mean(a)


lcb, ca = {}, {}
for f in glob.glob(str(raw / '**/*.json'), recursive=True):
    j = json.loads(Path(f).read_text()); c = j['contract']
    if j.get('preflight') or not j.get('complete') or len(j['rows']) != 128:
        continue
    if 'case' in c and c.get('profile_bridge') is False and c['case'].get('eval', '').endswith('code_confirmation.json') and c['method'] == 'mapped':
        lcb.setdefault((c['case']['pair'], c['checkpoint_sha']), {})[c['timing_pass']] = j['rows']
    elif c.get('domain') == 'codealpaca':
        ca.setdefault((c['pair'], c.get('checkpoint') or 'native'), {})[int(Path(f).stem[4:])] = j['rows']
cross = {(z['pair'], z['task']): z for z in json.loads((REPO / 'experiments/paper_expansion_20260919/results/cross_checkpoint_progress.json').read_text())['complete_cases'] if z['temperature'] == 0}
native_lcb_rows = {}
for h in glob.glob(str(REPO / 'experiments/paper_expansion_20260919/evaluations/*/part0.json')):
    j = json.loads(Path(h).read_text()); c = j['contract']
    if c['case'].get('pair') and c['method'] == 'native' and c['temperature'] == 0 and c['case']['eval'].endswith('code_confirmation.json') and len(j['rows']) == 128:
        native_lcb_rows.setdefault(c['case']['pair'], {r['id']: r['output_ids'] for r in j['rows']})
robust = json.loads((REPO / 'experiments/dflash_matched_domain_20260922/results/robustness_summary.json').read_text())['checkpoints']
robust24 = json.loads((REPO / 'experiments/dflash_matched_domain_seed_extension_t2_t4_20260924/results/robustness_summary.json').read_text())['checkpoints']
out = {}
for pair in ['T1', 'T2', 'T4']:
    O = {}
    # --- LiveCodeBench: in-domain CodeAlpaca fits
    nat = st.mean(p['mean_request_tps'] for p in cross[(pair, 'code')]['native']['passes'])
    lcb_pair = {k[1]: v for k, v in lcb.items() if k[0] == pair}
    assert len(lcb_pair) == 3 and all(sorted(v) == [0, 1, 2] for v in lcb_pair.values()), (pair, {k[:8]: sorted(v) for k, v in lcb_pair.items()})
    per = []
    for shaid, passes in lcb_pair.items():
        m = st.mean(tps(passes[r]) for r in [0, 1, 2])
        same = sum(native_lcb_rows[pair][r['id']] == r['output_ids'] for r in passes[0])
        per.append(dict(checkpoint_sha=shaid, request_tps=m, ratio=m / nat, acceptance=st.mean(acc(passes[r]) for r in [0, 1, 2]),
                        timing_sd=st.stdev([tps(passes[r]) for r in [0, 1, 2]]), outputs_equal_native=same))
    O['lcb_indomain'] = dict(native_tps=nat, ratio=st.mean(x['ratio'] for x in per), ratio_sd=st.stdev([x['ratio'] for x in per]), fits=per,
                             numina_ratio=cross[(pair, 'code')]['mean_speedup_vs_native'], numina_sd=cross[(pair, 'code')]['training_subset_sd_speedup'])
    # --- CodeAlpaca: NuminaMath fits vs fresh three-pass native
    nv = ca[(pair, 'native')]; assert sorted(nv) == [0, 1, 2]
    ntps = st.mean(tps(nv[r]) for r in [0, 1, 2])
    nat_out = {r['id']: r['output_ids'] for r in nv[0]}
    per = []
    for fit, path in cells['codealpaca_numina_checkpoints'][pair].items():
        v = ca[(pair, path)]; assert sorted(v) == [0, 1, 2], (pair, fit)
        m = st.mean(tps(v[r]) for r in [0, 1, 2])
        per.append(dict(fit=fit, request_tps=m, ratio=m / ntps, acceptance=st.mean(acc(v[r]) for r in [0, 1, 2]),
                        timing_sd=st.stdev([tps(v[r]) for r in [0, 1, 2]]), outputs_equal_native=sum(nat_out[r['id']] == r['output_ids'] for r in v[0])))
    ind = [z for z in robust if z['domain'] == 'codealpaca'] if pair == 'T1' else [z for z in robust24 if z['pair'] == pair and z['domain'] == 'codealpaca']
    assert len(ind) == 3
    ind_r = [z['mean_request_tps_mean'] / ntps for z in ind]
    O['codealpaca'] = dict(native_tps=ntps, native_pass_tps=[tps(nv[r]) for r in [0, 1, 2]], native_acceptance=acc(nv[0]),
                           numina_ratio=st.mean(x['ratio'] for x in per), numina_sd=st.stdev([x['ratio'] for x in per]), numina_fits=per,
                           indomain_ratio=st.mean(ind_r), indomain_sd=st.stdev(ind_r), indomain_per_fit=ind_r)
    out[pair] = O
(HERE / 'summary.json').write_text(json.dumps(out, indent=1) + '\n')
for pair, O in out.items():
    L, C = O['lcb_indomain'], O['codealpaca']
    print(f"{pair}: LiveCodeBench  NuminaMath-fit {L['numina_ratio']:.3f}  CodeAlpaca-fit {L['ratio']:.3f}±{L['ratio_sd']:.3f}  (same outputs as native: {[x['outputs_equal_native'] for x in L['fits']]})")
    print(f"    CodeAlpaca     NuminaMath-fit {C['numina_ratio']:.3f}±{C['numina_sd']:.3f}  CodeAlpaca-fit {C['indomain_ratio']:.3f}±{C['indomain_sd']:.3f}  native passes {[round(x,2) for x in C['native_pass_tps']]}  (NuminaMath outputs = native: {[x['outputs_equal_native'] for x in C['numina_fits']]})")
