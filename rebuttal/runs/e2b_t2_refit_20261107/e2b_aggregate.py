#!/usr/bin/env python3
"""E2b: summarize the full runs exactly as pre-registered in README.md (CPU only, LOCAL). Writes summary.json.

Usage: e2b_aggregate.py <fetched package copy>   (reads evaluations/*/pass<N>.json [matched harness] and
       evaluations/*/part0.json [canonical evaluator], validation/*.json; every planned run must be present and complete;
       missing runs are listed, never imputed; nothing is dropped or rerun because of its value)
Metric definitions are those of the paper / E2a / P1 aggregators:
  request TPS (per run)   mean over the 128 prompts of output tokens / CUDA-synchronized generation seconds
  pooled TPS (per run)    total output tokens / total seconds (secondary)
  tau (per run)           pooled acceptance = sum of acceptance lengths / verification steps (incl. bonus token)
  per cell                mean over timing passes 0/1/2; x_native = mapped mean request TPS / native mean request TPS
Pre-registered reproduction check (original prompts, refit vs the paper's seed-20260922 fit; README section 4):
  R1 (timing-free) |tau_refit - tau_paper| <= 0.05 on CodeAlpaca and on LiveCodeBench, and mapped outputs identical to the
     same-session native outputs on 128/128 prompts for both
  R2 (throughput)  |x_native_refit - x_native_paper| <= 0.03 on both, both ratios against the PAPER's native denominators
     (CodeAlpaca 171.262 = P1 three native passes; LiveCodeBench 179.225 = E2 three native passes)
  verdict: 'reproduced' (R1 and R2) | 'tau reproduced, throughput outside band' (R1 only) | 'not reproduced'
Fresh prompts (the E2b result): x_native and tau per cohort with same-session native passes; shown next to the paper cells
(three-fit means 0.905 / 0.882), the paper seed-20260922 values, and the refit's own same-session original-prompt ratio.
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2b_common import COHORTS, PKG, ROOT, read, sha  # noqa: E402

TAU_BAND, RATIO_BAND = 0.05, 0.03


def run_metrics(j):
    rows = j['rows']; acc = [x for r in rows for x in r['acceptance_lengths']]
    return dict(request_tps=st.mean(len(r['output_ids']) / r['seconds'] for r in rows),
                pooled_tps=sum(len(r['output_ids']) for r in rows) / sum(r['seconds'] for r in rows),
                tau=sum(acc) / len(acc), output_tokens=sum(len(r['output_ids']) for r in rows),
                cap_hits=sum(len(r['output_ids']) >= r['cap'] for r in rows), stopped=sum(r['finish_reason'] == 'stop' for r in rows),
                job_id=j.get('job_id'), gpu=j.get('gpu_name'), key=j.get('key'))


def collect(src, refit_sha):
    runs, rows, stray = {}, {}, []
    sha_of = {k: sha(ROOT / v['file']) for k, v in COHORTS.items()}
    for f in sorted((src / 'evaluations').glob('*/*.json')):
        j = read(f); c = j['contract']
        if j.get('preflight') or not j.get('complete') or len(j['rows']) != 128:
            stray.append(f'{f.parent.name[:10]}/{f.name} incomplete'); continue
        if 'eval_sha256' in c:
            m = re.fullmatch(r'pass(\d)\.json', f.name)
            cohort = next((k for k, v in COHORTS.items() if v['harness'] == 'matched' and sha_of[k] == c['eval_sha256']), None)
            r, ck = int(m.group(1)) if m else None, c.get('checkpoint_sha256')
        else:
            cohort = next((k for k, v in COHORTS.items() if v['harness'] == 'canonical' and v['file'] == c['case']['eval']), None)
            r, ck = c.get('timing_pass'), c.get('checkpoint_sha')
        if cohort is None or r is None or (c['method'] == 'mapped' and ck != refit_sha):
            stray.append(f'{f.parent.name[:10]}/{f.name} not in plan'); continue
        runs.setdefault((cohort, c['method']), {})[r] = run_metrics(j)
        rows.setdefault((cohort, c['method']), {})[r] = {x['id']: x['output_ids'] for x in j['rows']}
    return runs, rows, stray


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('--out', default=str(PKG / 'summary.json')); args = ap.parse_args()
    src = Path(args.src).resolve()
    plan = read(PKG / 'plan.json'); paper = read(PKG / 'reference/paper_results.json')
    receipt = read(src / 'validation/T2_codealpaca_fit_receipt.json')
    refit_sha = receipt['checkpoint_sha256']
    runs, rows, stray = collect(src, refit_sha)
    missing = [f"{p['tag']} pass {r}" for p in plan for r in p['passes'] if r not in runs.get((p['cohort'], p['method']), {})]
    cells = {}
    for cohort in COHORTS:
        nat, mp = runs.get((cohort, 'native'), {}), runs.get((cohort, 'mapped'), {})
        if not nat or not mp:
            continue
        n_tps = st.mean(v['request_tps'] for v in nat.values()); m_tps = st.mean(v['request_tps'] for v in mp.values())
        same = None
        if 0 in rows.get((cohort, 'native'), {}) and 0 in rows.get((cohort, 'mapped'), {}):
            a, b = rows[(cohort, 'native')][0], rows[(cohort, 'mapped')][0]
            same = sum(a.get(k) == v for k, v in b.items())
        cells[cohort] = dict(harness=COHORTS[cohort]['harness'], prompts=COHORTS[cohort]['prompts'],
                             complete=len(nat) == 3 and len(mp) == 3, native_passes=sorted(nat), mapped_passes=sorted(mp),
                             native_request_tps=n_tps, mapped_request_tps=m_tps, x_native=m_tps / n_tps,
                             native_tau=st.mean(v['tau'] for v in nat.values()), mapped_tau=st.mean(v['tau'] for v in mp.values()),
                             mapped_request_tps_sd=st.stdev([v['request_tps'] for v in mp.values()]) if len(mp) > 1 else None,
                             native_request_tps_sd=st.stdev([v['request_tps'] for v in nat.values()]) if len(nat) > 1 else None,
                             x_native_pooled=st.mean(v['pooled_tps'] for v in mp.values()) / st.mean(v['pooled_tps'] for v in nat.values()),
                             mapped_outputs_equal_native=f'{same}/128' if same is not None else None,
                             per_pass=dict(native=nat, mapped=mp))
    repro = {}
    for cohort, ref in (('codealpaca_original', paper['codealpaca_original']), ('code_original', paper['code_original'])):
        c = cells.get(cohort)
        if not c or not c['complete']:
            repro[cohort] = dict(status='incomplete'); continue
        ratio_paper_den = c['mapped_request_tps'] / ref['paper_denominator_tps']
        r1 = abs(c['mapped_tau'] - ref['mapped_tau']) <= TAU_BAND and c['mapped_outputs_equal_native'] == '128/128'
        r2 = abs(ratio_paper_den - ref['x_native_seed20260922']) <= RATIO_BAND
        repro[cohort] = dict(tau_refit=c['mapped_tau'], tau_paper_seed20260922=ref['mapped_tau'], tau_delta=c['mapped_tau'] - ref['mapped_tau'],
                             x_native_refit_paper_denominator=ratio_paper_den, x_native_paper_seed20260922=ref['x_native_seed20260922'],
                             x_native_delta=ratio_paper_den - ref['x_native_seed20260922'],
                             x_native_refit_same_session=c['x_native'], paper_table_cell=ref['table_cell'],
                             native_same_session_tps=c['native_request_tps'], native_paper_denominator_tps=ref['paper_denominator_tps'],
                             native_drift=c['native_request_tps'] / ref['paper_denominator_tps'] - 1,
                             mapped_refit_tps=c['mapped_request_tps'], mapped_paper_tps=ref['mapped_request_tps_mean'],
                             R1=r1, R2=r2)
    done = [repro[k] for k in repro if 'R1' in repro[k]]
    verdict = None
    if len(done) == 2:
        verdict = ('reproduced' if all(x['R1'] and x['R2'] for x in done) else
                   'tau reproduced, throughput outside band' if all(x['R1'] for x in done) else 'not reproduced')
    fresh = {}
    for cohort, orig, ref in (('codealpaca_fresh', 'codealpaca_original', paper['codealpaca_original']),
                              ('code_fresh', 'code_original', paper['code_original'])):
        if cohort in cells:
            fresh[cohort] = dict(x_native=cells[cohort]['x_native'], mapped_tau=cells[cohort]['mapped_tau'],
                                 native_tau=cells[cohort]['native_tau'], outputs_equal_native=cells[cohort]['mapped_outputs_equal_native'],
                                 complete=cells[cohort]['complete'], paper_table_cell=ref['table_cell']['x_native'],
                                 paper_seed20260922=ref['x_native_seed20260922'],
                                 refit_original_same_session=cells.get(orig, {}).get('x_native'),
                                 fresh_minus_original_same_session=(cells[cohort]['x_native'] - cells[orig]['x_native']) if orig in cells else None)
    audits = {n: read(src / 'validation' / n) for n in ('T2_codealpaca_collection_machine_audit.json', 'T2_codealpaca_fit_machine_audit.json')
              if (src / 'validation' / n).exists()}
    out = dict(pre_registration='README.md sections 3-4 (fixed 2026-11-07 before any E2b output)', bands=dict(tau=TAU_BAND, x_native=RATIO_BAND),
               refit=dict(checkpoint_sha256=refit_sha, bit_identical_to_paper=receipt['informational']['checkpoint_bit_identical_to_paper'],
                          first_last_logged_loss=[receipt['informational']['first_logged_loss'], receipt['informational']['final_logged_loss']],
                          paper_first_last_logged_loss=[receipt['informational']['paper_first_logged_loss'], receipt['informational']['paper_final_logged_loss']],
                          collection_contract_identical=audits.get('T2_codealpaca_collection_machine_audit.json', {}).get('e2b_checks', {}).get('contract_identical'),
                          preflight_outputs_identical=audits.get('T2_codealpaca_collection_machine_audit.json', {}).get('e2b_checks', {}).get('paper_output_identical_records'),
                          selected_positions=audits.get('T2_codealpaca_fit_machine_audit.json', {}).get('e2b_checks', {}).get('rollouts', {}).get('selected_positions')),
               fresh=fresh, reproduction=repro, reproduction_verdict=verdict, cells=cells, missing=missing, stray=stray)
    Path(args.out).write_text(json.dumps(out, indent=1, default=str) + '\n')
    for k, c in cells.items():
        print(f"{k:<20} x_native {c['x_native']:.3f}  tau mapped {c['mapped_tau']:.3f} native {c['native_tau']:.3f}  "
              f"same-as-native {c['mapped_outputs_equal_native']}  passes m{c['mapped_passes']} n{c['native_passes']}")
    for k, r in repro.items():
        print(k, {x: (round(v, 4) if isinstance(v, float) else v) for x, v in r.items() if x not in ('paper_table_cell',)})
    print('REPRODUCTION VERDICT:', verdict, '| MISSING:', missing or 'none', '| STRAY:', stray or 'none')


if __name__ == '__main__':
    main()
