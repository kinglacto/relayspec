#!/usr/bin/env python3
"""Per-run minute estimates from saved measurements (CPU only, local files). Writes estimates.json.

Timed generation of a T=1 run = (greedy T=0 request seconds of the same arm, 128 prompts)
                                x (T=1 / T=0 request-second ratio of the same pair, workload and method in Table 1)
  greedy seconds:  CodeAlpaca native / NuminaMath fits  p1_code_pairing_20260925 full passes (local copy)
                   CodeAlpaca / Chat in-domain fits     matched-domain robustness_summary.json passes
                   LiveCodeBench CodeAlpaca fits        p1_code_pairing_20260925 LCB passes (local copy)
  T=1/T=0 ratios:  paper_expansion_20260919 evaluations, native or NuminaMath-mapped, Table 1 code (for
                   CodeAlpaca and LCB) or chat cohort; measured T=1 seconds are used directly where the same
                   prompts were already sampled (reused-native cohorts; T4 Chat native: same prompts as the
                   Table 1 Llama Chat cohort up to the template date).
Per-job overhead (queue gap, archive extraction, asset hashing, model load, 2 warmups) is ~0.75 min in the
P1 logs (previous job's .out mtime -> next job's .err mtime); OVERHEAD_MIN = 1.5 is used to stay conservative.
A bounded preflight (7 prompts capped at <=64 tokens + the longest prompt at 2048) is budgeted at PF_MIN = 3.
"""
import json, statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
OVERHEAD_MIN, PF_MIN = 1.5, 3.0
NUMINA_SHA = {  # NuminaMath fits (original, subset43, subset44), node sha256 (cells.json of P1)
    'T1': ['0a910656d5ca1255', '3565bc6a2e84f506', 'd244ce647d1d91b1'],
    'T2': ['88f1145a3a9bff55', '46b29d5f310deb45', 'fa75648d9dbf5ebd'],
    'T4': ['03984555d76232c3', '8226c4b6d73881cc', '9feeb8afddd74f6d']}


def secs(rows):
    return sum(r['seconds'] for r in rows)


def main():
    t1 = defaultdict(list)  # (pair, task, method, temperature) -> request seconds per run
    for f in (EXPS / 'paper_expansion_20260919/evaluations').glob('*/part0.json'):
        j = json.loads(f.read_text()); c = j['contract']; p = c['case'].get('pair')
        task = c['case']['eval'].split('/')[-1].split('_')[0]
        if not p or task not in ('code', 'chat') or not j['complete'] or len(j['rows']) != 128: continue
        if c['method'] == 'mapped' and c['checkpoint_sha'][:16] not in NUMINA_SHA[p]: continue
        t1[(p, task, c['method'], c['temperature'])].append(secs(j['rows']))
    ratio = {k[:3]: st.mean(v) / st.mean(t1[k[:3] + (0.0,)]) for k, v in t1.items() if k[3] == 1.0}
    p1 = defaultdict(list)
    for f in (EXPS / 'p1_code_pairing_20260925/full_raw/p1_code_pairing_20260925/evaluations').glob('*/pass*.json'):
        j = json.loads(f.read_text()); c = j['contract']
        p1[(c['pair'], 'codealpaca', 'native' if c['method'] == 'native' else 'numina')].append(secs(j['rows']))
    for f in (EXPS / 'p1_code_pairing_20260925/full_raw/paper_expansion_20260919/evaluations').glob('*/part0.json'):
        j = json.loads(f.read_text()); c = j['contract']
        if 'code_confirmation' in c['case']['eval'] and c['checkpoint_sha'][:16] not in NUMINA_SHA[c['case']['pair']]:
            p1[(c['case']['pair'], 'lcb', 'codefit')].append(secs(j['rows']))
    for rel, default_pair in [('dflash_matched_domain_20260922/results/robustness_summary.json', 'T1'),
                              ('dflash_matched_domain_seed_extension_t2_t4_20260924/results/robustness_summary.json', None)]:
        for x in json.loads((EXPS / rel).read_text())['checkpoints']:
            for v in x['passes'].values():
                p1[(x.get('pair', default_pair), x['domain'], 'indomain')].append(v['seconds'])
    est, detail = {}, {}
    for pair in ('T1', 'T2', 'T4'):
        for (cohort, kind), (src, task, method) in {
                ('codealpaca', 'native'): ('greedy', 'code', 'native'), ('codealpaca', 'numina'): ('greedy', 'code', 'mapped'),
                ('codealpaca', 'indomain'): ('greedy', 'code', 'mapped'), ('chat', 'indomain'): ('greedy', 'chat', 'mapped'),
                ('lcb', 'codefit'): ('greedy', 'code', 'mapped'),
                ('lcb', 'native'): ('t1', 'code', 'native'), ('chat', 'native'): ('t1', 'chat', 'native')}.items():
            if src == 'greedy':
                g = st.mean(p1[(pair, cohort, kind)]); gen = g * ratio[(pair, task, method)]
                how = f'greedy {g / 60:.2f} min (n={len(p1[(pair, cohort, kind)])}) x T1/T0 {ratio[(pair, task, method)]:.3f}'
            else:
                gen = st.mean(t1[(pair, task, method, 1.0)]); how = f'Table-1 T=1 measured (n={len(t1[(pair, task, method, 1.0)])})'
            est[f'{pair}/{cohort}/{kind}'] = round(gen / 60 + OVERHEAD_MIN, 2)
            detail[f'{pair}/{cohort}/{kind}'] = dict(generation_min=round(gen / 60, 2), basis=how)
    out = dict(overhead_min=OVERHEAD_MIN, preflight_min=PF_MIN, minutes=est, detail=detail,
               t1_over_t0_ratio={'/'.join(k): round(v, 3) for k, v in sorted(ratio.items())})
    (HERE / 'estimates.json').write_text(json.dumps(out, indent=1) + '\n')
    for k in est: print(f'{k:<24} {est[k]:6.2f} min   {detail[k]["basis"]}')


if __name__ == '__main__':
    main()
