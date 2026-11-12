#!/usr/bin/env python3
"""E7 results and the pre-registered decision (local, CPU). Writes results.json / results.md (or into <out dir>).

  python3 -B aggregate.py <copy> [<out dir>]

Per evaluation run the paper's metric code is used unchanged (experiments/paper_expansion_20260919/aggregate.metrics:
mean request TPS = mean over prompts of output tokens / synchronized generation seconds; tau = pooled acceptance).
Decision rule (README 2.5, fixed before any output):
  per workload w: r_w = TPS_T3 / TPS_T5 (mean over timing passes); |r_w - 1| <= 3% -> tie, else the faster pair wins w;
  overall: harmonic mean of TPS over the four workloads per pair; HM ratio within 3% -> tie;
  the proxy prediction (validation/proxy_release.json, locked before any evaluation output) is
    CONFIRMED    if the predicted pair has the higher HM TPS (beyond the tie band) and wins or ties >= 3 of 4 workloads,
    REFUTED      if the other pair has the higher HM TPS beyond the tie band,
    INCONCLUSIVE otherwise (HM tie, or the predicted pair wins the HM but loses 2+ workloads);
  the same rule is applied to acceptance (mean tau over workloads) -- the proxy targets acceptance, while throughput also
  includes drafter cost (Llama-3.1-8B DFlash vs Qwen3-4B DFlash + tokenizer bridge).
  H0 (same-family default) is reported as: T3 has the higher HM TPS.
"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402


def hm(xs):
    return len(xs) / sum(1 / x for x in xs)


def decide(pred, per_w, overall):
    other = 'T5' if pred == 'T3' else 'T3'
    r = overall[pred] / overall[other]
    wins = sum(1 for w in per_w.values() if w['winner'] in (pred, 'tie'))
    if abs(r - 1) <= E.TIE:
        return 'INCONCLUSIVE', r, wins
    if r > 1:
        return ('CONFIRMED' if wins >= 3 else 'INCONCLUSIVE'), r, wins
    return 'REFUTED', r, wins


def main():
    copy = Path(sys.argv[1])
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE
    sys.path.insert(0, str(E.EXPANSION))
    from aggregate import metrics
    runs = {}
    for f in sorted((copy / 'evaluations').glob('*/part0.json')):
        d = E.read(f)
        c = d['contract']
        if not d['complete'] or len(d['rows']) != 128:
            continue
        task = Path(c['case']['eval']).stem.split('_')[0]
        runs.setdefault((c['case']['pair'], c['method'], task), []).append(dict(metrics(d['rows']), timing_pass=c['timing_pass'], key=d['key']))
    cells = {}
    for (pair, method, task), rs in runs.items():
        cells[f'{pair}_{method}_{task}'] = dict(pair=pair, method=method, task=task, passes=[r['timing_pass'] for r in rs],
                                               tps=statistics.mean(r['mean_request_tps'] for r in rs), tau=statistics.mean(r['average_acceptance'] for r in rs)
                                               if all(r.get('average_acceptance') for r in rs) else None,
                                               tps_sd=statistics.pstdev([r['mean_request_tps'] for r in rs]) if len(rs) > 1 else None,
                                               cap_hits=statistics.mean(r['cap_hits'] for r in rs))
    per_w, tps, tau = {}, {p: [] for p in E.PAIRS}, {p: [] for p in E.PAIRS}
    for t in E.TASKS:
        a, b = cells.get(f'T3_mapped_{t}'), cells.get(f'T5_mapped_{t}')
        if not (a and b):
            continue
        r = a['tps'] / b['tps']
        per_w[t] = dict(tps_T3=a['tps'], tps_T5=b['tps'], ratio_T3_over_T5=r, tau_T3=a['tau'], tau_T5=b['tau'],
                        winner='tie' if abs(r - 1) <= E.TIE else ('T3' if r > 1 else 'T5'),
                        tau_winner='tie' if abs(a['tau'] / b['tau'] - 1) <= E.TIE else ('T3' if a['tau'] > b['tau'] else 'T5'))
        tps['T3'].append(a['tps']); tps['T5'].append(b['tps']); tau['T3'].append(a['tau']); tau['T5'].append(b['tau'])
    out = dict(cells=cells, per_workload=per_w, complete=len(per_w) == 4)
    rel_f = copy / 'validation/proxy_release.json'
    rel_f = rel_f if rel_f.exists() else HERE / 'validation/proxy_release.json'
    if out['complete'] and rel_f.exists():
        rel = E.read(rel_f)
        pred = rel['prediction']['predicted_winner']
        overall_tps = {p: hm(tps[p]) for p in E.PAIRS}
        overall_tau = {p: statistics.mean(tau[p]) for p in E.PAIRS}
        v_tps, r_tps, w_tps = decide(pred, per_w, overall_tps)
        per_tau = {t: dict(winner=w['tau_winner']) for t, w in per_w.items()}
        v_tau, r_tau, w_tau = decide(pred, per_tau, overall_tau)
        out['decision'] = dict(predicted_winner=pred, proxies=rel.get('proxies'), prediction_locked_at=rel.get('timestamp'),
                               hm_tps=overall_tps, mean_tau=overall_tau, throughput_verdict=v_tps, throughput_hm_ratio_pred_over_other=r_tps,
                               throughput_workloads_won_or_tied=w_tps, acceptance_verdict=v_tau, acceptance_ratio_pred_over_other=r_tau,
                               acceptance_workloads_won_or_tied=w_tau, H0_same_family_wins=overall_tps['T3'] > overall_tps['T5'] * (1 + E.TIE),
                               secondary_predictions=rel['prediction'])
        # Amendment A1: every locked proxy ranking (P1 primary; CF = closed form; P2, step 256, final objective) scored with the
        # same rule, plus plain agreement with the HM / per-workload winners (ties counted separately)
        out['proxy_rankings'] = {}
        for name, key in (('P1', 'predicted_winner'), ('CF', 'by_closed_form'), ('P2', 'by_P2'), ('P1_step256', 'by_step256'),
                          ('final_objective', 'by_final_objective')):
            w = rel['prediction'].get(key)
            if w is None:
                continue
            vt, rt, wt = decide(w, per_w, overall_tps)
            va, ra, wa = decide(w, per_tau, overall_tau)
            out['proxy_rankings'][name] = dict(
                predicted_winner=w, throughput_verdict=vt, acceptance_verdict=va,
                same_as_hm_tps_winner=w == max(E.PAIRS, key=lambda p: overall_tps[p]), same_as_mean_tau_winner=w == max(E.PAIRS, key=lambda p: overall_tau[p]),
                per_workload_tps={t: ('tie' if x['winner'] == 'tie' else x['winner'] == w) for t, x in per_w.items()},
                per_workload_tps_raw={t: w == ('T3' if x['ratio_T3_over_T5'] > 1 else 'T5') for t, x in per_w.items()},
                per_workload_tau={t: ('tie' if x['tau_winner'] == 'tie' else x['tau_winner'] == w) for t, x in per_w.items()})
    paper = E.read(HERE / 'data/reference/paper_t3.json')['standalone_mapped']
    out['replication_T3'] = {t: dict(e7_tps=cells.get(f'T3_mapped_{t}', {}).get('tps'), paper_tps=paper[t]['mean_request_tps'],
                                     e7_tau=cells.get(f'T3_mapped_{t}', {}).get('tau'), paper_tau=paper[t]['tau']) for t in E.TASKS}
    proxies = copy / 'proxy/proxies.json'
    if proxies.exists():
        p = E.read(proxies)
        out['proxy_cost'] = {pair: dict(updates_fraction=E.PROXY_STEP / E.STEPS, records_needed_fraction=(8 * E.PROXY_STEP + E.PROBE) / E.COUNT,
                                        fit_seconds=p[pair]['fit_seconds']) for pair in E.PAIRS}
    E.write(dest / 'results.json', out)
    md = ['# E7 results (generated by aggregate.py; do not edit)', '', '| Workload | TPS T3 | TPS T5 | T3/T5 | winner | tau T3 | tau T5 | paper T3 TPS / tau |', '|---|---:|---:|---:|---|---:|---:|---|']
    for t, w in per_w.items():
        rp = out['replication_T3'][t]
        md.append(f"| {t} | {w['tps_T3']:.2f} | {w['tps_T5']:.2f} | {w['ratio_T3_over_T5']:.3f} | {w['winner']} | {w['tau_T3']:.3f} | {w['tau_T5']:.3f} | "
                  f"{rp['paper_tps']:.2f} / {rp['paper_tau']:.3f} |")
    md += ['', '```', json.dumps(out.get('decision'), indent=1), '```']
    (dest / 'results.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
