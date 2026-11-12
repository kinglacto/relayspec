#!/usr/bin/env python3
"""E7b (README Amendment A3): 3-way results and the pre-registered pairwise decision (local, CPU).

  python3 -B aggregate_e7b.py <E7 evaluation copy (dist/node_copy/g10)> <T6 evaluation copy> [<out dir>]

Metrics per evaluation: the paper's experiments/paper_expansion_20260919/aggregate.metrics, unchanged (mean request TPS,
pooled tau), as aggregate.py. T3 / T5 mapped cells and the Llama-3.2-3B AR cells are E7's (node09, 2026-11-11, not re-timed);
T6 cells are E7b's (node09). xAR = mapped TPS / AR TPS of the same workload; HM = harmonic mean over the four workloads.
Decision (A3.5): for each proxy in validation/proxy_release_E7b.json and each pair of candidates, aggregate.decide (E7 section 2.5
rule, unchanged) with the lower-proxy candidate as the predicted winner, on HM TPS and on mean tau; plus the full 3-way order
agreement overall and per workload (concordant / discordant / tied pairs; ties = |ratio - 1| <= 3%).
Writes results_e7b.json.
"""
import itertools
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_e7 as E  # noqa: E402

PAIRS = E.E7B_PAIRS


def hm(xs):
    return len(xs) / sum(1 / x for x in xs)


def decide(pred, other, per_w_winner, overall):
    """aggregate.decide for one candidate pair (identical logic, pair names generalised)."""
    r = overall[pred] / overall[other]
    wins = sum(1 for w in per_w_winner.values() if w in (pred, 'tie'))
    if abs(r - 1) <= E.TIE:
        return 'INCONCLUSIVE', r, wins
    if r > 1:
        return ('CONFIRMED' if wins >= 3 else 'INCONCLUSIVE'), r, wins
    return 'REFUTED', r, wins


def winner(a, b, va, vb):
    return 'tie' if abs(va / vb - 1) <= E.TIE else (a if va > vb else b)


def order_agreement(rank, values):
    """rank: predicted best-first list; values: metric (higher better). Concordant / discordant / tied pairs."""
    out = dict(concordant=0, discordant=0, tied=0)
    for a, b in itertools.combinations(PAIRS, 2):
        w = winner(a, b, values[a], values[b])
        if w == 'tie':
            out['tied'] += 1
        elif rank.index(w) < rank.index(b if w == a else a):
            out['concordant'] += 1
        else:
            out['discordant'] += 1
    out['final_order'] = sorted(PAIRS, key=lambda p: -values[p])
    out['same_order'] = out['final_order'] == rank
    return out


def cells_from(copy, pairs, methods=('mapped', 'ar')):
    sys.path.insert(0, str(E.EXPANSION))
    from aggregate import metrics
    cells = {}
    for f in sorted((Path(copy) / 'evaluations').glob('*/part0.json')):
        d = E.read(f)
        c = d['contract']
        if not d['complete'] or len(d['rows']) != 128 or c['case']['pair'] not in pairs or c['method'] not in methods or c['timing_pass'] != 0:
            continue
        task = Path(c['case']['eval']).stem.split('_')[0]
        m = metrics(d['rows'])
        name = f"{c['case']['pair']}_{c['method']}_{task}"
        assert name not in cells, name
        cells[name] = dict(tps=m['mean_request_tps'], tau=m.get('average_acceptance'), key=d['key'], gpu=d.get('gpu_name'), job=d.get('job_id'))
    return cells


def main():
    e7copy, t6copy = Path(sys.argv[1]), Path(sys.argv[2])
    dest = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / 'results'
    cells = cells_from(e7copy, ('T3', 'T5'))
    cells.update(cells_from(t6copy, ('T6',), ('mapped',)))
    rel = E.read(HERE / 'validation' / E.E7B_PROXY_RELEASE)
    table = {}
    for p in PAIRS:
        row = dict(tps={}, xar={}, tau={})
        for t in E.TASKS:
            m, ar = cells[f'{p}_mapped_{t}'], cells[f'T3_ar_{t}']
            row['tps'][t], row['tau'][t], row['xar'][t] = m['tps'], m['tau'], m['tps'] / ar['tps']
        row.update(hm_tps=hm(list(row['tps'].values())), hm_xar=hm(list(row['xar'].values())), mean_tau=statistics.mean(row['tau'].values()),
                   CF=rel['proxies'][p]['CF'], P1=rel['proxies'][p]['P1'], final_context_error=rel['proxies'][p]['final_context_error_probe'],
                   P2=rel['proxies'][p]['P2'], P1_step256=rel['proxies'][p]['P1_step256'], final_objective=rel['proxies'][p]['final_objective_last10'])
        table[p] = row
    hm_tps = {p: table[p]['hm_tps'] for p in PAIRS}
    mean_tau = {p: table[p]['mean_tau'] for p in PAIRS}
    verdicts = {}
    for name, rank in rel['predicted_ranking_best_first'].items():
        v = dict(predicted_ranking=rank, overall_tps=order_agreement(rank, hm_tps), overall_tau=order_agreement(rank, mean_tau),
                 per_workload_tps={t: order_agreement(rank, {p: table[p]['tps'][t] for p in PAIRS}) for t in E.TASKS},
                 per_workload_tau={t: order_agreement(rank, {p: table[p]['tau'][t] for p in PAIRS}) for t in E.TASKS}, pairwise={})
        for a, b in itertools.combinations(PAIRS, 2):
            pred, other = (a, b) if rank.index(a) < rank.index(b) else (b, a)
            pw_tps = {t: winner(pred, other, table[pred]['tps'][t], table[other]['tps'][t]) for t in E.TASKS}
            pw_tau = {t: winner(pred, other, table[pred]['tau'][t], table[other]['tau'][t]) for t in E.TASKS}
            vt, rt, wt = decide(pred, other, pw_tps, hm_tps)
            va, ra, wa = decide(pred, other, pw_tau, mean_tau)
            v['pairwise'][f'{a}/{b}'] = dict(predicted_winner=pred, throughput_verdict=vt, hm_tps_ratio_pred_over_other=rt, workloads_won_or_tied_tps=wt,
                                             per_workload_tps_winner=pw_tps, acceptance_verdict=va, mean_tau_ratio_pred_over_other=ra,
                                             workloads_won_or_tied_tau=wa, per_workload_tau_winner=pw_tau)
        v['ranks_all_three_correctly_tps'] = all(x['throughput_verdict'] == 'CONFIRMED' for x in v['pairwise'].values())
        v['ranks_all_three_correctly_tau'] = all(x['acceptance_verdict'] == 'CONFIRMED' for x in v['pairwise'].values())
        verdicts[name] = v
    out = dict(table=table, cells=cells, hm_tps=hm_tps, mean_tau=mean_tau, verdicts=verdicts, proxy_release_locked_at=rel['timestamp'],
               proxy_release_sha256=E.sha(HERE / 'validation' / E.E7B_PROXY_RELEASE))
    E.write(dest / 'results_e7b.json', out)
    for p in PAIRS:
        r = table[p]
        print(p, f"CF {r['CF']:.4f} P1 {r['P1']:.4f} final {r['final_context_error']:.4f}", ' '.join(f"{t} {r['xar'][t]:.3f}" for t in E.TASKS),
              f"HMxAR {r['hm_xar']:.3f}", ' '.join(f"{r['tau'][t]:.3f}" for t in E.TASKS), f"meantau {r['mean_tau']:.3f} HMTPS {r['hm_tps']:.2f}")
    for n, v in verdicts.items():
        print(n, v['predicted_ranking'], 'TPS order', v['overall_tps']['final_order'], {k: x['throughput_verdict'] + '/' + x['acceptance_verdict'] for k, x in v['pairwise'].items()})


if __name__ == '__main__':
    main()
