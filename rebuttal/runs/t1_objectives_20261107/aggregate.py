#!/usr/bin/env python3
"""Final aggregation (CPU, local): results/summary.json + results/tables.md. Metric definitions are fixed (README 3.6):

  request TPS of a run   mean over prompts of output tokens / CUDA-synchronised generation seconds (canonical evaluator)
  x native               mapped request TPS (pass 0; E6 mean over passes when the optional passes ran) / mean native
                         request TPS over the 3 native passes of the same task, same campaign and node
  tau                    pooled emitted tokens per verification step incl. the bonus token (deterministic; primary metric
                         for every between-arm comparison because all mapped checkpoints have identical per-step cost)
  HM                     harmonic mean over the four tasks (the paper's Table 22 convention); geomean tau also reported
Also: cap hits, outputs identical to native pass 0 (informational), and the fit diagnostics from audit/fit_full_<arm>.json
(final Eq. 5 terms on the two fixed 64-example sets, clipped-step fraction) and reproduction rows against the paper records
(reference/paper_reference.json). All runs present are reported; missing cells are listed, never imputed.

  aggregate.py <copy of node package dir> [--audits <dir with fit_full_*.json>]
"""
import argparse
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import common_t1o as T  # noqa: E402


def run_metrics(v):
    rows = v['rows']
    steps = [x for r in rows for x in r['acceptance_lengths']]
    return dict(prompts=len(rows), tps=statistics.mean(len(r['output_ids']) / r['seconds'] for r in rows),
                pooled_tps=sum(len(r['output_ids']) for r in rows) / sum(r['seconds'] for r in rows),
                tau=sum(steps) / len(steps), cap_hits=sum(r['finish_reason'] == 'length' for r in rows),
                outputs={r['id']: r['output_ids'] for r in rows})


def collect(src):
    shas = {}
    for p in (PKG / 'validation').glob('fit_*_receipt.json'):
        shas[T.read(p)['export_sha256']] = p.name[len('fit_'):-len('_receipt.json')]
    cells = defaultdict(list)
    for f in sorted((src / 'evaluations').glob('*/part*.json')):
        v = T.read(f)
        if not v.get('complete'):
            continue
        c = v['contract']
        pair = c['case']['pair']
        cohort = 'dev' if c['case'].get('cohort') == T.DEV_MARKER else 'confirmation'
        files = T.DEV_FILES if cohort == 'dev' else ({t: T.read(T.OLD / f'configs/{pair}.json')['eval'][t] for t in T.TASKS})
        task = next(t for t in T.TASKS if c['case']['eval'] == files[t])
        arm = ('native' if pair == 'T1' else 'native_t4') if c['method'] == 'native' else shas.get(c['checkpoint_sha'], 'UNKNOWN')
        cells[(arm, task, cohort)].append(dict(timing_pass=c['timing_pass'], key=v['key'], **run_metrics(v)))
    return cells


def hm(values):
    return len(values) / sum(1 / v for v in values) if values and all(v > 0 for v in values) else None


def geo(values):
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values and all(v > 0 for v in values) else None


def summarize(cells):
    natives = {}
    for (arm, task, cohort), runs in cells.items():
        if arm in ('native', 'native_t4') and cohort == 'confirmation':
            natives[(arm, task)] = dict(passes=sorted(r['timing_pass'] for r in runs), tps=statistics.mean(r['tps'] for r in runs),
                                        tps_sd=statistics.pstdev([r['tps'] for r in runs]), tau=statistics.mean(r['tau'] for r in runs),
                                        outputs=min(runs, key=lambda r: r['timing_pass'])['outputs'])
    arms = {}
    for (arm, task, cohort), runs in cells.items():
        if arm.startswith('native'):
            continue
        pair = T.ARMS[arm]['pair'] if arm in T.ARMS else 'T1'
        nat = natives.get(('native' if pair == 'T1' else 'native_t4', task))
        tps = statistics.mean(r['tps'] for r in runs)
        rec = dict(passes=sorted(r['timing_pass'] for r in runs), tps=tps, tau=statistics.mean(r['tau'] for r in runs),
                   cap_hits=runs[0]['cap_hits'], prompts=runs[0]['prompts'])
        if cohort == 'confirmation' and nat:
            rec['x_native'] = tps / nat['tps']
            rec['outputs_equal_native'] = sum(nat['outputs'].get(k) == o for k, o in runs[0]['outputs'].items())
        arms.setdefault(arm, {}).setdefault(cohort, {})[task] = rec
    for arm, by in arms.items():
        conf = by.get('confirmation', {})
        if set(conf) == set(T.TASKS):
            by['summary'] = dict(hm_x_native=hm([conf[t].get('x_native') for t in T.TASKS if conf[t].get('x_native')]),
                                 geomean_tau=geo([conf[t]['tau'] for t in T.TASKS]))
    return {f'{a}|{t}': {k: v for k, v in n.items() if k != 'outputs'} for (a, t), n in natives.items()}, arms


def table(arms, rows, title, ref=None):
    lines = [f'### {title}', '', '| Arm | ' + ' | '.join(f'{t} xnat | {t} tau' for t in T.TASKS) + ' | HM xnat | geo tau |',
             '|---|' + '---:|' * (2 * len(T.TASKS) + 2)]
    for arm, label in rows:
        conf = arms.get(arm, {}).get('confirmation', {})
        cells = []
        for t in T.TASKS:
            r = conf.get(t)
            cells += [f"{r['x_native']:.3f}" if r and r.get('x_native') else '--', f"{r['tau']:.2f}" if r else '--']
        s = arms.get(arm, {}).get('summary', {})
        cells += [f"{s['hm_x_native']:.3f}" if s.get('hm_x_native') else '--', f"{s['geomean_tau']:.2f}" if s.get('geomean_tau') else '--']
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('--audits', type=Path)
    a = ap.parse_args()
    cells = collect(a.src)
    natives, arms = summarize(cells)
    ref = T.read(PKG / 'reference/paper_reference.json')
    audits = {}
    for arm in T.ARMS:
        p = (a.audits or a.src / 'audit') / f'fit_full_{arm}.json'
        if p.is_file():
            v = T.read(p)
            audits[arm] = dict(diagnostics=v.get('diagnostics'), instrumentation=v.get('instrumentation'),
                               reproduction=v.get('reproduction'), history=v.get('history'))
    repro = {}
    for arm, cell in [('e6_both', 'T1_mse25_n16384_e3_lr0.001'), ('e10_mse25_lr1e-3', 'T1_mse25_n8192_e3_lr0.001'),
                      ('e10_mse32_lr1e-3', 'T1_sweep_mse_n8192_a32_e3'), ('e10_auf_lr1e-4', 'T1_sweep_auf_n8192_a32_e3'),
                      ('e10_decay_lr1e-4', 'T1_sweep_decay7_n8192_a32_e3')]:
        conf = arms.get(arm, {}).get('confirmation', {})
        paper = ref['evals_phase2_harness'][cell]
        repro[arm] = {t: dict(tau=conf[t]['tau'] if t in conf else None, paper_tau=paper[t]['tau'],
                              x_native=conf[t].get('x_native') if t in conf else None, paper_x_native=paper[t]['x_native'])
                      for t in T.TASKS}
    repro['e6_both']['table34_x_native_tau'] = ref['table34_t1_numina']['values']
    planned = [(arm, t) for arm, v in T.ARMS.items() if v['pair'] == 'T1' and not v.get('optional') and arm not in T.E5_ARMS
               for t in T.TASKS] + [('native', t) for t in T.TASKS]
    missing = [f'{arm}|{t}' for arm, t in planned if not (arm == 'native' and f'native|{t}' in natives)
               and t not in arms.get(arm, {}).get('confirmation', {})]
    summary = dict(natives=natives, arms=arms, fit_audits=audits, reproduction=repro, missing=missing,
                   e5_selection=T.read(PKG / 'data/e5_selection.json') if (PKG / 'data/e5_selection.json').is_file() else None)
    T.write(PKG / 'results/summary.json', summary)
    md = ['# T1 objectives package: results (generated by aggregate.py)', '']
    md.append(table(arms, [('e10_mse25_lr1e-4', 'MSE (Eq. 5, 25%) LR 1e-4'), ('e10_mse25_lr1e-3', 'MSE (Eq. 5, 25%) LR 1e-3'),
                           ('e10_mse32_lr1e-4', 'MSE (Eq. 5, 32 resp. pos.) LR 1e-4'), ('e10_mse32_lr1e-3', 'MSE (Eq. 5, 32 resp. pos.) LR 1e-3'),
                           ('e10_auf_lr1e-4', 'AUF LR 1e-4 (Table 22 recipe)'), ('e10_auf_lr1e-3', 'AUF LR 1e-3'),
                           ('e10_decay_lr1e-4', 'Decaying CE LR 1e-4 (Table 22 recipe)'), ('e10_decay_lr1e-3', 'Decaying CE LR 1e-3'),
                           ('e6_both', 'Canonical recipe point (16,384, MSE 25%, LR 1e-3)')],
                    'E10b loss-only grid (8,192 Table-22 trajectories, Xavier init, 3,072 updates)'))
    md.append(table(arms, [('e6_both', 'Eq. 5 both terms (canonical)'), ('e6_perstream', 'Per-stream term only'),
                           ('e6_fused', 'Fused-context term only')], 'E6 Eq. 5 ablation (canonical recipe, 16,384)'))
    md.append(table(arms, [('e10_mse25_lr1e-3', 'lambda = 0 (reconstruction only)'), ('e5_hybrid_l0.1', 'lambda = 0.1'),
                           ('e5_hybrid_l1', 'lambda = 1'), ('e10_auf_lr1e-3', 'AUF only')],
                    'E5 hybrid reconstruction + lambda AUF (8,192, LR 1e-3)'))
    if any(arm in arms for arm in T.T4_ARMS):
        md.append(table(arms, [('t4e6_perstream', 'T4 per-stream only'), ('t4e6_fused', 'T4 fused-context only')], 'Optional E6 on T4'))
    md.append('### Fit diagnostics (final maps; Eq. 5 terms on fixed 64-example sets at the 25% positions)\n')
    md.append('| Arm | rows 0-63 per-stream | rows 0-63 fused | rows 8192-8255 per-stream | rows 8192-8255 fused | clipped steps |\n|---|---:|---:|---:|---:|---:|')
    for arm, v in audits.items():
        d, i = v.get('diagnostics') or {}, v.get('instrumentation') or {}
        f = lambda s, k: f"{d[s][k]:.4f}" if d.get(s) else '--'
        md.append(f"| {arm} | {f('rows_0_63', 'per_stream')} | {f('rows_0_63', 'fused_context')} | {f('rows_8192_8255', 'per_stream')} | "
                  f"{f('rows_8192_8255', 'fused_context')} | {i.get('clipped_fraction', float('nan')):.3f} |")
    md.append(f"\nMissing planned cells: {missing or 'none'}\n")
    (PKG / 'results').mkdir(exist_ok=True)
    (PKG / 'results/tables.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
