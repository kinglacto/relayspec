#!/usr/bin/env python3
"""L6d results (README Amendment A5; a copy of l6c_aggregate.py with the L6d module, rows and pairs; CPU; local read-only
node copy). Writes results_l6d.json and results_l6d.md (refuses to overwrite).

  python3 -B l6d_aggregate.py <l6 copy>

The dev-selected L6d arm's confirmation records (128 prompts, pass 0, canonical evaluator) must equal the audited L6d
template of their task except checkpoint_sha (= the audited export). Metrics are the paper's aggregate.metrics (tau =
pooled average acceptance length; request TPS = mean over prompts). x native uses the SAME denominator as results_l6b
(t1o's three same-campaign native passes per task, node08), read from results_l6b.json, so the row slots into that table.
The existing rows are reprinted from results_l6b.json unchanged. Band rule (README 3.6): |delta x native| <= 0.02 and
|delta tau| <= 2 % -> matches, else the faster cell leads.
"""
import json
import math
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))
import common_l6 as C  # noqa: E402
import common_l6d as X  # noqa: E402
from select_lr import load_cells, paper_metrics, task_of  # noqa: E402
from aggregate import BAND, allowed  # noqa: E402

REPRINT = [('lsq_r128_lr1e-4', 'L6: least-squares maps frozen + body LoRA r128'),
           ('ref:e10_mse25_lr1e-3', 'RelaySpec maps, Eq. 5, data-matched (8,192, LR 1e-3) = the frozen maps of the new row, no LoRA'),
           ('lsq_only', 'L6: least-squares maps alone'),
           ('ref:e10_auf_lr1e-3', 't1o: Xavier maps trained with AUF (no LoRA), LR 1e-3'),
           ('xavier_map_r128_lr1e-3', 'L6c: Xavier maps trained jointly + body LoRA r128'),
           ('xavier_r128_lr1e-3', 'L6: Xavier maps frozen + body LoRA r128')]
PAIRS = [('ref:e10_mse25_lr1e-3', 'what the body LoRA adds on top of the same frozen RelaySpec maps'),
         ('lsq_r128_lr1e-4', 'frozen gradient-descent vs frozen least-squares maps behind the same LoRA'),
         ('lsq_only', 'vs least-squares maps alone'),
         ('xavier_map_r128_lr1e-3', 'vs Xavier maps trained jointly with the LoRA (L6c)')]


def l6d_record(cells, task, sha):
    hit = [c for c in cells.values() if 'l6/l6d_eval.py' in c['contract'].get('code', {}) and task_of(c['contract']) == task
           and c['contract'].get('case', {}).get('cohort') is None and c['contract']['timing_pass'] == 0
           and c['contract']['checkpoint_sha'] == sha]
    assert len(hit) == 1, (task, len(hit))
    return hit[0]


def main():
    copy = Path(sys.argv[1])
    metrics = paper_metrics()
    prior = C.read(PKG / 'results_l6b.json')
    l6c = C.read(PKG / 'results_l6c.json')
    for f in ('results_l6d.json', 'results_l6d.md'):
        assert not (PKG / f).exists(), f'refusing to overwrite {f}'
    for t in C.TASKS:
        assert l6c['arm'] == 'xavier_map_r128_lr1e-3' and l6c['tasks'][t]['native_tps'] == prior['tasks'][t]['natives']['l6_and_reference_cells']['tps']
        prior['tasks'][t]['cells'][l6c['arm']] = dict(x_native=l6c['tasks'][t]['x_native'], tau=l6c['tasks'][t]['tau'])
    prior['summary'][l6c['arm']] = l6c['summary']
    tmpl = C.read(X.TEMPLATES)['templates']
    sel = C.read(X.SELECTION)
    arm = sel['selected']['gd']
    assert arm, 'no L6d candidate (both fits stopped)'
    audit = C.read(copy / 'audit' / f'export_{arm}.json'); assert audit['passed']
    sha = audit['export_sha256']
    cells = load_cells(copy)
    issues, row = [], {}
    for t in C.TASKS:
        c = l6d_record(cells, t, sha)
        ok, f, code = allowed(c['contract'], tmpl[t])
        if not (ok and len(c['rows']) == 128):
            issues.append(f'{t}: contract differs in {f} {code} or rows {len(c["rows"])}')
        nat = prior['tasks'][t]['natives']['l6_and_reference_cells']
        assert nat['source'] == 't1o' and len(nat['tps']) == 3
        m = metrics(c['rows'])
        row[t] = dict(x_native=m['mean_request_tps'] / (sum(nat['tps']) / 3), tau=m['average_acceptance'], tps=m['mean_request_tps'],
                      cap_hits=m['cap_hits'], output_tokens=m['output_tokens'], native_tps=nat['tps'], key=C.digest(c['contract']))
    xs = [row[t]['x_native'] for t in C.TASKS]; ts = [row[t]['tau'] for t in C.TASKS]
    summary = dict(hm_x_native=len(xs) / sum(1 / x for x in xs), gm_tau=math.exp(sum(map(math.log, ts)) / len(ts)))
    reading = {}
    for other, question in PAIRS:
        per = {}
        for t in C.TASKS:
            o = prior['tasks'][t]['cells'][other]
            d, dt = row[t]['x_native'] - o['x_native'], row[t]['tau'] / o['tau'] - 1
            per[t] = dict(label='matches' if abs(d) <= BAND and abs(dt) <= BAND else (f'{arm} leads' if d > 0 else f'{other} leads'),
                          delta_x_native=d, relative_delta_tau=dt)
        reading[f'{arm} vs {other}'] = dict(question=question, per_task=per,
                                            hm_x_native=[summary['hm_x_native'], prior['summary'][other]['hm_x_native']])
    out = dict(amendment=X.AMENDMENT, arm=arm, export_sha256=sha, tasks=row, summary=summary, selection=sel, reading=reading,
               issues=issues, denominator='t1o native passes 0-2 per task (node08), as in results_l6b.json',
               fit=dict(first_loss=audit['first_loss'], last_loss=audit['last_loss'], training_seconds=audit['training_seconds'],
                        gd_source=audit['gd_source']))
    C.write(PKG / 'results_l6d.json', out)
    hdr = '| Cell | Role | ' + ' | '.join(f'{t} x native | {t} tau' for t in C.TASKS) + ' | HM x native | GM tau |'
    lines = ['# L6d results (README Amendment A5; T1 = Qwen3-8B <- Qwen3-4B DFlash; canonical evaluator, pass 0)', '',
             hdr, '|---|---|' + '---:|' * (2 * len(C.TASKS) + 2)]
    lines.append(f'| **{arm}** | **L6d: RelaySpec GD maps frozen + body LoRA r128 (new)** | ' +
                 ' | '.join(f"{row[t]['x_native']:.3f} | {row[t]['tau']:.2f}" for t in C.TASKS) +
                 f" | {summary['hm_x_native']:.3f} | {summary['gm_tau']:.2f} |")
    for name, role in REPRINT:
        cl = [prior['tasks'][t]['cells'][name] for t in C.TASKS]; s = prior['summary'][name]
        lines.append(f'| {name} | {role} | ' + ' | '.join(f"{c['x_native']:.3f} | {c['tau']:.2f}" for c in cl) +
                     f" | {s['hm_x_native']:.3f} | {s['gm_tau']:.2f} |")
    lines += ['', 'Existing rows reprinted unchanged from results_l6b.json (xavier_map_r128_lr1e-3 from results_l6c.json). x native: same denominator for every row (t1o native '
              'passes 0-2 per task, node08). Cap hits of the new row: ' + ', '.join(f"{t} {row[t]['cap_hits']}" for t in C.TASKS) + '.',
              '', '## L6d dev selection (geometric-mean dev tau, 32-prompt dev subsets, pass 0)', '',
              *[f'- {k}: {v:.3f}' for k, v in sorted(sel['geometric_mean_tau'].items())],
              f"- selected: {sel['selected']['gd']} (rule: larger GM dev tau; within 1 % -> 1e-4)",
              *[f'- not a candidate: {k} ({v})' for k, v in sel.get('failed', {}).items()],
              '', '## Per-task dev tau', '', '| Arm | ' + ' | '.join(C.TASKS) + ' |', '|---|' + '---:|' * len(C.TASKS),
              *[f'| {a} | ' + ' | '.join(f"{sel['dev'][a][t]['tau']:.2f}" for t in C.TASKS) + ' |' for a in sorted(sel['dev'])],
              '', '## Reading (band rule, README 3.6)', '']
    for k, v in reading.items():
        lines.append(f"- {k} ({v['question']}): " + '; '.join(f"{t} {r['label']}" for t, r in v['per_task'].items()) +
                     '; HM ' + ' / '.join(f'{x:.3f}' for x in v['hm_x_native']))
    lines += ['', f"Fit: AUF loss first {audit['first_loss']:.3f}, last {audit['last_loss']:.3f}; training "
              f"{audit['training_seconds'] / 60:.1f} min. Frozen maps: t1o {X.GD_CELL} interface.pt (sha256 {X.GD_INTERFACE_SHA256[:12]}...), "
              f"re-fold vs the receipted t1o export ({X.GD_EXPORT_SHA256[:12]}...) exact on {audit['gd_source']['refold_exact_fraction']:.4%} of entries.",
              '', '## Issues', ''] + ([f'- {i}' for i in issues] or ['- none'])
    (PKG / 'results_l6d.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
