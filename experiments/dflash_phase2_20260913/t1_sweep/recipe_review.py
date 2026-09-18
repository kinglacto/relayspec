"""Audit the complete matched grid before common training-size selection."""
from pathlib import Path
import json
import math


def review(root):
    manifest = json.loads((root / 't1_sweep/manifest.json').read_text())
    fits = manifest['fits']
    expected = {(f['loss'], f['examples']) for f in fits}
    assert expected == {(loss, n) for loss in ('auf', 'mse', 'decay7')
                        for n in (4096, 8192, 16384)}
    assert len(fits) == 9
    data = json.loads((root / 'results/standalone_all.json').read_text())
    lookup = {}
    for row in data:
        if row['pair'] == 'T1' and row.get('cell') in {f['id'] for f in fits}:
            key = (row['cell'], row['task'])
            assert key not in lookup, f'Duplicate result: {key}'
            lookup[key] = row
    task_ids = {}
    sizes = {n: {'ratios': [], 'fit_seconds': [], 'missing': []}
             for n in (4096, 8192, 16384)}
    for fit in fits:
        assert fit['epochs'] == 3 and fit['anchors'] == 32
        assert set(fit['tasks']) == {'math', 'gsm', 'code', 'chat'}
        group = sizes[fit['examples']]
        summary_path = root / 'runs' / fit['id'] / 'summary.json'
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            recipe = summary['cell']['recipe']
            assert recipe['epochs'] == 3 and recipe['anchors'] == 32
            assert recipe['examples'] == fit['examples']
            assert summary['cell']['loss'] == fit['loss']
            assert not summary.get('initialized_from'), 'Continuation is not fresh training'
            if summary.get('complete'):
                group['fit_seconds'].append(summary['training_seconds'])
        for task in fit['tasks']:
            row = lookup.get((fit['id'], task))
            if row is None:
                group['missing'].append(f"{fit['id']}/{task}")
                continue
            ids = set(row['request_tps'])
            assert row['prompts'] == 128 and len(ids) == 128
            assert ids == task_ids.setdefault(task, ids), f'Cohort mismatch: {task}'
            ratio = row['speedup_vs_native']
            assert ratio is not None and math.isfinite(ratio) and ratio > 0
            assert row['emitted_per_verification'] is not None
            group['ratios'].append(ratio)
    ready = all(len(g['ratios']) == 12 and len(g['fit_seconds']) == 3
                for g in sizes.values())
    lines = ['# Common training-size review', '',
             'Selection is ready for review.' if ready else
             '**Selection pending: the full nine-fit, 36-workload grid is not complete.**', '',
             'Each size covers all three losses and all four workloads. The geometric '
             'mean gives each loss/workload equal weight; it is not pooled deployment '
             'throughput. Worst-cell gain exposes regressions hidden by averaging. '
             'Fit cost sums the three completed fresh three-epoch fits, excluding '
             'reusable capture and evaluation. No partial-grid aggregate is used to rank sizes.', '',
             '| Examples | Completed workload cells | Completed fits | Geometric-mean gain vs native | Worst-cell gain vs native | Three-fit GPU hours |',
             '|---|---:|---:|---:|---:|---:|']
    for n, g in sizes.items():
        complete = len(g['ratios']) == 12 and len(g['fit_seconds']) == 3
        geo = math.exp(sum(map(math.log, g['ratios'])) / 12) if complete else None
        gain = f'{100 * (geo - 1):+.2f}%' if complete else 'pending'
        worst = f'{100 * (min(g["ratios"]) - 1):+.2f}%' if complete else 'pending'
        cost = f'{2 * sum(g["fit_seconds"]) / 3600:.3f}' if complete else 'pending'
        lines.append(f'| {n} | {len(g["ratios"])}/12 | {len(g["fit_seconds"])}/3 | {gain} | {worst} | {cost} |')
    lines += ['', 'These are descriptive comparisons, not an automatic winner rule. '
              'Inspect the per-workload table and uncertainty before selecting. '
              'This evaluation informs selection and is not untouched confirmation.', '']
    (root / 'results/recipe_review.md').write_text('\n'.join(lines))
    print('Complete grid ready for recipe review' if ready else 'Recipe selection pending')
    return ready


if __name__ == '__main__':
    review(Path(__file__).resolve().parents[1])
