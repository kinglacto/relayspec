"""Paired prompt uncertainty and summed-latency costs for all scaling cells."""
from pathlib import Path
from collections import defaultdict
import json, re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/dflash_scaling_decay_20260913/results'
raw = defaultdict(dict)
families = ['dflash_transformers_20260912', 'dflash_decay32_20260912',
            'dflash_scaling_transformers_20260912', 'dflash_scaling_decay_20260913']
for family in families:
    for path in (ROOT / 'experiments' / family / 'measurements').glob('*.json'):
        if family == families[0] and '_full_rerun_' not in path.name:
            continue
        x = json.loads(path.read_text())
        if x.get('phase') == 'gate' or '_gate_' in path.name:
            continue
        for method, rows in x.get('methods', {}).items():
            key = (family, x['domain'], method)
            for row in rows:
                gid = row['group_id']
                if gid in raw[key]:
                    assert raw[key][gid] == row, (key, gid, 'conflicting rows')
                raw[key][gid] = row

results = []
for loss, family in [('AUF', families[2]), ('Decaying CE', families[3])]:
    for cell in json.loads((ROOT / 'experiments' / family / 'results/table.json').read_text()):
        d, n, a = cell['domain'], cell['examples'], cell['anchors']
        kind = 'maps_full' if cell['architecture'] in ['maps', 'maps_full'] else 'body_r128'
        if cell['reused']:
            source = families[0] if loss == 'AUF' else families[1]
            method = kind if loss == 'AUF' else 'decay32_' + kind
        else:
            source = family
            method = f'scale_ce_{kind}_n{n}_a{a}' if loss != 'AUF' else f"scale_{'maps' if kind == 'maps_full' else 'body'}_n{n}_a{a}"
        rows = raw[source, d, method]
        native = raw[families[0], d, 'native']
        assert len(rows) == 128 and rows.keys() == native.keys(), (source, d, method, len(rows))
        ids = sorted(rows)
        elapsed = np.array([rows[k]['seconds'] for k in ids])
        elapsed_native = np.array([native[k]['seconds'] for k in ids])
        tps = np.array([len(rows[k]['output_ids']) / rows[k]['seconds'] for k in ids])
        tps_native = np.array([len(native[k]['output_ids']) / native[k]['seconds'] for k in ids])
        draws = np.random.default_rng(42).integers(0, 128, size=(2000, 128))
        gain = 100 * (tps[draws].mean(1) / tps_native[draws].mean(1) - 1)
        latency = 100 * (1 - elapsed[draws].sum(1) / elapsed_native[draws].sum(1))
        results.append(dict(cell, loss=loss, source_method=method,
            native_gain_ci95=np.quantile(gain, [.025, .975]).tolist(),
            summed_latency_reduction_pct=float(100 * (1 - elapsed.sum() / elapsed_native.sum())),
            summed_latency_reduction_ci95=np.quantile(latency, [.025, .975]).tolist(),
            evaluation_seconds=float(elapsed.sum()), evaluation_gpu_hours=float(elapsed.sum() / 3600),
            incremental_generation_gpu_hours=0, incremental_feature_extraction_gpu_hours=0,
            preparation_cost_scope='Marginal cost conditional on the existing frozen caches; historical cache construction is excluded, not zero.'))
OUT.mkdir(exist_ok=True)
(OUT / 'paired_analysis.json').write_text(json.dumps(dict(rows=results,
    uncertainty='2000 paired prompt bootstrap draws, seed42; sampling uncertainty only, not repeated-device timing noise.',
    preparation='No new rollout generation or feature extraction for this sweep. Fit-only cost equals marginal preparation cost given reusable caches; this is not cold-start end-to-end cost.'), indent=2))
print('Paired scaling analyses:', len(results))
