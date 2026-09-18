"""Report complete selected T1 probe cohorts against controls on the same node."""
import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['math', 'code'], default='math')
    args = parser.parse_args()
    manifest = read(ROOT / ('probe_code_manifest.json' if args.task == 'code' else 'probe_evaluation_manifest.json'))
    stem = 'probes_code' if args.task == 'code' else 'probes'
    expected = next(row['cohort_ids'] for row in read(ROOT.parent / 'dflash_mse50_20260914/results/table.json')
                    if row['fit'] == 'T1_mse50_n8192_e3_lr0.001' and row['task'] == manifest['task'])
    cohorts = {}
    status = []
    for item in manifest['evaluations']:
        mode, node = item['mode'], item['node']
        path = ROOT / 'results' / node / 'dflash_phase2_20260913/measurements' / (
            f"{manifest['parent']}_selected8k_{mode}_{manifest['task']}_part0.json")
        data = read(path) if path.exists() else None
        complete = bool(data and data.get('complete'))
        status.append(dict(item, complete=complete, saved_prompts=len(data['rows']) if data else 0))
        if not complete:
            continue
        rows = data['rows']
        assert not data['preflight'] and data['cap'] == manifest['output_cap']
        assert len(rows) == 128 and sorted(row['id'] for row in rows) == expected
        assert all(row['seconds'] > 0 for row in rows)
        lengths = [length for row in rows for length in row['emitted_lengths']]
        assert lengths
        cohorts[mode, node] = {
            'mode': mode, 'node': node, 'prompts': len(rows),
            'mean_tps': statistics.mean(len(row['output_ids']) / row['seconds'] for row in rows),
            'request_seconds': sum(row['seconds'] for row in rows),
            'acceptance': statistics.mean(lengths),
            'outputs': {row['id']: row['output_ids'] for row in rows},
        }
    results = []
    for (mode, node), data in cohorts.items():
        control_name = 'hook_control' if mode in ('radial', 'perpendicular', 'hook_control') else 'unmodified'
        control = cohorts.get((control_name, node))
        result = {k: v for k, v in data.items() if k != 'outputs'}
        result['control'] = control_name
        if control:
            result.update(
                tps_ratio=data['mean_tps'] / control['mean_tps'],
                latency_ratio=control['request_seconds'] / data['request_seconds'],
                latency_reduction_pct=100 * (1 - data['request_seconds'] / control['request_seconds']),
                exact_outputs=sum(ids == control['outputs'][key] for key, ids in data['outputs'].items()),
                acceptance_difference=data['acceptance'] - control['acceptance'],
            )
        results.append(result)
    output = ROOT / 'results'
    (output / (stem + '.json')).write_text(json.dumps({'rows': results, 'status': status}, indent=2) + '\n')
    lines = ['# Selected T1 probe measurements', '',
             f'Only complete 128-prompt {args.task.title()} cohorts appear. Ratios compare with the unmodified AUF parent on the same node; radial/perpendicular interventions instead use the matching hook control. Separate timing passes remain a limitation. Acceptance includes the correction/bonus token. Output agreement is checked over the entire cohort, not inferred from small checks.', '',
             '| Intervention | Node | Control | Mean TPS | Summed request seconds | Acceptance | TPS × control | Latency speedup × control | Latency reduction | Exact outputs / 128 |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in results:
        fields = [row['mode'], row['node'], row['control'], f"{row['mean_tps']:.4f}", f"{row['request_seconds']:.2f}", f"{row['acceptance']:.4f}"]
        fields += [f"{row[key]:.4f}" if key in row else 'control pending' for key in ('tps_ratio', 'latency_ratio')]
        fields += [f"{row['latency_reduction_pct']:.2f}%" if 'latency_reduction_pct' in row else 'pending', str(row.get('exact_outputs', 'pending'))]
        lines.append('| ' + ' | '.join(fields) + ' |')
    if not results:
        lines += ['', 'No complete full-cohort probe measurements yet.']
    lines += ['', 'Latency speedup = summed control seconds / summed intervention seconds; below1 means slower. Latency reduction =100 × (1 − intervention seconds / control seconds); negative means increased latency. These are direct comparisons to the AUF parent, not percentages of native-drafter speedup retained. Matrix/activation energy alone does not establish decoding performance.', '',
              '| Intervention | Node | Complete | Saved prompts |', '|---|---|---|---:|']
    lines += ['| ' + ' | '.join(str(row[key]) for key in ('mode', 'node', 'complete', 'saved_prompts')) + ' |' for row in status]
    (output / (stem + '.md')).write_text('\n'.join(lines) + '\n')
    print(f'{len(results)}/{len(status)} complete probe cohorts')

if __name__ == '__main__':
    main()
