"""Audit full graph-mode P5 cohorts and report matched serving metrics.

Never treats instrumented diagnostics, cold timings or partial cohorts as results.
Disagreements are retained explicitly and block comparative speedup claims.
"""
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def percentile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (pos - lo) * (values[hi] - values[lo])


def cohort_metrics(d, expected):
    assert d['complete'] and not d['preflight']
    assert d['timing_valid'] and d['jit_during_measurement'] == 0
    assert d['batch_invariant'] and d['compilation_mode'] == 0
    assert d['cudagraph_mode'] == 'FULL' and not d['logprob_instrumentation']
    rows = d['rows']
    assert len(rows) == 512 and len({x['id'] for x in rows}) == 512
    assert {x['id']: x['task'] for x in rows} == expected
    assert all(0 < len(x['output_ids']) <= 2048 and x['seconds'] > 0 for x in rows)
    assert all(0 <= x['ttft'] <= x['seconds'] for x in rows)
    total = sum(len(x['output_ids']) for x in rows)
    aggregate = total / d['elapsed_seconds']
    mean = statistics.mean(len(x['output_ids']) / x['seconds'] for x in rows)
    assert math.isclose(aggregate, d['aggregate_tps'], rel_tol=1e-9)
    assert math.isclose(mean, d['mean_rollout_tps'], rel_tol=1e-9)
    counts = d['acceptance_counters']
    drafts, accepted = counts.get('num_drafts', 0), counts.get('num_accepted_tokens', 0)
    assert drafts >= 0 and accepted >= 0
    snapshots = d['before']['workers'] + d['after']['workers']
    return dict(method=d['method'], clients=d['clients'], requests=512,
                output_tokens=total, elapsed_seconds=d['elapsed_seconds'],
                aggregate_tps=aggregate, mean_request_tps=mean,
                mean_latency_seconds=statistics.mean(x['seconds'] for x in rows),
                p50_latency_seconds=percentile([x['seconds'] for x in rows], .5),
                p95_latency_seconds=percentile([x['seconds'] for x in rows], .95),
                p50_ttft_seconds=percentile([x['ttft'] for x in rows], .5),
                p95_ttft_seconds=percentile([x['ttft'] for x in rows], .95),
                acceptance=1 + accepted / drafts if drafts else None,
                verification_steps=drafts, accepted_draft_tokens=accepted,
                max_observed_allocated_gib=max(x['allocated_bytes'] for x in snapshots) / 2**30,
                max_observed_reserved_gib=max(x['reserved_bytes'] for x in snapshots) / 2**30,
                devices=sorted({x['device'] for x in snapshots}))


def main():
    expected = {}
    for task in ('math', 'gsm', 'code', 'chat'):
        for row in read(ROOT.parent / 'dflash_phase2_20260913/data/workloads/qwen' / f'{task}_confirmation.json'):
            assert row['id'] not in expected
            expected[row['id']] = task
    assert len(expected) == 512
    manifest = read(ROOT / 'graph_benchmark_manifest.json')
    datasets, results, status, differences = {}, [], [], []
    for cell in manifest['cells']:
        folder = ROOT / 'results' / cell['node'] / 'dflash_mse100_20260914'
        name = f"{cell['method']}_c{cell['clients']}.json"
        p = folder / 'graph_serving_measurements' / name
        state = {'method': cell['method'], 'clients': cell['clients'], 'node': cell['node']}
        if not p.exists():
            state['status'] = 'cold timing: not accepted' if (folder / 'cold_graph_serving' / name).exists() else 'pending'
            status.append(state)
            continue
        d = read(p)
        if not d.get('complete'):
            status.append({**state, 'status': 'incomplete'})
            continue
        row = cohort_metrics(d, expected)
        row.update(node=cell['node'], source=str(p.relative_to(ROOT)),
                   source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        datasets[cell['method'], cell['clients']] = d
        results.append(row)
        status.append({**state, 'status': 'complete; matched-output audit below'})
    bykey = {(r['method'], r['clients']): r for r in results}
    for row in results:
        key = row['method'], row['clients']
        current = {x['id']: x['output_ids'] for x in datasets[key]['rows']}
        for reference in ('ar', 'native'):
            baseline = datasets.get((reference, row['clients']))
            if baseline is None:
                continue
            assert baseline['contract_sha256'] == datasets[key]['contract_sha256']
            ref = {x['id']: x['output_ids'] for x in baseline['rows']}
            exact = sum(current[i] == ref[i] for i in current)
            row[f'exact_vs_{reference}'] = exact
            for identifier in current:
                a, b = ref[identifier], current[identifier]
                if a == b:
                    continue
                first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                differences.append(dict(method=key[0], clients=key[1], reference=reference,
                                        id=identifier, first_mismatch=first, reference_length=len(a),
                                        output_length=len(b), reference_token=a[first] if first < len(a) else None,
                                        output_token=b[first] if first < len(b) else None))
            if exact == 512:
                base = bykey[reference, row['clients']]
                row[f'aggregate_speedup_vs_{reference}'] = row['aggregate_tps'] / base['aggregate_tps']
        row['comparative_status'] = ('matched AR outputs' if row.get('exact_vs_ar') == 512 else
                                     'AR baseline pending' if 'exact_vs_ar' not in row else
                                     'output disagreement: comparative claims withheld')
    cross_concurrency = []
    for method in ('ar', 'native', 'mapped', 'eagle3'):
        available = sorted(c for m, c in datasets if m == method)
        if len(available) < 2:
            continue
        first = available[0]
        reference = {x['id']: x['output_ids'] for x in datasets[method, first]['rows']}
        for clients in available[1:]:
            current = {x['id']: x['output_ids'] for x in datasets[method, clients]['rows']}
            differing_ids = [i for i in reference if reference[i] != current[i]]
            cross_concurrency.append(dict(method=method, reference_clients=first, clients=clients,
                                          exact=512-len(differing_ids), total=512, differing_ids=differing_ids))
    out = ROOT / 'results'
    result = dict(rows=results, status=status, disagreements=differences, cross_concurrency=cross_concurrency,
                  full_scope_complete=len(results) == 20 and not differences and all(x['exact']==512 for x in cross_concurrency),
                  matched_ar_cohorts=sum('exact_vs_ar' in r for r in results),
                  matched_native_cohorts=sum('exact_vs_native' in r for r in results),
                  metric_notes='Speedups use aggregate tokens/sec at matched concurrency. Mean per-request TPS is separate. Acceptance=1+accepted draft tokens/num_drafts. Memory is maximum of before/after snapshots, not a measured peak. Separate timing passes, one sample per cell; no confidence intervals. Any output disagreement requires review before a comparative claim.')
    (out / 'serving.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# T1 graph-mode serving', '', result['metric_notes'], '',
             'BF16 vLLM FLASH_ATTN, upstream batch invariance, compilation disabled, full CUDA graphs. Fixed512-request mixture,128 per task; greedy,2,048-token cap. No instrumented diagnostic timings appear here.', '',
             '| Method | Clients | Aggregate tok/s | × AR | × native | Mean request tok/s | Acceptance | Latency p50 / p95 (s) | TTFT p50 / p95 (s) | Exact / AR |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in sorted(results, key=lambda x: (x['clients'], x['method'])):
        fmt = lambda key: f'{r[key]:.4f}' if r.get(key) is not None else 'pending'
        lines.append('| ' + ' | '.join([r['method'], str(r['clients']), fmt('aggregate_tps'),
            fmt('aggregate_speedup_vs_ar'), fmt('aggregate_speedup_vs_native'), fmt('mean_request_tps'),
            fmt('acceptance'), f"{r['p50_latency_seconds']:.3f} / {r['p95_latency_seconds']:.3f}",
            f"{r['p50_ttft_seconds']:.3f} / {r['p95_ttft_seconds']:.3f}", str(r.get('exact_vs_ar', 'pending'))]) + ' |')
    lines += ['', '| Method | Reference concurrency | Compared concurrency | Exact outputs /512 |',
              '|---|---:|---:|---:|']
    for x in cross_concurrency:
        lines.append(f"| {x['method']} | {x['reference_clients']} | {x['clients']} | {x['exact']} |")
    lines += ['', 'Cross-concurrency checks compare the same method. They do not replace the matched AR checks.', '']
    lines += ['', f"{len(results)}/20 full timing cohorts complete. Matched AR comparisons available: {result['matched_ar_cohorts']}/20; matched native: {result['matched_native_cohorts']}/20. Observed pairwise disagreements: {len(differences)}. Missing comparisons are pending, not verified.", '',
              '| Method | Clients | Node | State |', '|---|---:|---|---|']
    lines += ['| ' + ' | '.join(str(s[k]) for k in ('method', 'clients', 'node', 'status')) + ' |' for s in status]
    (out / 'serving.md').write_text('\n'.join(lines) + '\n')
    print(f'{len(results)}/20 complete serving cohorts; {len(differences)} disagreements')


if __name__ == '__main__':
    main()
