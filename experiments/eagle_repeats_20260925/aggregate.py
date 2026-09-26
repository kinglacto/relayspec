#!/usr/bin/env python3
"""Merge shards and report EAGLE repeat-fit metrics with the definitions of eagle_auf_results.md.

Per pass: mean TPS = mean of per-request returned-tokens/second; pooled TPS = sum returned tokens /
sum request seconds; acceptance = sum upstream emitted counter / sum verification steps.
Speedups divide mean TPS by the matched control's mean TPS. Saved single-pass controls are reused:
native EAGLE-3 and EAGLE-runtime AR under dflash_ready_20260913/measurements, and the seed-42 fit
under phase1_eagle_auf_20260916/measurements. Per fit we report the three-pass mean and the
pass-to-pass sample SD (timing dispersion only, not a confidence interval).

Usage: python aggregate.py --results DIR [--self-test]
  DIR mirrors fit/subset<seed>/pass<P>/measurements/<d>_eagle_part<w>.json (copied back read-only).
"""
import argparse, json, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOMAINS = ('math', 'nanocoder', 'kicad')
SHARDS = dict(math=2, nanocoder=2, kicad=4)
CAP = dict(math=2048, nanocoder=2048, kicad=8192)


def read(p):
    return json.loads(Path(p).read_text())


def eval_ids(d):
    return [r['group_id'] for r in read(ROOT / f'experiments/dflash_auf32_20260912/setup/{d}_eval.json')]


def metrics(rows):
    tokens = [len(r['output_ids']) for r in rows]
    secs = [r['seconds'] for r in rows]
    return dict(requests=len(rows), mean_tps=statistics.fmean(t / s for t, s in zip(tokens, secs)),
                pooled_tps=sum(tokens) / sum(secs), acceptance=sum(r['accepted_new_tokens_upstream'] for r in rows) /
                sum(r['verification_steps'] for r in rows), returned_tokens=sum(tokens), summed_seconds=sum(secs))


def merged(d, parts):
    ids = eval_ids(d); rows = {}; meta = None
    for p in parts:
        x = read(p); assert x['complete'] and not x['preflight'] and x['cap'] == CAP[d] and x['kind'] == 'eagle'
        if meta is None: meta = x
        assert x['export_sha256'] == meta['export_sha256'], 'shards evaluated different exports'
        for r in x['rows']:
            assert r['group_id'] not in rows; rows[r['group_id']] = r
    assert set(rows) == set(ids) and len(rows) == 128, (d, len(rows))
    return [rows[i] for i in ids], meta['export_sha256']


def control(d, name):
    x = read(ROOT / f'experiments/dflash_ready_20260913/measurements/qwen4b_{d}_{name}_full_part0.json')
    assert x['complete'] and x['cap'] == CAP[d] and x['temperature'] == 0
    rows = {r['group_id']: r for r in x['rows']}; assert set(rows) == set(eval_ids(d))
    return metrics([rows[i] for i in eval_ids(d)])


def seed42(d):
    x = read(ROOT / f'experiments/phase1_eagle_auf_20260916/measurements/{d}_eagle.json')
    rows = {r['group_id']: r for r in x['rows']}; assert set(rows) == set(eval_ids(d))
    return metrics([rows[i] for i in eval_ids(d)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--results'); ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--output', default=str(HERE / 'summary.json')); a = ap.parse_args()
    out = {}
    for d in DOMAINS:
        native, ar, s42 = control(d, 'eagle3'), control(d, 'eagle_ar'), seed42(d)
        entry = dict(native=native, ar=ar, seed42=dict(s42, vs_native=s42['mean_tps'] / native['mean_tps'],
                     vs_ar=s42['mean_tps'] / ar['mean_tps'], passes=1), fits={})
        if a.self_test:
            print(d, 'seed42 mean %.2f pooled %.2f acc %.4f vs-native %.4fx; native %.2f AR %.2f' % (
                s42['mean_tps'], s42['pooled_tps'], s42['acceptance'], entry['seed42']['vs_native'], native['mean_tps'], ar['mean_tps']))
        if a.results:
            for s in (43, 44):
                passes = []
                for p in range(3):
                    parts = [Path(a.results) / f'subset{s}/pass{p}/measurements/{d}_eagle_part{w}.json' for w in range(SHARDS[d])]
                    if not all(x.exists() for x in parts):
                        continue
                    rows, export = merged(d, parts)
                    passes.append(dict(metrics(rows), timing_pass=p, export_sha256=export))
                if not passes:
                    continue
                assert len({x['export_sha256'] for x in passes}) == 1
                agg = {k: statistics.fmean(x[k] for x in passes) for k in ('mean_tps', 'pooled_tps', 'acceptance')}
                sd = {k + '_sd': (statistics.stdev(x[k] for x in passes) if len(passes) > 1 else None) for k in ('mean_tps', 'pooled_tps')}
                fit = read(Path(a.results) / f'subset{s}/runs/{d}/summary.json') if (Path(a.results) / f'subset{s}/runs/{d}/summary.json').exists() else {}
                entry['fits'][f'subset{s}'] = dict(passes=passes, n_passes=len(passes), **agg, **sd,
                    vs_native=agg['mean_tps'] / native['mean_tps'], vs_ar=agg['mean_tps'] / ar['mean_tps'],
                    fit_seconds=fit.get('training_seconds'), fit_gpu_hours=(2 * fit['training_seconds'] / 3600) if fit else None)
        out[d] = entry
    if a.results:
        Path(a.output).write_text(json.dumps(out, indent=2) + '\n'); print('wrote', a.output)


if __name__ == '__main__':
    main()
