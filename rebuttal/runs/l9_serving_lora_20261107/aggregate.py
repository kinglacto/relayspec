#!/usr/bin/env python3
"""L9 results (local, CPU): pre-registered metrics from a node copy. Writes results.json and results.md.

  python3 -B aggregate.py <copy> [<out dir>, default: this package]

Per-cell metrics are computed by the paper's UNCHANGED report.py (paper_exec; one staging folder per arm, because
report.py keys rows by mode label and both drafter-LoRA arms use mode 'body'):
  aggregate_serving_tps = all returned tokens / wall time until the last request finishes (incl. drain),
  mean_request_tps, mean latency / TTFT / TPOT (client side), acceptance = 1 + accepted / drafts.
Pre-registered comparisons (README 2.4): body/mapped, mapped/native, body/native aggregate-TPS ratio per client count;
|ratio - 1| <= 3% is reported as parity. Summary = the c32 ratio (the paper's headline concurrency) and the geometric
mean over the five client counts. Native c1 comes from the paper record (flagged) unless O2 re-measured it; the native
drift (median |L9/paper - 1| over c4..c32) decides O2 (> 5%). Memory, swap, merge and per-step adapter costs come from
the bind receipt and the micro-benchmark. Every cell is reported; nothing is dropped or re-run except after a
documented infrastructure failure.
"""
import json
import math
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_l9 as C  # noqa: E402
import paper_exec  # noqa: E402

PAPER = C.read(HERE / 'data/reference/paper_serving_cells.json')['cells']


def report_rows(files):
    """Run the paper's report.py on a set of measurement files; returns its table rows keyed by concurrency."""
    if not files:
        return {}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp)
        (stage / 'measurements').mkdir()
        (stage / 'results').mkdir()
        for f in files:
            (stage / 'measurements' / f.name).symlink_to(f.resolve())
        for name in C.RESULT_FILES:
            shutil.copyfile(HERE / 'data/paper_results' / name, stage / 'results' / name)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            paper_exec.run_module(C.PEAK / 'report.py', {'R': stage}, after=('R',), name='__main__')
        rows = json.loads((stage / 'results/table.json').read_text())
    return {r['concurrency']: r for r in rows}


def arm_files(copy, arm):
    return sorted(Path(copy).glob(f'runs/l9_main/{arm}_full_c*/measurements/l9_main_full_oracle_*_c*.json'))


def ratio(a, b):
    return a / b if a and b else None


def verdict(r):
    if r is None:
        return 'n/a'
    return 'parity' if abs(r - 1) <= C.TIE else ('numerator faster' if r > 1 else 'denominator faster')


def main():
    copy = Path(sys.argv[1])
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE
    arms = ['mapped', 'body', 'native'] + [a for a in C.OPTIONAL_ARMS if arm_files(copy, a)]
    table = {arm: report_rows(arm_files(copy, arm)) for arm in arms}
    paper = {(c['method'], c['concurrency']): c for c in PAPER}
    native_source = {}
    for c in C.CLIENTS:
        if c not in table['native']:
            p = paper[('native', c)]
            table['native'][c] = dict(p, method='native', source='paper record ' + p['source'])
            native_source[c] = 'paper'
        else:
            native_source[c] = 'L9'
    drift = [abs(table['native'][c]['aggregate_serving_tps'] / paper[('native', c)]['aggregate_serving_tps'] - 1)
             for c in C.CLIENTS if native_source[c] == 'L9']
    rows, cmp = [], {}
    for c in C.CLIENTS:
        row = {'clients': c}
        for arm in arms:
            x = table[arm].get(c)
            row[arm] = None if x is None else {k: x.get(k) for k in ('aggregate_serving_tps', 'mean_request_tps', 'wall_seconds', 'mean_latency_seconds',
                                                                      'mean_ttft_seconds', 'mean_tpot_seconds', 'acceptance')}
        g = lambda arm: (row.get(arm) or {}).get('aggregate_serving_tps')
        row['body_over_mapped'] = ratio(g('body'), g('mapped'))
        row['mapped_over_native'] = ratio(g('mapped'), g('native'))
        row['body_over_native'] = ratio(g('body'), g('native'))
        row['paper_mapped_over_native'] = paper[('mapped', c)]['aggregate_serving_tps'] / paper[('native', c)]['aggregate_serving_tps']
        row['native_source'] = native_source[c]
        rows.append(row)
    for key in ('body_over_mapped', 'mapped_over_native', 'body_over_native'):
        vals = [r[key] for r in rows if r[key]]
        cmp[key] = dict(c32=next((r[key] for r in rows if r['clients'] == 32), None),
                        geomean=math.exp(statistics.mean(math.log(v) for v in vals)) if vals else None,
                        verdict_c32=verdict(next((r[key] for r in rows if r['clients'] == 32), None)),
                        verdicts={r['clients']: verdict(r[key]) for r in rows})
    bind = C.read(copy / 'banks/main/bind_receipt.json') if (copy / 'banks/main/bind_receipt.json').exists() else None
    micro_f = sorted((copy / 'micro/main').glob('micro_[0-9]*.json'))
    micro = C.read(micro_f[-1]) if micro_f else None
    out = dict(rows=rows, comparisons=cmp, native_drift_median=statistics.median(drift) if drift else None,
               o2_triggered=bool(drift) and statistics.median(drift) > C.NATIVE_DRIFT,
               memory_per_target=micro['M1'] if micro else None, swap=micro['M2'] if micro else None,
               merge=micro['M4'] if micro else None, per_step=micro['M5'] if micro else None,
               bind_files=bind['files'] if bind else None, l1_binding=C.read(HERE / 'validation/l1_binding.json') if (HERE / 'validation/l1_binding.json').exists() else None)
    C.write(dest / 'results.json', out)
    md = ['# L9 results (generated by aggregate.py; do not edit)', '',
          '| Clients | native TPS | mapped TPS | body TPS | body/mapped | mapped/native | body/native | tau native/mapped/body | paper mapped/native |',
          '|---:|---:|---:|---:|---:|---:|---:|---|---:|']
    for r in rows:
        f = lambda arm, k='aggregate_serving_tps': ('%.1f' % r[arm][k]) if r.get(arm) and r[arm].get(k) else '-'
        q = lambda v: '%.3f' % v if v else '-'
        md.append(f"| {r['clients']} | {f('native')}{'*' if r['native_source'] == 'paper' else ''} | {f('mapped')} | {f('body')} | "
                  f"{q(r['body_over_mapped'])} | {q(r['mapped_over_native'])} | {q(r['body_over_native'])} | "
                  f"{f('native', 'acceptance')}/{f('mapped', 'acceptance')}/{f('body', 'acceptance')} | {q(r['paper_mapped_over_native'])} |")
    md += ['', '* paper record (native c1 not re-measured unless O2).', '', '```', json.dumps(cmp, indent=1), '```']
    (dest / 'results.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
