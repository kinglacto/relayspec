#!/usr/bin/env python3
"""Compare bounded Spark cohorts (results/<domain>/*_limit*.json) with saved Turing trajectories."""
import glob, json, statistics as st, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
src = open(HERE / 'aggregate.py').read().split('summary = {}')[0]
g = {'__file__': str(HERE / 'aggregate.py')}; sys.argv = ['x', sys.argv[1]]
exec(compile(src, 'aggregate.py', 'exec'), g)
res = Path(sys.argv[1])
for f in sorted(glob.glob(str(res / '*' / '*_limit*.json'))):
    j = json.loads(Path(f).read_text()); c = j['contract']; d = c['domain']
    t = g['turing_outputs'](d)
    key = (c['method'], g['E2_SHA'][d].get(c['checkpoint'] or '', '')[:8] if c['method'] == 'mapped' else '')
    ref, inp = t.get(key), t.get(('inputs', ''))
    rows = j['rows']
    same_in = sum(inp.get(r['id']) == r['input_ids'] for r in rows) if inp else None
    same_out = sum(ref.get(r['id']) == r['output_ids'] for r in rows) if ref else None
    first_div = []
    if ref:
        for r in rows:
            a, b = ref.get(r['id']), r['output_ids']
            if a != b:
                k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                first_div.append((k, len(a), len(b)))
    tps = st.mean(len(r['output_ids']) / r['seconds'] for r in rows)
    acc = [x for r in rows for x in r['acceptance_lengths']]
    print(f"{d:9s} {c['method']:6s} {str(c['checkpoint']):9s} n={len(rows)} tps={tps:7.2f} tau={st.mean(acc):.3f} inputs_equal={same_in} outputs_equal={same_out} divergences(first_idx,len_turing,len_spark)={first_div}")
