#!/usr/bin/env python3
"""Three timing passes of the original seed-42 EAGLE-3 input-map fits (CPU only).
Pass 0 = saved phase1_eagle_auf_20260916/measurements (math/nanocoder on node07, KiCad on node09);
passes 1-2 = full_raw/pass{1,2} fetched from node scratch (math/nanocoder node08, KiCad node09).
Throughput = mean per-request tokens/s; tau = pooled accepted tokens / verification steps (upstream counter),
exactly as the saved EAGLE-3 table. Also reports output identity with pass 0 and the export hash."""
import json, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
P0 = HERE.parents[0] / 'phase1_eagle_auf_20260916/measurements'
W = {'math': 2, 'nanocoder': 2, 'kicad': 4}
NODE = {0: {'math': 'node07', 'nanocoder': 'node07', 'kicad': 'node09'}, 1: {'math': 'node08', 'nanocoder': 'node08', 'kicad': 'node09'}}
NODE[2] = NODE[1]


def load(base, d):
    parts = [json.loads((base / f'{d}_eagle_part{w}.json').read_text()) for w in range(W[d])]
    assert all(p['complete'] and not p['preflight'] for p in parts) and len({p['export_sha256'] for p in parts}) == 1
    rows = [r for p in parts for r in p['rows']]
    assert len(rows) == 128
    return parts[0]['export_sha256'], {r['group_id']: r for r in rows}


out = {}
for d in W:
    passes = [load(P0, d)] + [load(HERE / f'full_raw/pass{p}', d) for p in (1, 2)]
    sha0, r0 = passes[0]
    per = []
    for k, (sha, r) in enumerate(passes):
        assert sha == sha0 and set(r) == set(r0)
        per.append(dict(timing_pass=k, node=NODE[k][d], request_tps=st.mean(x['tokens_per_second'] for x in r.values()),
                        tau=sum(x['accepted_new_tokens_upstream'] for x in r.values()) / sum(x['verification_steps'] for x in r.values()),
                        outputs_equal_pass0=sum(r0[g]['output_ids'] == r[g]['output_ids'] for g in r)))
    t = [x['request_tps'] for x in per]
    out[d] = dict(export_sha256=sha0, passes=per, request_tps_mean=st.mean(t), request_tps_sd=st.stdev(t), tau_mean=st.mean(x['tau'] for x in per))
(HERE / 'summary.json').write_text(json.dumps(out, indent=1) + '\n')
for d, o in out.items():
    print(d, [round(x['request_tps'], 2) for x in o['passes']], 'mean %.2f sd %.2f' % (o['request_tps_mean'], o['request_tps_sd']), 'tau', [round(x['tau'], 3) for x in o['passes']], 'same', [x['outputs_equal_pass0'] for x in o['passes']])
