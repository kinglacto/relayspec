#!/usr/bin/env python3
"""Aggregate DGX Spark cohorts and compare trajectories with the Turing L40S runs.

Usage: aggregate.py <results_dir>  (a local copy of the Spark results/ tree)
Writes summary.json next to this script. Same conventions as the paper: request TPS is
the mean over prompts of output tokens / synchronized seconds; acceptance pools all
verification steps; passes are averaged within a checkpoint, then checkpoints weighted
equally; ratios use the three-pass unadapted (native) mean as denominator.
"""
import glob, json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
res = Path(sys.argv[1])
TURING = {'math': 'model_staging/qwen3_4b_math_lora_20260906/math_grpo', 'kicad': 'experiments/dflash_kicad_mechanism_20260908/adapter',
          'nanocoder': 'experiments/dflash_nanocoder_20260909/adapter'}
E2_SHA = {'math': {'subset43': '00f86fd0', 'subset44': '9a7477ef'}, 'kicad': {'subset43': '93e138d1', 'subset44': '785291b1'},
          'nanocoder': {'subset43': '56e5f64f', 'subset44': '2b7bc11a'}}


def metrics(rows):
    tps = st.mean(len(r['output_ids']) / r['seconds'] for r in rows)
    pooled = sum(len(r['output_ids']) for r in rows) / sum(r['seconds'] for r in rows)
    acc = [x for r in rows for x in r['acceptance_lengths']]
    return dict(request_tps=tps, pooled_tps=pooled, acceptance=st.mean(acc) if acc else None,
                tokens=sum(len(r['output_ids']) for r in rows), cap_hits=sum(r['finish_reason'] == 'length' for r in rows))


def turing_outputs(domain):
    """Greedy Turing output_ids by (method, checkpoint sha prefix) from the saved E2 evaluations."""
    out = {}
    for h in glob.glob(str(REPO / 'experiments/paper_expansion_20260919/evaluations/*/part0.json')):
        j = json.loads(Path(h).read_text()); c = j['contract']
        if j.get('preflight') or c['temperature'] != 0 or (c['case'].get('adapter') or '') != TURING[domain] or len(j['rows']) != 128:
            continue
        key = (c['method'], (c.get('checkpoint_sha') or '')[:8])
        out.setdefault(key, {r['id']: r['output_ids'] for r in j['rows']})
        out.setdefault(('inputs', ''), {r['id']: r['input_ids'] for r in j['rows']})
    return out


summary = {}
for d in ['math', 'nanocoder', 'kicad']:
    files = sorted(glob.glob(str(res / d / '*.json')))
    cohorts = {}
    for f in files:
        j = json.loads(Path(f).read_text())
        if not j.get('complete') or j['contract']['limit'] != 128:
            continue
        c = j['contract']; cohorts[(c['method'], c['checkpoint'], c['timing_pass'])] = j
    if not cohorts:
        continue
    t_out = turing_outputs(d)
    per = {}
    for (m, ck, p), j in cohorts.items():
        met = metrics(j['rows'])
        ref = t_out.get((m, E2_SHA[d].get(ck, '')[:8] if m == 'mapped' else ''))
        if ref:
            met['turing_exact'] = sum(ref.get(r['id']) == r['output_ids'] for r in j['rows'])
        inp = t_out.get(('inputs', ''))
        if inp:
            met['turing_inputs_equal'] = sum(inp.get(r['id']) == r.get('input_ids') for r in j['rows'])
        per.setdefault((m, ck), []).append(dict(pass_=p, **met))
    D = {}
    nat = per.get(('native', None), [])
    ar = per.get(('ar', None), [])
    if nat:
        D['native'] = dict(passes=len(nat), request_tps=st.mean(x['request_tps'] for x in nat),
                           sd=st.stdev([x['request_tps'] for x in nat]) if len(nat) > 1 else None,
                           acceptance=st.mean(x['acceptance'] for x in nat))
    if ar:
        D['ar'] = dict(passes=len(ar), request_tps=st.mean(x['request_tps'] for x in ar))
    cks = {}
    for ck in ['original', 'subset43', 'subset44']:
        v = per.get(('mapped', ck), [])
        if v:
            cks[ck] = dict(passes=len(v), request_tps=st.mean(x['request_tps'] for x in v),
                           timing_sd=st.stdev([x['request_tps'] for x in v]) if len(v) > 1 else None,
                           acceptance=st.mean(x['acceptance'] for x in v),
                           turing_exact=[x.get('turing_exact') for x in v])
    D['checkpoints'] = cks
    # GSM8K: three passes per arm; NanoCoder/KiCad: one pass per arm (reduced schedule, run_rest.sh).
    if nat and len(cks) == 3 and len({x['passes'] for x in cks.values()} | {len(nat)}) == 1:
        ratios = [x['request_tps'] / D['native']['request_tps'] for x in cks.values()]
        D['relayspec'] = dict(request_tps=st.mean(x['request_tps'] for x in cks.values()), ratio=st.mean(ratios), ratio_sd=st.stdev(ratios),
                              acceptance=st.mean(x['acceptance'] for x in cks.values()))
        if ar:
            D['relayspec']['x_ar'] = D['relayspec']['request_tps'] / D['ar']['request_tps']
            D['native']['x_ar'] = D['native']['request_tps'] / D['ar']['request_tps']
    D['per_pass'] = {f'{m}:{ck}': v for (m, ck), v in per.items()}
    summary[d] = D
(HERE / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
for d, D in summary.items():
    r = D.get('relayspec')
    print(d, 'native', round(D.get('native', {}).get('request_tps', 0), 2), 'AR', round(D.get('ar', {}).get('request_tps', 0), 2),
          'relayspec' if r else 'incomplete', {k: round(v, 3) for k, v in (r or {}).items()})
