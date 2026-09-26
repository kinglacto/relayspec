"""Audit downloaded bounded timing outputs; never issue full-job release."""
import math
from common import *

def scope(c):
    case=c['case']
    if case.get('pair'):return case['pair']
    path=case['eval']
    domain=Path(path).name.removesuffix('_eval.json')
    return ('8b_' if 'qwen8b_data' in path else '4b_')+domain

def main():
    paths=sorted((HERE/'validation/timing_outputs').glob('*/part*.json'));records={};comparisons=[]
    for path in paths:
        d=read(path);c=d['contract'];rows=d['rows']
        assert d['complete'] and d['preflight'] and c['timing_smoke']
        assert len(rows)==4 and len({r['id'] for r in rows})==4
        assert [r['cap'] for r in rows]==[1,16,32,64]
        assert 'L40S' in d['gpu_name']
        for r in rows:
            assert math.isfinite(r['seconds']) and r['seconds']>0
            assert 0<len(r['output_ids'])<=r['cap'] and r['input_ids']
            assert r['finish_reason'] in ['stop','length']
            if r['finish_reason']=='length':assert len(r['output_ids'])==r['cap']
            assert r['timing_usable'] and not r['trace_instrumented']
            assert all(x>=0 for x in r['acceptance_lengths'])
        key=(scope(c),c['method'],c['temperature'],c['timing_pass'])
        assert key not in records,'Duplicate timing result contract'
        records[key]=d
    expected={(s,m,t,1) for s in ['4b_math','4b_kicad','4b_nanocoder','8b_math','8b_codealpaca','T1','T2'] for m in ['native','mapped'] for t in [0,1]}
    expected.add(('4b_math','native',0,2))
    for s in ['4b_math','4b_kicad','4b_nanocoder','8b_math','8b_codealpaca','T1','T2']:
        n=records.get((s,'native',0,1));m=records.get((s,'mapped',0,1))
        if n and m:
            pairs=zip(n['rows'],m['rows']);disagreements=[]
            for a,b in pairs:
                assert a['id']==b['id'] and a['input_ids']==b['input_ids']
                if a['output_ids']!=b['output_ids']:disagreements.append(a['id'])
            comparisons.append(dict(scope=s,greedy_disagreement_ids=disagreements))
    repeat_equal=None
    if ('4b_math','native',0,2) in records:
        a=records[('4b_math','native',0,1)];b=records[('4b_math','native',0,2)]
        assert a['key']!=b['key'],'Pass 2 must not resume pass 1'
        repeat_equal=[r['output_ids'] for r in a['rows']]==[r['output_ids'] for r in b['rows']]
    out=dict(complete=set(records)==expected,checked=len(records),expected=len(expected),
        missing=[list(k) for k in sorted(expected-set(records))],comparisons=comparisons,
        repeated_native_keys_distinct=repeat_equal is not None,repeated_native_tokens_equal=repeat_equal,
        full_release=False,manual_review_pending=True,
        qualification='Four bounded prompts per path; not 128-prompt paper results. Sampled native/mapped paths need not share trajectories; distributional sampler checks are separate.')
    write(HERE/'validation/timing_output_audit.json',out);print(json.dumps(out,indent=2))

if __name__=='__main__':main()
