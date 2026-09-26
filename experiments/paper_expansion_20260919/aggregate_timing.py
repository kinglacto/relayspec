"""Three-pass shared-native summaries; repeats are not independent training seeds."""
import argparse,statistics
from common import *
from aggregate import collect,metrics

def load_pass(path):
    path=resolve(path)
    if path.is_dir():
        c,rows,m=collect(path)
        devices={read(p).get('gpu_name') for p in path.glob('part*.json')}
        assert len(devices)==1 and None not in devices,'Measured GPU identity required'
        c=dict(c,device_name=devices.pop())
        return c,rows,m
    d=read(path)
    assert d.get('type')=='audited_historical_timing_import'
    assert d.get('manual_audit') and d.get('passed') and d.get('provenance_evidence')
    assert d['source_sha256'] and all(sha(resolve(p))==h for p,h in d['source_sha256'].items())
    rows=d['rows'];assert len(rows)==128 and len({r['id'] for r in rows})==128
    assert all(r.get('input_ids') and r['cap']==2048 for r in rows)
    assert d['contract']['timing_pass']==0
    # This import must preserve the recorded historical contract. A manual
    # declaration cannot silently change unknown historical sampling settings.
    for key in ['eval_sha','seed','sampling_seed_policy','precision','attention','engine','versions','artifact_sha256','device_name','timer_contract']:
        assert d['contract'].get(key) is not None,(path,key)
    return d['contract'],rows,metrics(rows)

def assert_matched(a,b,rows_a,rows_b):
    for field in ['eval_sha','cap','temperature','seed','top_p','top_k','precision','attention','engine','versions','device_name','timer_contract']:
        assert a[field]==b[field],field
    if a['temperature']>0:assert a['sampling_seed_policy']==b['sampling_seed_policy']
    for role in ['target','adapter','tokenizer']:
        assert a['case'].get(role)==b['case'].get(role),role
    def assets(c):
        roots=[str(resolve(c['case'][k])).rstrip('/')+'/' for k in ['target','adapter','tokenizer'] if c['case'].get(k)]
        return {str(resolve(k)):v for k,v in c['artifact_sha256'].items() if any(str(resolve(k)).startswith(p) for p in roots)}
    assert assets(a) and assets(a)==assets(b),'target/tokenizer asset provenance'
    assert {r['id']:r['input_ids'] for r in rows_a}=={r['id']:r['input_ids'] for r in rows_b}

def summarize_passes(passes):
    assert len(passes)==3 and {c['timing_pass'] for c,_,_ in passes}=={0,1,2}
    first,rows,_=passes[0]
    for c,r,_ in passes:
        assert_matched(first,c,rows,r)
        assert c['method']==first['method'] and c.get('checkpoint_sha')==first.get('checkpoint_sha')
        assert c['case'].get('draft')==first['case'].get('draft'),'Same drafter required across timing repeats'
        assert {str(resolve(k)):v for k,v in c['artifact_sha256'].items()}=={str(resolve(k)):v for k,v in first['artifact_sha256'].items()},'All repeated-run assets must match'
    tps=[m['mean_request_tps'] for _,_,m in passes]
    return dict(mean_request_tps=statistics.mean(tps),timing_sd_request_tps=statistics.stdev(tps),
                passes=[m for _,_,m in passes],n_timing_passes=3)

def compare_summaries(mapped,native):
    denominator=native['mean_request_tps'];assert denominator>0
    ratios=[p['mean_request_tps']/denominator for p in mapped['passes']]
    return dict(speedup_vs_shared_native=mapped['mean_request_tps']/denominator,
                timing_sd_ratio_conditional_on_native_mean=statistics.stdev(ratios),
                qualification='Mapped timing SD uses a shared native denominator; it does not include native uncertainty. Report native timing SD separately. Training-subset variability is separate.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--native',nargs=3,required=True)
    p.add_argument('--mapped',nargs=3,action='append',default=[]);p.add_argument('--output',required=True);a=p.parse_args()
    native_passes=[load_pass(p) for p in a.native];assert all(c['method']=='native' for c,_,_ in native_passes)
    native=summarize_passes(native_passes);result=dict(native=native,mapped=[],native_sources=a.native)
    for paths in a.mapped:
        passes=[load_pass(p) for p in paths];assert all(c['method']=='mapped' for c,_,_ in passes)
        for c,r,_ in passes:assert_matched(native_passes[0][0],c,native_passes[0][1],r)
        summary=summarize_passes(passes);result['mapped'].append(dict(sources=paths,**summary,**compare_summaries(summary,native)))
    write(a.output,result)

if __name__=='__main__':main()
