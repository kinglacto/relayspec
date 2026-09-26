"""Report all requested metrics; comparisons require matched evaluation contracts."""
import argparse,statistics
from common import *

def tokenizer_metrics(rows):
    """Aggregate only measured CPU tokenizer calls, never total bridge overhead."""
    assert rows and all('tokenizer_cpu' in r for r in rows)
    by_call={};request_totals=[]
    for row in rows:
        measure=row['tokenizer_cpu'];request_totals.append(sum(measure['seconds'].values()))
        for name,seconds in measure['seconds'].items():
            count=measure['calls'][name];assert seconds>=0 and count>0
            item=by_call.setdefault(name,dict(seconds=0.,calls=0))
            item['seconds']+=seconds;item['calls']+=count
    for item in by_call.values():item['mean_ms_per_call']=1000*item['seconds']/item['calls']
    tokens=sum(len(r['output_ids']) for r in rows);total=sum(request_totals)
    return dict(scope='CPU tokenizer calls only; excludes GPU synchronization, copies and bridge kernels',
                total_seconds=total,mean_ms_per_request=1000*total/len(rows),
                ms_per_output_token=1000*total/tokens if tokens else None,
                fraction_of_instrumented_request_time=total/sum(r['seconds'] for r in rows),
                by_call=by_call,
                warning='Instrumented attribution is not a causal or exclusive total bridge latency estimate')

def metrics(rows):
    assert rows and all(r['seconds']>0 for r in rows)
    seconds=sum(r['seconds'] for r in rows);tokens=sum(len(r['output_ids']) for r in rows)
    accepts=[v for r in rows for v in r.get('acceptance_lengths',[])]
    result=dict(prompts=len(rows),mean_request_tps=statistics.mean(len(r['output_ids'])/r['seconds'] for r in rows),
                pooled_tps=tokens/seconds,request_seconds=seconds,output_tokens=tokens,
                mean_output_tokens=tokens/len(rows),mean_latency_seconds=seconds/len(rows),
                average_acceptance=sum(accepts)/len(accepts) if accepts else None,
                verification_steps=len(accepts),cap_hits=sum(r['finish_reason']=='length' for r in rows),
                cap_hit_fraction=sum(r['finish_reason']=='length' for r in rows)/len(rows),
                eos_count=sum(r['finish_reason']=='stop' for r in rows))
    if any('tokenizer_cpu' in r for r in rows):result['tokenizer_cpu']=tokenizer_metrics(rows)
    return result

def vllm_metrics(rows,windows,method):
    """Use vLLM accepted-proposal counters; do not infer them from output lengths."""
    m=metrics(rows);covered=[rid for w in windows for rid in w['prompt_ids']]
    assert len(covered)==len(set(covered))==len(rows)
    assert set(covered)=={r['id'] for r in rows},'Counter windows must cover every measured request once'
    steps=accepted=0
    for w in windows:
        delta={k:w['after'].get(k,0)-w['before'].get(k,0) for k in ['num_drafts','num_accepted_tokens']}
        assert min(delta.values())>=0,'Counters reset within a measurement window'
        steps+=delta['num_drafts'];accepted+=delta['num_accepted_tokens']
    if method=='ar':assert steps==accepted==0
    else:assert steps>0
    m.update(verification_steps=steps,accepted_draft_tokens=accepted,
             average_acceptance=1+accepted/steps if steps else None,
             acceptance_convention='vLLM: 1 + accepted draft tokens / verification steps; may count proposals beyond the final output boundary')
    if all(r.get('ttft') is not None for r in rows):m['mean_ttft_seconds']=statistics.mean(r['ttft'] for r in rows)
    return m

def collect(folder):
    if Path(folder).is_file():
        d=read(folder);assert d['complete'] and d['timing_valid'] and d['jit_events']==0
        raw=d['contract'];rows=d['rows'];assert len(rows)==128 and len({r['id'] for r in rows})==128
        assert {r['cap'] for r in rows}=={raw['output_cap']},'Bounded probes cannot become full evaluation rows'
        kw=raw['engine_args'];runtime={k:v for k,v in kw.items() if k!='speculative_config'}
        target=kw['model'];adapter=(raw.get('lora') or {}).get('path')
        prefix=[str(target).rstrip('/')+'/']+([str(adapter).rstrip('/')+'/'] if adapter else [])
        c=dict(eval_sha=digest(raw['requests']),cap=raw['output_cap'],temperature=raw['temperature'],seed=kw['seed'],
            top_p=1,top_k=0,precision=kw['dtype'],attention=kw['attention_config'],engine='vllm',
            case=dict(target=target,adapter=adapter),runtime=runtime,
            target_artifacts={k:v for k,v in raw['artifact_sha256'].items() if any(k.startswith(p) for p in prefix)})
        return c,rows,vllm_metrics(rows,d['counter_windows'],raw['cell']['method'])
    paths=sorted(Path(folder).glob('part*.json'));assert paths
    data=[read(p) for p in paths];assert all(d['complete'] for d in data)
    assert len({d['key'] for d in data})==1
    assert len(paths)==data[0]['workers']
    rows=[r for d in data for r in d['rows']]
    assert len(rows)==128 and len({r['id'] for r in rows})==128
    assert all(r.get('timing_usable',True) for r in rows),'Detailed traces are not headline timings'
    return data[0]['contract'],rows,metrics(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mapped',required=True);p.add_argument('--native');p.add_argument('--ar');p.add_argument('--output',required=True);a=p.parse_args()
    c,rows,m=collect(a.mapped);result=dict(contract=c,mapped=m)
    for label in ['native','ar']:
        if not getattr(a,label):continue
        cc,rr,mm=collect(getattr(a,label))
        for field in ['eval_sha','cap','temperature','seed','top_p','top_k','precision','attention','engine']:
            assert c[field]==cc[field],(label,field)
        if c['engine']=='vllm':
            for field in ['runtime','target_artifacts']:assert c[field]==cc[field],(label,field)
        else:
            assert c['versions']==cc['versions'],(label,'runtime versions')
            def target_assets(contract):
                roots=[str(resolve(contract['case'][role])).rstrip('/')+'/'
                       for role in ['target','adapter','tokenizer'] if contract['case'].get(role)]
                return {str(resolve(k)):v for k,v in contract['artifact_sha256'].items()
                        if any(str(resolve(k)).startswith(root) for root in roots)}
            assert target_assets(c)==target_assets(cc),(label,'target/tokenizer assets')
        assert c['case']['target']==cc['case']['target'] and c['case'].get('adapter')==cc['case'].get('adapter')
        assert {r['id']:r['input_ids'] for r in rows}=={r['id']:r['input_ids'] for r in rr}
        result[label]=mm;result['tps_ratio_vs_'+label]=m['mean_request_tps']/mm['mean_request_tps']
        result['latency_reduction_vs_'+label]=1-m['request_seconds']/mm['request_seconds']
    write(a.output,result)

if __name__=='__main__':main()
