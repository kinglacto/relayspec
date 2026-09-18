"""Summarize completed optimized cells, without running inference."""
from pathlib import Path
import json,hashlib,statistics,math
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
def pct(xs,p):
 xs=sorted(xs);k=(len(xs)-1)*p;l=int(k);return xs[l]+(xs[min(l+1,len(xs)-1)]-xs[l])*(k-l)
rows=[];raw={};hashes={}
for pair in ['T1','T2','T3','T4']:
 for task in ['math','gsm','code','chat']:
  for c in ([1,8,16,32] if pair=='T1' else [16]):
   for method in (['ar','mapped'] if pair=='T3' else ['ar','native','mapped']):
    p=ROOT/f'experiments/dflash_phase2_optimized_20260915/artifacts/{pair}/serving/{method}_{task}_c{c}.json'
    if method=='ar' and not p.exists():continue
    d=json.loads(p.read_text());hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert d['complete'] and d['timing_valid'] and d['jit_events']==0 and not d['preflight']
    rr=d['rows'];assert len(rr)==len({x['id'] for x in rr})==128
    assert all(x['cap']==2048 for x in rr)
    assert 'max_num_batched_tokens=32768' in d['before']['scheduler']
    assert all('L40S' in x['device'] for x in d['before']['workers'])
    k=d['counters'];accepted=k.get('num_accepted_tokens',0);steps=k.get('num_drafts',0);tokens=sum(len(x['output_ids']) for x in rr)
    item=dict(pair=pair,task=task,clients=c,method=method,tokens=tokens,seconds=d['elapsed_seconds'],tps=tokens/d['elapsed_seconds'],acceptance=1+accepted/steps if steps else None,accepted=accepted,steps=steps,mean_latency=statistics.mean(x['seconds'] for x in rr),p50=pct([x['seconds'] for x in rr],.5),p95=pct([x['seconds'] for x in rr],.95),ttft=statistics.mean(x['ttft'] for x in rr),tpot=statistics.mean(x['tpot'] for x in rr if x['tpot'] is not None),allocated_gib=sum(x['allocated_bytes'] for x in d['after']['workers'])/2**30,reserved_gib=sum(x['reserved_bytes'] for x in d['after']['workers'])/2**30,cap_stops=sum(x['finish_reason']=='length' for x in rr),versions=d['before']['versions'],fingerprint=d['fingerprint'],survival=[x/steps for x in k['num_accepted_tokens_per_pos']] if steps else [])
    rows.append(item);raw[pair,task,c,method]=d
comparisons=[]
for m in [r for r in rows if r['method']=='mapped']:
 n=next((r for r in rows if (r['pair'],r['task'],r['clients'],r['method'])==(m['pair'],m['task'],m['clients'],'native')),None)
 matched=None
 if n:
  aa={r['id']:r for r in raw[n['pair'],n['task'],n['clients'],'native']['rows']};bb=raw[m['pair'],m['task'],m['clients'],'mapped']['rows'];assert set(aa)=={r['id'] for r in bb};assert all(aa[r['id']]['input_ids']==r['input_ids'] for r in bb)
  matched=sum(aa[r['id']]['output_ids']==r['output_ids'] for r in bb)
 comparisons.append(dict(pair=m['pair'],task=m['task'],clients=m['clients'],native_tps=n['tps'] if n else None,mapped_tps=m['tps'],ratio=m['tps']/n['tps'] if n else None,native_acceptance=n['acceptance'] if n else None,mapped_acceptance=m['acceptance'],exact=matched))
ar_cells=[r for r in rows if r['method']=='ar']
rows=[r for r in rows if r['method']!='ar']
for c in comparisons:
 a=next((r for r in ar_cells if (r['pair'],r['task'],r['clients'])==(c['pair'],c['task'],c['clients'])),None)
 c['ar_tps']=a['tps'] if a else None
 c['map_ar']=c['mapped_tps']/a['tps'] if a else None
 if a:
  m=raw[c['pair'],c['task'],c['clients'],'mapped'];ar=raw[c['pair'],c['task'],c['clients'],'ar'];aa={r['id']:r for r in ar['rows']}
  assert set(aa)=={r['id'] for r in m['rows']}
  assert all(aa[r['id']]['input_ids']==r['input_ids'] for r in m['rows'])
  assert ar['fingerprint']==m['fingerprint'] and ar['before']['versions']==m['before']['versions']
  c['ar_exact']=sum(aa[r['id']]['output_ids']==r['output_ids'] for r in m['rows'])
 else:c['ar_exact']=None
assert len(rows)==52 and len(comparisons)==28
for pair in ['T1','T2','T3','T4']:assert len({r['fingerprint'] for r in rows if r['pair']==pair})==1
out=dict(cells=rows,ar_cells=ar_cells,comparisons=comparisons,source_sha256=hashes)
(R/'data/optimized_serving.json').write_text(json.dumps(out,indent=2)+'\n')
print([(r['pair'],r['task'],r['clients'],round(r['ratio'],3) if r['ratio'] else None,r['exact']) for r in comparisons])
