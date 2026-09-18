"""Aggregate only complete, exactly matching final standalone measurements."""
from pathlib import Path
import json,hashlib,csv
import numpy as np
R=Path(__file__).resolve().parent
data={v:json.loads((R/f'measurements/full_{v}/{s}.json').read_text()) for v,s in [('ar','ar'),('native','native'),('fusion_r56','mapped')]}
assert all(x['complete'] and len(x['rows'])==128 for x in data.values())
ar=data['ar']['rows'];result={};bad=[]
for name,obj in data.items():
 rows=obj['rows']
 for a,b in zip(ar,rows):
  if (a['group_id'],a['output_ids'],a['finish_reason'])!=(b['group_id'],b['output_ids'],b['finish_reason']):bad.append({'variant':name,'group_id':b['group_id']})
 sec=sum(x['seconds'] for x in rows);tokens=sum(len(x['output_ids']) for x in rows)
 A=sum(x.get('accepted_draft_tokens',0) for x in rows);V=sum(x.get('verification_iterations',0) for x in rows);P=sum(x.get('proposed_draft_tokens',0) for x in rows)
 result[name]={'seconds':sec,'tokens':tokens,'tokens_per_second':tokens/sec,'accepted_draft_tokens':A,'verification_iterations':V,'proposed_draft_tokens':P,'accepted_per_iteration':A/V if V else None,'acceptance_length_including_bonus':1+A/V if V else None,'acceptance_rate':A/P if P else None,'cap_count':sum(x['finish_reason']=='length' for x in rows),'setup_and_warmup_seconds':obj['setup_and_warmup_seconds']}
(R/'results').mkdir(exist_ok=True)
(R/'results/exact_agreement.json').write_text(json.dumps({'disagreements':bad,'measured_speculative_requests':256},indent=2)+'\n')
assert not bad,'Quarantine comparisons; raw outputs retained'
for name,row in result.items():
 row['speedup_vs_ar']=result['ar']['seconds']/row['seconds'];row['speedup_vs_native']=result['native']['seconds']/row['seconds']
 rng=np.random.default_rng(20260909);idx=rng.integers(0,128,size=(10000,128))
 denominator=np.array([x['seconds'] for x in data[name]['rows']])[idx].sum(axis=1)
 row['paired_prompt_bootstrap_95']={}
 for baseline in ['ar','native']:
  numerator=np.array([x['seconds'] for x in data[baseline]['rows']])[idx].sum(axis=1)
  row['paired_prompt_bootstrap_95'][baseline]=np.quantile(numerator/denominator,[.025,.975]).tolist()
 row['finish_strata']={}
 for finish in ['stop','length']:
  indices=[i for i,x in enumerate(ar) if x['finish_reason']==finish]
  if not indices:continue
  subset=[data[name]['rows'][i] for i in indices];secs=sum(x['seconds'] for x in subset)
  A=sum(x.get('accepted_draft_tokens',0) for x in subset);V=sum(x.get('verification_iterations',0) for x in subset)
  row['finish_strata'][finish]={'count':len(indices),'seconds':secs,'speedup_vs_native':sum(data['native']['rows'][i]['seconds'] for i in indices)/secs,'speedup_vs_ar':sum(ar[i]['seconds'] for i in indices)/secs,'acceptance_length_including_bonus':1+A/V if V else None}
train=json.loads((R/'modules/full/fusion_r56/summary.json').read_text())
p=R/'modules/full/fusion_r56/final.pt';backup={'file':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
summary={'standalone_complete':True,'moe_complete':False,'moe_status':'No MoE requested; conditional direct-adapter deployment only','results':result,'training':train,'checkpoint_local':backup,'target_revision':'f078bfc2722bdb7bf644906cc7d81662ab3de9d2','quality_claim':None}
(R/'results/summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
survival=[];distribution=[]
for name in ['native','fusion_r56']:
 rows=data[name]['rows'];V=result[name]['verification_iterations'];counts=np.array([x['accepted_by_position'] for x in rows]).sum(0)
 assert int(counts.sum())==result[name]['accepted_draft_tokens'] and np.all(counts[:-1]>=counts[1:])
 for i,n in enumerate(counts):survival.append({'mode':name,'position':i+1,'accepted_count':int(n),'verification_iterations':V,'survival':float(n/V)})
 histogram=np.r_[V,counts]-np.r_[counts,0];assert np.all(histogram>=0)
 for k,n in enumerate(histogram):distribution.append({'mode':name,'accepted_draft_length':k,'iterations':int(n),'fraction':float(n/V)})
for name,rows in [('acceptance_survival',survival),('acceptance_distribution',distribution)]:
 with (R/f'results/{name}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


ratio=result['fusion_r56']['speedup_vs_native']
(R/'results/deployment_gate.json').write_text(json.dumps({'standalone_speedup_vs_native':ratio,'threshold':1.10,'comparison':'strictly greater','deployment_authorized':ratio>1.10,'exact_speculative_requests':256,'requested_clients':12,'requested_domains':['gsm8k','kicad','nanocoder'],'moe_training':False},indent=2)+'\n')
