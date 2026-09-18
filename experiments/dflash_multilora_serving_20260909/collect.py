"""Aggregate concurrent request measurements; never bootstrap serial sums as throughput."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
R=Path(__file__).resolve().parent;out=R/'results';out.mkdir(exist_ok=True)
metrics=[];latencies=[];survival=[];bad=[];allrows={};metadata={}
for n in [6,12]:
 for mode in ['native','mapped']:
  p=R/f'measurements/full_{mode}_c{n}.json';s=json.loads(p.read_text());assert s['complete'] and len(s['rows'])==384 and s['jit_events_during_measurement']==0
  assert not s['disagreements'];index={(x['domain'],x['group_id']):x for x in s['rows']};assert len(index)==384;allrows[n,mode]=index
  pre=s['before']['counts'];post=s['after']['counts'];count={k:post[k]-pre.get(k,0) for k in ['num_drafts','num_draft_tokens','num_accepted_tokens']};V=count['num_drafts'];P=count['num_draft_tokens'];A=count['num_accepted_tokens']
  pos=[b-a for a,b in zip(pre['num_accepted_tokens_per_pos'],post['num_accepted_tokens_per_pos'])];assert sum(pos)==A and all(a>=b for a,b in zip(pos,pos[1:]))
  tokens=sum(len(x['output_ids']) for x in s['rows']);trace={k:v-s['before']['worker'][0]['trace'].get(k,0) for k,v in s['after']['worker'][0]['trace'].items() if k!='max_target_tokens'};assert trace['three_domain_steps']>0
  def quant(key,q,rows):return float(np.quantile([x[key] for x in rows],q))
  row={'concurrency':n,'mode':mode,'requests':384,'tokens':tokens,'elapsed_seconds':s['elapsed_seconds'],'output_tokens_per_second':tokens/s['elapsed_seconds'],'requests_per_second':384/s['elapsed_seconds'],'tau':1+A/V,'accepted_draft_per_verification':A/V,'draft_acceptance_rate':A/P,'accepted_draft_tokens':A,'verification_iterations':V,'proposed_draft_tokens':P,'latency_p50_seconds':quant('seconds',.5,s['rows']),'latency_p95_seconds':quant('seconds',.95,s['rows']),'ttft_p50_seconds':quant('ttft_seconds',.5,s['rows']),'ttft_p95_seconds':quant('ttft_seconds',.95,s['rows']),'tpot_p50_seconds':quant('tpot_seconds',.5,s['rows']),'tpot_p95_seconds':quant('tpot_seconds',.95,s['rows']),'torch_allocated_gib':s['after']['worker'][0]['allocated_bytes']/2**30,'mixed_steps':trace['mixed_steps'],'three_domain_steps':trace['three_domain_steps'],'proposal_steps':trace['steps']}
  metrics.append(row)
  for d,name in enumerate(['math','kicad','rust']):
   rows=[x for x in s['rows'] if x['domain']==d]
   latencies.append({'concurrency':n,'mode':mode,'domain':name,'requests':len(rows),'tokens':sum(len(x['output_ids']) for x in rows),'cap_count':sum(x['finish_reason']=='length' for x in rows),**{f'{key}_p{int(q*100)}':quant(key,q,rows) for key in ['seconds','ttft_seconds','tpot_seconds'] for q in [.5,.95]}})
  survival += [{'concurrency':n,'mode':mode,'position':i+1,'accepted_count':v,'verification_iterations':V,'survival':v/V} for i,v in enumerate(pos)]
  metadata[f'{mode}_c{n}']={k:v for k,v in s.items() if k!='rows'}
for n in [6,12]:
 native=next(x for x in metrics if x['concurrency']==n and x['mode']=='native')
 for row in [x for x in metrics if x['concurrency']==n]:row['speedup_vs_native']=row['output_tokens_per_second']/native['output_tokens_per_second']
 for key,x in allrows[n,'native'].items():
  y=allrows[n,'mapped'][key]
  if (x['output_ids'],x['finish_reason'])!=(y['output_ids'],y['finish_reason']):bad.append([n,key])
assert not bad
result={'complete':True,'manual_review_pending':True,'exact_requests':1536,'metrics':metrics,'per_domain_latencies':latencies,'metadata':metadata,'training_this_study_seconds':0,'bank_sha256':hashlib.sha256((R/'setup/triple_bank.pt').read_bytes()).hexdigest(),'uncertainty':'One measured workload per condition; no independent timing confidence interval. Closed-loop makespan cannot be estimated by summing or independently bootstrapping request latencies.'}
(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');(out/'agreement.json').write_text(json.dumps({'passed':True,'exact_requests':1536,'disagreements':bad},indent=2))
for name,rows in [('metrics',metrics),('per_domain_latencies',latencies),('acceptance_survival',survival)]:
 with (out/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(metrics,indent=2))
