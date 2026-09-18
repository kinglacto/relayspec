"""Matched makespan throughput; per-domain latency, tokens and serial-cost diagnostic."""
from pathlib import Path
import json,csv,numpy as np
R=Path(__file__).resolve().parent;selection=json.loads((R/'setup/selection.json').read_text());winner=selection['variant'];S=R.parent/'dflash_steering_20260909';serial={}
for d,name in enumerate(['math','kicad','rust']):
 for mode in ['native','mapped']:
  if name=='rust':folder=R.parent/'dflash_coding_lora_20260908/measurements'/('full_native' if mode=='native' else 'full_fusion_r56');parts=[json.loads(p.read_text()) for p in folder.glob(mode+'_part*.json')];rows=[r for p in parts for r in p['rows']]
  else:folder=S/'measurements'/f"{name}_full_{'native' if mode=='native' else winner}";rows=json.loads((folder/(mode+'.json')).read_text())['rows']
  serial[d,mode]={r['group_id']:r['seconds'] for r in rows}
metrics=[];perdomain=[];survival=[];requests=0
for profile in ['equal_requests','kicad_light','math_rust']:
 for rep in range(2):
  trial=f'{profile}_{rep}';inputs=json.loads((R/'setup'/f'requests_{trial}.json').read_text())['full'];measured={}
  for mode in ['native','mapped']:
   x=json.loads((R/'measurements'/f'{trial}_full_{mode}_c12.json').read_text());assert x['complete'] and not x['disagreements'] and x['jit_events_during_measurement']==0 and len(x['rows'])==384
   for a,b in zip(inputs,x['rows']):assert (a['domain'],a['group_id'],a['reference_ids'],a['reference_finish'])==(b['domain'],b['group_id'],b['output_ids'],b['finish_reason'])
   requests+=384;pre=x['before']['counts'];post=x['after']['counts'];A=post['num_accepted_tokens']-pre['num_accepted_tokens'];V=post['num_drafts']-pre['num_drafts'];P=post['num_draft_tokens']-pre['num_draft_tokens'];pos=np.array(post['num_accepted_tokens_per_pos'])-pre['num_accepted_tokens_per_pos'];assert pos.sum()==A and all(pos[i]>=pos[i+1] for i in range(len(pos)-1))
   N=sum(len(r['output_ids']) for r in x['rows']);row={'profile':profile,'repeat':rep,'mode':mode,'device_uuid':x['after']['worker'][0]['device_uuid'],'tokens':N,'seconds':x['elapsed_seconds'],'tokens_per_second':N/x['elapsed_seconds'],'requests_per_second':384/x['elapsed_seconds'],'tau':1+A/V,'draft_only_length':A/V,'acceptance_fraction':A/P,'accepted':A,'proposed':P,'iterations':V,'torch_allocated_gib':x['after']['worker'][0]['allocated_bytes']/2**30,'p95_latency':float(np.quantile([r['seconds'] for r in x['rows']],.95)),'warmup_seconds':x['warmup_seconds']}
   warm=[json.loads(p.read_text()) for p in (R/'validation').glob(f'{trial}_cold_{mode}_c12_attempt*.json')]
   assert all(z['complete'] and not z['disagreements'] for z in warm)
   row['additional_workload_warmup_seconds']=sum(z['elapsed_seconds'] for z in warm)
   row['additional_workload_warmup_requests']=sum(len(z['rows']) for z in warm)
   measured[mode]=row;metrics.append(row)
   for d,name in enumerate(['math','kicad','rust']):
    rr=[r for r in x['rows'] if r['domain']==d]
    if not rr:continue
    out={'profile':profile,'repeat':rep,'mode':mode,'domain':name,'requests':len(rr),'tokens':sum(len(r['output_ids']) for r in rr),'caps':sum(r['finish_reason']=='length' for r in rr)};out['token_share']=out['tokens']/N
    for key in ['seconds','ttft_seconds','tpot_seconds']:
     for q in [.5,.95]:out[f'{key}_p{int(q*100)}']=float(np.quantile([r[key] for r in rr],q))
    perdomain.append(out)
   survival.extend(dict(profile=profile,repeat=rep,mode=mode,position=i+1,survival=float(v/V)) for i,v in enumerate(pos))
  assert measured['native']['device_uuid']==measured['mapped']['device_uuid']
  speed=measured['mapped']['tokens_per_second']/measured['native']['tokens_per_second'];measured['mapped']['speedup_vs_native']=speed;measured['native']['speedup_vs_native']=1.
  t0=sum(serial[r['domain'],'native'][r['group_id']] for r in inputs);t1=sum(serial[r['domain'],'mapped'][r['group_id']] for r in inputs)
  for mode in measured:measured[mode]['serial_cost_prediction']=t0/t1
for row in perdomain:
 base=next(x for x in perdomain if (x['profile'],x['repeat'],x['domain'],x['mode'])==(row['profile'],row['repeat'],row['domain'],'native'))
 row['p95_latency_native_over_this']=base['seconds_p95']/row['seconds_p95']
result={'complete':True,'selection':selection,'metrics':metrics,'per_domain':perdomain,'exact_requests':requests,'serial_prediction_note':'Sum of per-request standalone native costs divided by adapted costs, a serial additive-work diagnostic; Rust timings inherited. Not a prediction guaranteed under concurrent batching.','uncertainty':'Two trial orders/subsets per profile; report both, no invented confidence interval.'}
(R/'results').mkdir(exist_ok=True);(R/'results/summary.json').write_text(json.dumps(result,indent=2)+'\n')
for name,rows in [('metrics',metrics),('per_domain',perdomain),('acceptance_survival',survival)]:
 with (R/'results'/(name+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(metrics,indent=2))
