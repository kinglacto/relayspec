"""Paired end-to-end automatic routing and draft-adaptation measurements."""
from pathlib import Path
import json,csv,numpy as np
R=Path(__file__).resolve().parent;metrics=[];domain_rows=[];survival=[];comparisons=[];count=0
for rep in range(2):
 data=json.loads((R/'setup'/f'requests_trial{rep}.json').read_text())['full'];trial={}
 for policy,mode in [('learned','native'),('learned','mapped'),('oracle','mapped')]:
  x=json.loads((R/'measurements'/f'trial{rep}_full_{policy}_{mode}_c12.json').read_text());assert x['complete'] and not x['disagreements'] and x['jit_events_during_measurement']==0 and len(x['rows'])==384
  for a,b in zip(data,x['rows']):assert (a['domain'],a['group_id'],a['reference_ids'],a['reference_finish'])==(b['selected_domain'],b['group_id'],b['output_ids'],b['finish_reason'])
  count+=len(x['rows']);before=x['before']['counts'];after=x['after']['counts'];A=after['num_accepted_tokens']-before['num_accepted_tokens'];V=after['num_drafts']-before['num_drafts'];P=after['num_draft_tokens']-before['num_draft_tokens'];pos=np.array(after['num_accepted_tokens_per_pos'])-before['num_accepted_tokens_per_pos'];assert A==pos.sum() and all(pos[i]>=pos[i+1] for i in range(len(pos)-1))
  warm=[json.loads(p.read_text()) for p in (R/'validation').glob(f'trial{rep}_cold_{policy}_{mode}_c12_attempt*.json')]
  assert all(z['slurm_job_id']==x['slurm_job_id'] and not z['disagreements'] for z in warm)
  N=sum(len(r['output_ids']) for r in x['rows']);row={'repeat':rep,'policy':policy,'draft':mode,'device_uuid':x['after']['worker'][0]['device_uuid'],'requests':len(x['rows']),'tokens':N,'seconds':x['elapsed_seconds'],'tokens_per_second':N/x['elapsed_seconds'],'requests_per_second':len(x['rows'])/x['elapsed_seconds'],'tau':1+A/V,'draft_only_length':A/V,'acceptance_fraction':A/P,'accepted':A,'proposed':P,'iterations':V,'torch_allocated_gib':x['after']['worker'][0]['allocated_bytes']/2**30,'short_warmup_seconds':x['warmup_seconds'],'workload_warmup_seconds':sum(z['elapsed_seconds'] for z in warm),'workload_warmup_passes':len(warm)}
  for key in ['seconds','ttft_seconds','tpot_seconds','route_seconds','render_seconds']:
   values=[r[key] for r in x['rows']];assert np.isfinite(values).all()
   row[key+'_p50']=float(np.quantile(values,.5));row[key+'_p95']=float(np.quantile(values,.95));row[key+'_mean']=float(np.mean(values))
  metrics.append(row);trial[policy,mode]=row
  for d,name in enumerate(['math','kicad','rust']):
   rr=[r for r in x['rows'] if r['domain']==d];dr={'repeat':rep,'policy':policy,'draft':mode,'domain':name,'requests':len(rr),'tokens':sum(len(r['output_ids']) for r in rr),'caps':sum(r['finish_reason']=='length' for r in rr)};dr['output_token_share']=dr['tokens']/N
   for key in ['seconds','ttft_seconds','tpot_seconds','route_seconds','render_seconds']:
    for q in [.5,.95]:dr[f'{key}_p{int(q*100)}']=float(np.quantile([r[key] for r in rr],q))
   domain_rows.append(dr)
  survival.extend({'repeat':rep,'policy':policy,'draft':mode,'position':i+1,'survival':float(v/V)} for i,v in enumerate(pos))
 assert len({r['device_uuid'] for r in trial.values()})==1
 assert len({r['tokens'] for r in trial.values()})==1
 native=trial['learned','native'];mapped=trial['learned','mapped'];oracle=trial['oracle','mapped']
 comparisons.append({'repeat':rep,'mapped_speedup_vs_routed_native':mapped['tokens_per_second']/native['tokens_per_second'],'routed_mapped_throughput_vs_explicit_mapped':mapped['tokens_per_second']/oracle['tokens_per_second'],'routed_mapped_p95_latency_ratio_vs_explicit':mapped['seconds_p95']/oracle['seconds_p95'],'same_gpu':True})
runtimes=[json.loads(p.read_text()) for p in (R/'setup').glob('runtime_*.json')]
assert len(runtimes)==2 and all(x['versions']['vllm'].startswith('0.28.0') for x in runtimes)
assert len({x['draft_bank_sha256'] for x in runtimes})==1
router=json.loads((R/'results/router.json').read_text());out={'complete':True,'exact_requests':count,'metrics':metrics,'per_domain':domain_rows,'comparisons':comparisons,'routing_accuracy':router['accuracy'],'runtime_provenance':runtimes,'scope':'fixed closed-set prompt-domain top1 routing; no per-token target mixing or quality-oracle labels','uncertainty':'Two reversed policy orders on matched GPUs; report both repetitions, no confidence interval from two hardware trials.'}
(R/'results/summary.json').write_text(json.dumps(out,indent=2)+'\n')
for name,rows in [('metrics',metrics),('per_domain',domain_rows),('acceptance_survival',survival)]:
 with (R/'results'/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(comparisons,indent=2))
