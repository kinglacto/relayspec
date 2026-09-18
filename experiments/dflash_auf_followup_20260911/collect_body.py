from common import *
import numpy as np,csv
results={};table=[]
for domain in ['math','kicad','nanocoder']:
 refs={x['group_id']:x for x in json.loads((R/'setup'/f'{domain}_references.json').read_text())};metrics={};data={}
 train=json.loads((R/'modules'/domain/'body_r16/summary.json').read_text());assert train['optimizer_steps']==2000 and train['processed_examples']==16000
 mapper_path=R.parent/'dflash_nanocoder_sampled_auf_20260911/modules/full/fusion_r56/summary.json' if domain=='nanocoder' else R.parent/'dflash_auf_scale_20260910/modules'/domain/'seen_16000/summary.json'
 mapper_train=json.loads(mapper_path.read_text())
 for variant in ['native','mapper','body']:
  chunks=[json.loads(p.read_text()) for p in (R/'measurements'/(domain+'_'+variant)).glob('*_part*.json')];assert len(chunks)==4 and all(x['complete'] for x in chunks)
  rows=[r for x in chunks for r in x['rows']];assert len(rows)==128 and {x['group_id'] for x in rows}==set(refs)
  for r in rows:
   assert (r['output_ids'],r['finish_reason'])==(refs[r['group_id']]['output_ids'],refs[r['group_id']]['finish_reason'])
   assert r['device'][0]['device_name']=='NVIDIA L40S'
  data[variant]={x['group_id']:x for x in rows};A=sum(x['accepted_draft_tokens'] for x in rows);V=sum(x['verification_iterations'] for x in rows);P=sum(x['proposed_draft_tokens'] for x in rows);t=sum(x['seconds'] for x in rows);tokens=sum(len(x['output_ids']) for x in rows)
  metrics[variant]={'seconds':t,'tokens':tokens,'tokens_per_second':tokens/t,'tau':1+A/V,'draft_only':A/V,'accepted_proposed':A/P,'accepted':A,'iterations':V,'proposed':P,'acceptance_survival':(np.sum([x['accepted_by_position'] for x in rows],axis=0)/V).tolist(),'training_seconds':0 if variant=='native' else (mapper_train if variant=='mapper' else train)['training_seconds'],'training_gpu_hours':0 if variant=='native' else (mapper_train if variant=='mapper' else train)['training_gpu_hours']}
 ids=sorted(refs);a=np.array([data['native'][i]['seconds'] for i in ids]);b=np.array([data['body'][i]['seconds'] for i in ids]);ix=np.random.default_rng(42).integers(0,128,(10000,128));speed=float(a.sum()/b.sum());ci=np.quantile(a[ix].sum(1)/b[ix].sum(1),[.025,.975]).tolist()
 results[domain]={'speedup_vs_native':speed,'ci95_prompt_bootstrap':ci,'metrics':metrics,'training':train,'exact_requests':384,'body_speedup_vs_mapper':metrics['mapper']['seconds']/metrics['body']['seconds']}
 for variant in metrics:table.append({'domain':domain,'variant':variant,'speedup_vs_native':metrics['native']['seconds']/metrics[variant]['seconds'],**{k:v for k,v in metrics[variant].items() if not isinstance(v,list)}})
put(R/'results/body_summary.json',{'complete':True,'domains':results,'exact_requests':1152,'baseline':'practical body LoRA rank16 alpha32, frozen fusion, matched sampled AUF','uncertainty':'paired prompt bootstrap, not repeated-seed or repeated-run uncertainty'})
with (R/'results/body_table.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
print('BODY_COLLECTED', {d:x['speedup_vs_native'] for d,x in results.items()},flush=True)
