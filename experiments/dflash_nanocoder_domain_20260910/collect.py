from common import *
import numpy as np,csv
variants=['native','prior','control_fusion_r56','mixture_fusion_r56','control_draft_r32','mixture_draft_r32'];metrics={};bad=[]
for suite in ['control','mixture']:
 refs={x['group_id']:x for x in json.loads((R/'setup'/f'{suite}_references.json').read_text())['rows']}
 source=json.loads((R/'setup'/f'{suite}_eval.json').read_text());order=[x['group_id'] for x in source];domains={x['group_id']:x.get('domain','codealpaca') for x in source};data={}
 for v in variants:
  paths=list((R/'measurements'/f'{suite}_{v}').glob('*_part*.json'));assert len(paths)==4
  chunks=[json.loads(p.read_text()) for p in paths];assert all(x['complete'] for x in chunks)
  rows=[x for p in chunks for x in p['rows']];idx={x['group_id']:x for x in rows};assert len(rows)==len(idx)==128 and set(idx)==set(order)
  for x in rows:
   ref=refs[x['group_id']]
   if (x['output_ids'],x['finish_reason'])!=(ref['output_ids'],ref['finish_reason']):bad.append([suite,v,x['group_id']])
   assert x['device'][0]['device_name']=='NVIDIA L40S'
  data[v]=idx
 for domain in ['all']+sorted(set(domains.values())):
  ids=[i for i in order if domain=='all' or domains[i]==domain]
  for v in variants:
   rows=[data[v][i] for i in ids];t=np.array([x['seconds'] for x in rows]);native=np.array([data['native'][i]['seconds'] for i in ids]);A=sum(x['accepted_draft_tokens'] for x in rows);V=sum(x['verification_iterations'] for x in rows);P=sum(x['proposed_draft_tokens'] for x in rows);tokens=sum(len(x['output_ids']) for x in rows)
   ix=np.random.default_rng(42).integers(0,len(ids),(10000,len(ids)))
   m={'requests':len(ids),'seconds':float(t.sum()),'tokens':tokens,'tokens_per_second':tokens/t.sum(),'speedup_vs_native':float(native.sum()/t.sum()),'ci95':np.quantile(native[ix].sum(1)/t[ix].sum(1),[.025,.975]).tolist(),'tau':1+A/V,'draft_only_length':A/V,'accepted_proposed':A/P,'accepted':A,'proposed':P,'iterations':V,'accepted_by_position':np.sum([x['accepted_by_position'] for x in rows],axis=0).tolist()}
   metrics[f'{suite}/{domain}/{v}']=m
fits={}
for d in ['control','mixture']:
 for k in ['fusion_r56','draft_r32']:fits[d+'_'+k]=json.loads((R/'modules'/d/k/'summary.json').read_text())
put(R/'results/agreement.json',{'passed':not bad,'exact_requests':1536,'disagreements':bad});assert not bad
put(R/'results/summary.json',{'complete':True,'metrics':metrics,'training':fits,'data_contract':json.loads((R/'setup/data_contract.json').read_text()),'selection_limit':'exploratory fixed128 datasets, one training seed; priorAUF differs in data/budget/initialization'})
with (R/'results/table.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['suite/domain/variant','speedup/native','tokens/s','tau','accepted/proposed'])
 for name,m in metrics.items():w.writerow([name,m['speedup_vs_native'],m['tokens_per_second'],m['tau'],m['accepted_proposed']])
put(R/'results/COMPLETE.json',{'complete':True,'exact_requests':1536,'fits':list(fits)})
