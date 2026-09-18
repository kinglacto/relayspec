"""Aggregate only complete, target-exact, prompt-matched measurements."""
from common import *
import numpy as np,csv
variants=['native','auf']+[f'{a}_{o}' for a in ['linear56','full','mlp56'] for o in ['ce','mse','ce_mse']]
ref=json.loads((R/'setup/reference_ar.json').read_text())['rows']
rows={};bad=[];setup={}
for v in variants:
 parts=sorted((R/'measurements'/v).glob('*_part*.json'));assert len(parts)==4,(v,len(parts))
 records=[json.loads(p.read_text()) for p in parts];assert all(x['complete'] for x in records)
 byid={r['group_id']:r for part in records for r in part['rows']};assert len(byid)==128
 rows[v]=[byid[r['group_id']] for r in ref];setup[v]=sum(x['setup_and_warmup_seconds'] for x in records)
 for x,y in zip(ref,rows[v]):
  if (x['output_ids'],x['finish_reason'])!=(y['output_ids'],y['finish_reason']):bad.append({'variant':v,'group_id':y['group_id']})
put(R/'results/exact_agreement.json',{'requests':128*len(variants),'disagreements':bad});assert not bad,'Quarantine mismatching results'
idx=np.random.default_rng(20260910).integers(0,128,(10000,128));summary={}
for v,data in rows.items():
 t=np.array([x['seconds'] for x in data]);n=sum(len(x['output_ids']) for x in data);A=sum(x['accepted_draft_tokens'] for x in data);V=sum(x['verification_iterations'] for x in data);P=sum(x['proposed_draft_tokens'] for x in data)
 s={'tokens':n,'seconds':float(t.sum()),'tokens_per_second':n/float(t.sum()),'tau':1+A/V,'draft_only_length':A/V,'accepted':A,'verification_iterations':V,'proposed':P,'acceptance_fraction':A/P,'setup_and_warmup_seconds_sum':setup[v]}
 for base in ['native','auf']:
  num=np.array([x['seconds'] for x in rows[base]]);s['speedup_vs_'+base]=float(num.sum()/t.sum());s['ci95_vs_'+base]=np.quantile(num[idx].sum(1)/t[idx].sum(1),[.025,.975]).tolist()
 s['above_10_percent']=s['speedup_vs_native']>1.10
 if v not in ['native','auf']:s['training']=json.loads((R/'modules'/v/'summary.json').read_text())
 summary[v]=s
put(R/'results/summary.json',{'conditions':summary,'all_target_exact':True,'measured_model_load_excluded':True,'notes':['Paired prompt bootstrap conditions on this fixed benchmark, not independent training seeds.','Native comparison is fresh; old AR is used for token agreement, not fresh timing.','Architecture and objective selection on this evaluation set is exploratory, not a held-out confirmatory success.']})
with (R/'results/table.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['variant','tokens_per_second','speedup_native','ci_low','ci_high','acceptance_length','draft_only_length','training_seconds','training_gpu_hours'])
 for v,s in summary.items():w.writerow([v,s['tokens_per_second'],s['speedup_vs_native'],*s['ci95_vs_native'],s['tau'],s['draft_only_length'],s.get('training',{}).get('seconds'),s.get('training',{}).get('gpu_hours')])
with (R/'results/acceptance_survival.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['variant','draft_position','survival'])
 for v,data in rows.items():
  counts=np.array([x['accepted_by_position'] for x in data]).sum(0);assert int(counts.sum())==summary[v]['accepted']
  for j,c in enumerate(counts,1):w.writerow([v,j,float(c/summary[v]['verification_iterations'])])
print(json.dumps({v:{k:s[k] for k in ['tokens_per_second','speedup_vs_native','ci95_vs_native','tau','above_10_percent']} for v,s in summary.items()},indent=2))
