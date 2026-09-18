from common import *
import numpy as np,csv,subprocess
from matched_rows import load_rows,require_matched
metrics={};training={};survival=[];bad=[]
for dom in ['math','kicad']:
 ref=json.loads((R/'setup'/f'ar_{dom}.json').read_text())['rows'];order=[x['group_id'] for x in ref];data={};devices={}
 for v in ['native','uniform','auf']:
  repair=json.loads((R/'setup/repair_ids.json').read_text()) if dom=='kicad' else []
  rows=load_rows(R,dom,v,order,repair);data[v]=rows
  for x,y in zip(rows,ref):
   if (x['output_ids'],x['finish_reason'])!=(y['output_ids'],y['finish_reason']):bad.append([dom,v,x['group_id']])
 require_matched(data)
 ix=np.random.default_rng(20260910).integers(0,128,(10000,128))
 for v,rows in data.items():
  t=np.array([x['seconds'] for x in rows]);A=sum(x['accepted_draft_tokens'] for x in rows);V=sum(x['verification_iterations'] for x in rows);P=sum(x['proposed_draft_tokens'] for x in rows);tokens=sum(len(x['output_ids']) for x in rows)
  s={'seconds':float(t.sum()),'tokens':tokens,'tokens_per_second':tokens/t.sum(),'tau':1+A/V,'draft_only_length':A/V,'acceptance_fraction':A/P,'accepted':A,'iterations':V,'proposed':P}
  for base in ['native','uniform']:
   b=np.array([x['seconds'] for x in data[base]]);s['speedup_vs_'+base]=float(b.sum()/t.sum());s['ci95_vs_'+base]=np.quantile(b[ix].sum(1)/t[ix].sum(1),[.025,.975]).tolist()
  metrics[dom+'/'+v]=s
  counts=np.sum([x['accepted_by_position'] for x in rows],axis=0);assert counts.sum()==A
  survival.extend({'domain':dom,'variant':v,'position':i+1,'survival':float(n/V)} for i,n in enumerate(counts))
 training[dom]=json.loads((R/'modules'/dom/'fusion_r56/summary.json').read_text());assert training[dom]['optimizer_steps']==1536
put(R/'results/agreement.json',{'passed':not bad,'requests':768,'disagreements':bad});assert not bad
put(R/'results/summary.json',{'complete':True,'metrics':metrics,'training':training,'exact_requests':768})
with (R/'results/acceptance_survival.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(survival[0]));w.writeheader();w.writerows(survival)
with (R/'results/table.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['domain/variant','tokens/s','speedup/native','speedup/uniform','tau','draft_only','accepted/proposed'])
 for k,s in metrics.items():w.writerow([k,s['tokens_per_second'],s['speedup_vs_native'],s['speedup_vs_uniform'],s['tau'],s['draft_only_length'],s['acceptance_fraction']])
print(json.dumps(metrics,indent=2))
