from common import *
import numpy as np,csv
prior=R.parent/'dflash_auf_domains_20260910';out={};bad=[]
for dom in ['math','kicad']:
 ref=json.loads((R/'setup'/f'ar_{dom}.json').read_text())['rows'];order=[x['group_id'] for x in ref];data={}
 for name,root,folder in [('native',prior,f'{dom}_full_native'),('uniform',prior,f'{dom}_full_uniform'),('auf_12288',prior,f'{dom}_full_auf')]+[(f'auf_{n}',R,f'{dom}_full_{n}') for n in [8000,16000]]:
  paths=list((root/'measurements'/folder).glob('*_part*.json'));assert len(paths)==4
  ps=[json.loads(p.read_text()) for p in paths];assert all(p['complete'] for p in ps)
  rows=[x for p in ps for x in p['rows']];byid={x['group_id']:x for x in rows};assert len(rows)==len(byid)==128 and set(byid)==set(order)
  rows=[byid[x] for x in order];data[name]=rows
  for x,y in zip(rows,ref):
   assert x['device'][0]['device_name']=='NVIDIA L40S'
   if (x['output_ids'],x['finish_reason'])!=(y['output_ids'],y['finish_reason']):bad.append([dom,name,x['group_id']])
 ix=np.random.default_rng(20260910).integers(0,128,(10000,128))
 for name,rows in data.items():
  t=np.array([x['seconds'] for x in rows]);A=sum(x['accepted_draft_tokens'] for x in rows);V=sum(x['verification_iterations'] for x in rows);P=sum(x['proposed_draft_tokens'] for x in rows)
  s={'tokens':sum(len(x['output_ids']) for x in rows),'seconds':float(t.sum()),'tau':1+A/V,'draft_only_length':A/V,'acceptance_fraction':A/P,'accepted':A,'iterations':V,'proposed':P,'accepted_by_position':np.sum([x['accepted_by_position'] for x in rows],axis=0).tolist(),'reused_baseline':name in ['native','uniform','auf_12288']}
  s['tokens_per_second']=s['tokens']/s['seconds']
  for base in ['native','uniform','auf_12288','auf_8000']:
   b=np.array([x['seconds'] for x in data[base]]);s['speedup_vs_'+base]=float(b.sum()/t.sum());s['ci95_vs_'+base]=np.quantile(b[ix].sum(1)/t[ix].sum(1),[.025,.975]).tolist()
  if name in ['auf_8000','auf_16000']:s['training']=json.loads((R/'modules'/dom/f'seen_{name.split("_")[1]}/summary.json').read_text())
  out[dom+'/'+name]=s
put(R/'results/agreement.json',{'passed':not bad,'new_exact_requests':512,'reused_exact_requests':768,'disagreements':bad});assert not bad
for dom in ['math','kicad']:
 for n in [4000,8000,12000,16000]:assert (R/'modules'/dom/f'seen_{n}/checkpoint.pt').exists()
put(R/'results/summary.json',{'complete':True,'metrics':out,'evaluated_checkpoints':[8000,16000],'saved_checkpoints':[4000,8000,12000,16000],'unique_examples_per_domain':4096})
with (R/'results/table.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['variant','tokens/s','speedup/native','speedup/uniform','speedup/old_AUF','tau','training_seconds'])
 for k,s in out.items():w.writerow([k,s['tokens_per_second'],s['speedup_vs_native'],s['speedup_vs_uniform'],s['speedup_vs_auf_12288'],s['tau'],s.get('training',{}).get('training_seconds')])
with (R/'results/acceptance_survival.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['variant','position','survival'])
 for k,s in out.items():
  for i,n in enumerate(s['accepted_by_position'],1):w.writerow([k,i,n/s['iterations']])
print((R/'results/table.csv').read_text())
