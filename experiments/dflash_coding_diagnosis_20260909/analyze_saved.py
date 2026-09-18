from common import *
import numpy as np,csv
source=ROOT/'experiments/dflash_moe_deployment_20260909/measurements';data={}
for mode,tag in [('native','native'),('mapped','select')]:
 rows=sum([json.loads(p.read_text())['rows'] for p in (source/f'shared_triple_{tag}_full').glob('part*.json')],[]);assert len(rows)==384
 for d,name in enumerate(DOMAINS[:3]):data[name,mode]=[x for x in rows if x['domain']==d]
 for_cs=ROOT/'experiments/dflash_cs_awq_20260909/measurements'/('full_native/native.json' if mode=='native' else 'full_fusion_r56/mapped.json')
 data['cs',mode]=json.loads(for_cs.read_text())['rows']
metrics=[];survival=[];pairs=[]
for name in DOMAINS:
 n={x['group_id']:x for x in data[name,'native']};m={x['group_id']:x for x in data[name,'mapped']};assert len(n)==128 and n.keys()==m.keys()
 order=sorted(n)
 for key in order:
  a,b=n[key],m[key];assert (a['output_ids'],a['finish_reason'])==(b['output_ids'],b['finish_reason']);ids=a['output_ids'];grams=[tuple(ids[i:i+4]) for i in range(max(0,len(ids)-3))];rep=1-len(set(grams))/len(grams) if grams else 0.
  pairs.append({'domain':name,'group_id':key,'output_tokens':len(ids),'finish_reason':a['finish_reason'],'repeated_token_4gram_fraction':rep,'native_seconds':a['seconds'],'mapped_seconds':b['seconds'],'native_tau':1+a['accepted_draft_tokens']/a['verification_iterations'],'mapped_tau':1+b['accepted_draft_tokens']/b['verification_iterations']})
 for subset,select in [('all',lambda x:True),('natural_stop',lambda x:x['finish_reason']=='stop'),('capped',lambda x:x['finish_reason']=='length'),('repeat4_ge_0.3',lambda x:x['repeated_token_4gram_fraction']>=.3),('repeat4_lt_0.3',lambda x:x['repeated_token_4gram_fraction']<.3)]:
  chosen=[x for x in pairs if x['domain']==name and select(x)]
  if not chosen:continue
  keys=[x['group_id'] for x in chosen]
  for mode,index in [('native',n),('mapped',m)]:
   rows=[index[k] for k in keys];V=sum(x['verification_iterations'] for x in rows);A=sum(x['accepted_draft_tokens'] for x in rows);P=sum(x['proposed_draft_tokens'] for x in rows);pos=np.array([x['accepted_by_position'] for x in rows]).sum(0);assert pos.sum()==A
   secs=sum(x['seconds'] for x in rows);tok=sum(len(x['output_ids']) for x in rows);base=sum(n[k]['seconds'] for k in keys)
   metrics.append({'domain':name,'subset':subset,'mode':mode,'requests':len(rows),'tokens':tok,'seconds':secs,'tokens_per_second':tok/secs,'speedup_vs_native':base/secs,'tau':1+A/V,'accepted_draft_per_verification':A/V,'acceptance_rate':A/P,'verification_iterations':V,'first_rejection_fraction':1-pos[0]/V,'survival1':pos[0]/V,'survival4':pos[3]/V,'survival8':pos[7]/V,'survival15':pos[14]/V})
   for i,v in enumerate(pos):survival.append({'domain':name,'subset':subset,'mode':mode,'position':i+1,'survival':float(v/V),'conditional_survival':float(v/(V if i==0 else pos[i-1])) if (i==0 or pos[i-1]) else None})
put(R/'results/saved_analysis.json',{'metrics':metrics,'descriptive_repetition_threshold':.3,'per_prompt':pairs,'sources':'math/KiCad/Rust completed shared_triple native/select; CS completed standalone native/fusion_r56; each native-relative comparison within its own matched runtime'})
for name,rows in [('saved_metrics',metrics),('saved_survival',survival),('saved_per_prompt',pairs)]:
 with (R/'results'/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps([x for x in metrics if x['subset']=='all'],indent=2))
