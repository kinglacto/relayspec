"""Exact agreement, paired traffic ratios, acceptance and memory for two engines."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
R=Path(__file__).resolve().parent;MODES=['native','select','router','scratch'];DOMAINS=['math','kicad','cs']
paths=[R.parent/'dflash_workload_transfer_20260908/setup/math_eval.json',R.parent/'dflash_kicad_mapping_20260908/setup/eval.json',R.parent/'dflash_cs_awq_20260909/setup/eval.json']
ids=[[(d,x['group_id']) for x in json.loads(p.read_text())[:128]] for d,p in enumerate(paths)]
order=[ids[d][i] for i in range(128) for d in range(3)];data={};metadata={};bad=[]
refs=json.loads((R/'setup/references.json').read_text());ri={(d,x['group_id']):{**x,'domain':d} for d,name in enumerate(DOMAINS) for x in refs[name]};assert set(ri)==set(order)
data['ar']=[ri[k] for k in order]
for mode in MODES:
 files=sorted((R/f'measurements/separate_{mode}_full').glob('part*.json'));assert len(files)==4
 objs=[json.loads(p.read_text()) for p in files];assert all(o['complete'] and len(o['rows'])==96 for o in objs)
 rows=[x for o in objs for x in o['rows']];index={(x['domain'],x['group_id']):x for x in rows};assert len(index)==384 and set(index)==set(order)
 data[mode]=[index[k] for k in order];metadata[mode]=[{k:v for k,v in o.items() if k!='rows'} for o in objs]
 for x in rows:
  if mode!='ar':assert sum(x['accepted_by_position'])==x['accepted_draft_tokens']
for mode in MODES:
 for a,b in zip(data['ar'],data[mode]):
  if (a['output_ids'],a['finish_reason'])!=(b['output_ids'],b['finish_reason']):bad.append({'mode':mode,'domain':b['domain'],'group_id':b['group_id']})
(R/'results').mkdir(exist_ok=True)
(R/'results/agreement.json').write_text(json.dumps({'disagreements':bad,'speculative_requests':1536},indent=2)+'\n');assert not bad,'Quarantine results; raw outputs preserved'
metrics=[];survival=[];rng=np.random.default_rng(20260909);bootstrap=rng.integers(0,128,size=(10000,128))
for mode in MODES:
 for domain in [-1,0,1,2]:
  rows=data[mode] if domain==-1 else [x for x in data[mode] if x['domain']==domain]
  secs=sum(x['seconds'] for x in rows);tokens=sum(len(x['output_ids']) for x in rows);A=sum(x.get('accepted_draft_tokens',0) for x in rows);V=sum(x.get('verification_iterations',0) for x in rows);P=sum(x.get('proposed_draft_tokens',0) for x in rows)
  row={'mode':mode,'domain':'traffic' if domain==-1 else DOMAINS[domain],'requests':len(rows),'seconds':secs,'tokens':tokens,'tokens_per_second':tokens/secs,'accepted_draft_tokens':A,'verification_iterations':V,'proposed_draft_tokens':P,'accepted_per_iteration':A/V if V else None,'tau':1+A/V if V else None,'acceptance_rate':A/P if P else None,'cap_count':sum(x['finish_reason']=='length' for x in rows),'mean_host_route_seconds':sum(x['route_wall_seconds'] for x in rows)/len(rows)}
  den=np.array([x['seconds'] for x in rows]).reshape(128,-1).sum(1)
  for baseline in ['ar','native','select']:
   base=data[baseline] if domain==-1 else [x for x in data[baseline] if x['domain']==domain];num=np.array([x['seconds'] for x in base]).reshape(128,-1).sum(1)
   label='ar_reference' if baseline=='ar' else baseline
   row['speedup_vs_'+label]=float(num.sum()/den.sum());ci=np.quantile(num[bootstrap].sum(1)/den[bootstrap].sum(1),[.025,.975]);row['ci95_vs_'+label]=ci.tolist()
  metrics.append(row)
  if V:
   position=np.array([x['accepted_by_position'] for x in rows]).sum(0)
   for i,n in enumerate(position):survival.append({'mode':mode,'domain':row['domain'],'position':i+1,'accepted_count':int(n),'verification_iterations':V,'survival':float(n/V)})
training={m:json.loads((R/f'modules/full/{m}/summary.json').read_text()) for m in ['router','scratch']}
routing={m:json.loads((R/f'modules/full/{m}/routing.json').read_text()) for m in ['router','scratch']}
backup=[]
for p in sorted((R/'modules/full').glob('*/final.pt'))+sorted((R/'exports/full').glob('*/mixture.pt'))+[R/'setup/triple_bank.pt']:
 backup.append({'file':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
summary={'complete':True,'manual_interpretation_pending':True,'deployment':'two resident engines and two drafter copies per GPU worker; BF16 math/KiCad target plus full CS INT4 target; one outstanding request per worker','metrics':metrics,'training':training,'routing_diagnostics':routing,'engine_metadata':metadata,'backups':backup,'exact_speculative_requests':1536,'bootstrap':'10000 paired prompt-index cycles, seed20260909; prompt-composition uncertainty only'}
(R/'results/summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for name,rows in [('metrics',metrics),('acceptance_survival',survival)]:
 with (R/f'results/{name}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(summary,indent=2))
from report import write_report
print(write_report())
