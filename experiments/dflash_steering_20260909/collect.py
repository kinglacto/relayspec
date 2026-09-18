"""Matched adapted-target metrics, including all variants and exact output checks."""
from pathlib import Path
import json,csv
import numpy as np
R=Path(__file__).resolve().parent;results={};bad=[];survival=[];training={}
workers=json.loads((R/'setup/eval_execution.json').read_text())['workers']
variants=['native','training_mean','bias','fusion_r56','bias_fusion']
for dom in ['math','kicad']:
 refs=json.loads((R/'setup'/f'ar_{dom}.json').read_text())['rows'];order=[r['group_id'] for r in refs];ref={r['group_id']:r for r in refs};data={};gpu_by_worker={}
 for v in variants:
  folder=R/'measurements'/f'{dom}_full_{v}';side='native' if v=='native' else 'mapped';parts=[json.loads(p.read_text()) for p in sorted(folder.glob(side+'_part*.json'))];assert len(parts)==workers and all(p['complete'] for p in parts)
  for part in parts:
   uuids={r['device'][0]['device_uuid'] for r in part['rows']};assert len(uuids)==1
   uid=next(iter(uuids));w=part['worker'];assert w not in gpu_by_worker or gpu_by_worker[w]==uid;gpu_by_worker[w]=uid
  rows=[r for p in parts for r in p['rows']];idx={r['group_id']:r for r in rows};assert len(rows)==len(idx)==128 and set(idx)==set(order)
  rows=[idx[i] for i in order];data[v]=rows
  for r in rows:
   a=ref[r['group_id']]
   if (r['output_ids'],r['finish_reason'])!=(a['output_ids'],a['finish_reason']):bad.append([dom,v,r['group_id']])
  (folder/(side+'.json')).write_text(json.dumps({'complete':True,'rows':rows,'setup_and_warmup_seconds':sum(p['setup_and_warmup_seconds'] for p in parts),'workers':workers,'aggregation':'sum timed single-request intervals; not concurrent serving makespan'},indent=2)+'\n')
 for v,rows in data.items():
  times=np.array([r['seconds'] for r in rows]);baseline=np.array([r['seconds'] for r in data['native']]);ix=np.random.default_rng(20260909).integers(0,128,(10000,128));A=sum(r['accepted_draft_tokens'] for r in rows);V=sum(r['verification_iterations'] for r in rows);P=sum(r['proposed_draft_tokens'] for r in rows);pos=np.sum([r['accepted_by_position'] for r in rows],axis=0);assert pos.sum()==A
  stats={'tokens':sum(len(r['output_ids']) for r in rows),'seconds':float(times.sum()),'speedup_vs_native':float(baseline.sum()/times.sum()),'ci95':np.quantile(baseline[ix].sum(1)/times[ix].sum(1),[.025,.975]).tolist(),'tau':1+A/V,'draft_only_length':A/V,'accepted':A,'proposed':P,'iterations':V,'acceptance_fraction':A/P,'caps':sum(r['finish_reason']=='length' for r in rows),'exact':128,'speedup_vs_ar_inherited':sum(r['seconds'] for r in refs)/float(times.sum())};stats['tokens_per_second']=stats['tokens']/stats['seconds'];fusion_times=np.array([r['seconds'] for r in data['fusion_r56']]);stats['speedup_vs_fusion']=float(fusion_times.sum()/times.sum());stats['ci95_vs_fusion']=np.quantile(fusion_times[ix].sum(1)/times[ix].sum(1),[.025,.975]).tolist();results[dom+'/'+v]=stats
  stats['by_finish_reason']={}
  for reason in ['stop','length']:
   chosen=[i for i,r in enumerate(rows) if r['finish_reason']==reason]
   if chosen:
    aa=sum(rows[i]['accepted_draft_tokens'] for i in chosen);vv=sum(rows[i]['verification_iterations'] for i in chosen)
    stats['by_finish_reason'][reason]={'requests':len(chosen),'speedup_vs_native':float(baseline[chosen].sum()/times[chosen].sum()),'tau':1+aa/vv,'tokens':sum(len(rows[i]['output_ids']) for i in chosen)}
  survival.extend({'domain':dom,'variant':v,'position':j+1,'survival':float(n/V)} for j,n in enumerate(pos))
 for v in ['bias','fusion_r56','bias_fusion']:training[dom+'/'+v]=json.loads((R/'modules'/dom/v/'summary.json').read_text())
(R/'results').mkdir(exist_ok=True);(R/'results/agreement.json').write_text(json.dumps({'passed':not bad,'exact_requests':1280,'disagreements':bad},indent=2));assert not bad
(R/'results/summary.json').write_text(json.dumps({'complete':True,'metrics':results,'training':training,'exact_requests':1280,'workers':workers,'confidence_scope':'paired prompt bootstrap; no independent-run hardware timing interval'},indent=2)+'\n')
with (R/'results/acceptance_survival.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(survival[0]));w.writeheader();w.writerows(survival)
print(json.dumps(results,indent=2))
