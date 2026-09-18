"""Unified completed standalone rows; arithmetic mean of per-request TPS everywhere."""
from pathlib import Path
import sys,json,statistics as st
import numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R));from report import summarize
rows=summarize(sorted((R/'measurements').glob('*.json')))
for p in sorted((R/'t4/measurements').glob('*.json')):
 data=json.loads(p.read_text())
 for task in ['math','gsm','code','chat']:
  xs=[x for x in data if x['task']==task]
  if len(xs)!=128 or len({x['id'] for x in xs})!=128:continue
  method=p.stem;train_path=R/'t4'/('body_fits' if method.startswith('body_') else 'fits')/method.removeprefix('body_')/'summary.json'
  fit=json.loads(train_path.read_text()) if train_path.exists() else {};acc=[n for x in xs for n in x['acceptance']]
  rows.append({'pair':'T4','task':task,'cell':method if fit else None,'method':method,'probe':None,'prompts':128,'mean_tps':st.mean(x['mapped_tps'] for x in xs),'mean_seconds':st.mean(x['mapped_seconds'] for x in xs),'emitted_per_verification':st.mean(acc) if acc else None,'fit_seconds':fit.get('seconds'),'fit_gpu_hours':fit.get('seconds',0)/3600,'trainable_parameters':fit.get('parameters'),'request_tps':{x['id']:x['mapped_tps'] for x in xs}})
for p in sorted((R/'t1_eagle/measurements').glob('*.json')):
 x=json.loads(p.read_text());xs=x['rows']
 if not x['complete'] or len(xs)!=128 or len({v['id'] for v in xs})!=128:continue
 rows.append({'pair':'T1','task':p.stem,'cell':None,'method':'eagle3','probe':None,'prompts':128,'mean_tps':st.mean(v['mean_tps'] for v in xs),'mean_seconds':st.mean(v['seconds'] for v in xs),'emitted_per_verification':sum(len(v['output_ids']) for v in xs)/sum(v['verification_steps'] for v in xs),'fit_seconds':0,'fit_gpu_hours':0,'trainable_parameters':0,'request_tps':{v['id']:v['mean_tps'] for v in xs}})
for r in rows:
 if r.get('cell') and (R/'runs'/r['cell']/'summary.json').exists():
  fit=json.loads((R/'runs'/r['cell']/'summary.json').read_text());parent=fit.get('initialized_from')
  if parent:
   previous=json.loads((R/'runs'/parent/'summary.json').read_text());r['incremental_fit_seconds']=r['fit_seconds'];r['parent_checkpoint']=parent;r['fit_seconds']+=previous['training_seconds'];r['fit_gpu_hours']+=previous['training_gpu_hours'];r['total_epochs']=fit['cell']['recipe']['epochs']+previous['cell']['recipe']['epochs']
 for method in ['ar','native']:
  base=next((b for b in rows if b['pair']==r['pair'] and b['task']==r['task'] and b['method']==method and not b['cell'] and not b['probe']),None)
  r['speedup_vs_'+method]=r['mean_tps']/base['mean_tps'] if base else None
  if base:
   ids=sorted(r['request_tps']);assert set(ids)==set(base['request_tps'])
   a=np.array([r['request_tps'][k] for k in ids]);b=np.array([base['request_tps'][k] for k in ids]);ix=np.random.default_rng(42).integers(0,128,(2000,128));r['speedup_ci95_vs_'+method]=np.quantile(a[ix].mean(1)/b[ix].mean(1),[.025,.975]).tolist()
def fmt(x):return '—' if x is None else f'{x:.3f}'
text='# Phase2 completed standalone measurements\n\nMean TPS is the arithmetic mean of128 per-rollout rates. Missing controls stay blank. Fit time includes parent fitting for continuation checkpoints and excludes feature capture, setup and evaluation. EAGLE has zero adaptation fit time; its original pretraining cost is unknown. T4 AUF uses source-token labels aligned to target positions. Emitted/verification includes the correction/bonus token; it is not the raw accepted-proposal count.\n\n| Pair/task | Method | Mean TPS | ×AR | Gain vs native % | Emitted/verify | Trainable parameters | Fit min | Fit GPU h |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n'
for r in sorted(rows,key=lambda x:(x['pair'],x['task'],-x['mean_tps'])):
 gain=100*(r['speedup_vs_native']-1) if r['speedup_vs_native'] is not None else None
 text+=f"| {r['pair']}/{r['task']} | {r['cell'] or r['method']} {r['probe'] or ''} | {fmt(r['mean_tps'])} | {fmt(r['speedup_vs_ar'])} | {fmt(gain)} | {fmt(r['emitted_per_verification'])} | {r['trainable_parameters'] if r['trainable_parameters'] is not None else '—'} | {fmt(r['fit_seconds']/60 if r['fit_seconds'] is not None else None)} | {fmt(r['fit_gpu_hours'])} |\n"
(R/'results/standalone_all.json').write_text(json.dumps(rows,indent=2)+'\n');(R/'results/standalone_all.md').write_text(text);print(len(rows),'complete task rows')
