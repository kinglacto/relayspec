"""Completed 128-prompt cohorts only; preserve both throughput conventions."""
from pathlib import Path
import json,statistics,csv
R=Path(__file__).resolve().parent;E=R.parent
manifest=json.loads((R/'manifest.json').read_text())
def read(p):return json.loads(p.read_text())
def metrics(rows,accept_key):
 assert len(rows)==128 and len({x.get('id',x.get('group_id')) for x in rows})==128
 seconds=sum(x['seconds'] for x in rows);tokens=sum(len(x['output_ids']) for x in rows)
 lengths=[v for x in rows for v in x[accept_key]]
 return {'prompts':128,'tokens':tokens,'request_seconds':seconds,'mean_tps':statistics.mean(len(x['output_ids'])/x['seconds'] for x in rows),'aggregate_tps':tokens/seconds,'acceptance':statistics.mean(lengths) if lengths else None}
def phase(path):
 if not path.exists():return None
 d=read(path)
 if not d.get('complete') or len(d['rows'])!=128:return None
 return metrics(d['rows'],'emitted_lengths')
rows=[]
for f in manifest['fits']:
 node='node09' if f.get('pair')=='T3' or f.get('domain')=='kicad' else 'node08'
 root=R/'results'/node
 if f['family']=='phase2':
  p=root/'dflash_phase2_20260913';fit=p/'runs'/f['id']/'summary.json'
  for task in f['tasks']:
   m=phase(p/'measurements'/f"{f['id']}_{task}_part0.json")
   if not m or not fit.exists():continue
   native=phase(E/'dflash_phase2_20260913/measurements'/f"{f['pair']}_native_{task}_part0.json")
   ar=phase(E/'dflash_phase2_20260913/measurements'/f"{f['pair']}_ar_{task}_part0.json")
   old={c:phase(E/'dflash_phase2_20260913/measurements'/f'{c}_{task}_part0.json') for c in f['comparators']}
   summary=read(fit)
   row={'fit':f['id'],'task':task,**m,'fit_seconds':summary['training_seconds'],'fit_gpu_hours':summary['training_gpu_hours'],'old_comparators':old}
   for name,ref in [('native',native),('ar',ar)]:
    if ref:row.update({f'mean_tps_speedup_vs_{name}':m['mean_tps']/ref['mean_tps'],f'latency_speedup_vs_{name}':ref['request_seconds']/m['request_seconds']})
   rows.append(row)
 elif f['family']=='lora':
  d=f['domain'];fit=root/f'dflash_mse50_20260914/modules/{d}/summary.json';data=[]
  for w in range(4):
   p=root/f'dflash_ready_20260913/measurements/{d}_bfloat16_full_mse50_part{w}.json'
   if not p.exists() or not read(p).get('complete'):break
   data+=read(p)['methods']['probe']
  if len(data)!=128 or not fit.exists():continue
  m=metrics(data,'acceptance_lengths');summary=read(fit)
  row={'fit':f['id'],'task':d,**m,'fit_seconds':summary['training_seconds'],'fit_gpu_hours':summary['training_gpu_hours']}
  base=read(E/'dflash_transformers_20260912/results/rerun_table.json')
  for name in ['native','ar']:
   ref=next(x for x in base if x['domain']==d and x['method']==name and x['complete'])
   row.update({f'mean_tps_speedup_vs_{name}':m['mean_tps']/ref['tokens_per_second'],f'latency_speedup_vs_{name}':ref['request_seconds']/m['request_seconds']})
  old=[]
  for w in range(8):
   p=E/f'dflash_reconstruction_20260913/measurements/{d}_bfloat16_full_reconstruction_32_part{w}.json'
   if not p.exists() or not read(p).get('complete'):break
   old+=read(p)['methods']['probe']
  row['old_comparators']={'32_positions':metrics(old,'acceptance_lengths')} if len(old)==128 else {}
  rows.append(row)
for f in manifest['fits']:
 if f['family']!='t4':continue
 root=R/'results/node09/dflash_mse50_20260914/t4';fit=root/'fits/mse/summary.json'
 if not fit.exists():continue
 summary=read(fit)
 if summary.get('preflight') or summary.get('steps')!=512:continue
 def t4metrics(data,task):
  selected=[x for x in data if x['task']==task]
  if len(selected)!=128:return None
  return metrics([{'id':x['id'],'output_ids':x['output'],'seconds':x['mapped_seconds'],'lengths':x['acceptance']} for x in selected],'lengths')
 for task in f['tasks']:
  p=root/'measurements'/f'mse_{task}.json'
  if not p.exists():continue
  m=t4metrics(read(p),task)
  if m is None:continue
  row={'fit':f['id'],'task':task,**m,'fit_seconds':summary['seconds'],'fit_gpu_hours':summary['seconds']/3600,'old_comparators':{}}
  for name in ['ar','native','mse']:
   p=E/'dflash_phase2_20260913/t4/measurements'/f'{name}.json'
   if not p.exists():continue
   ref=t4metrics(read(p),task)
   if ref is None:continue
   if name=='mse':row['old_comparators']['32_positions']=ref
   else:row.update({f'mean_tps_speedup_vs_{name}':m['mean_tps']/ref['mean_tps'],f'latency_speedup_vs_{name}':ref['request_seconds']/m['request_seconds']})
  rows.append(row)
(R/'results').mkdir(exist_ok=True)
(R/'results/table.json').write_text(json.dumps(rows,indent=2)+'\n')
lines=['# MSE 50% coverage results','','Only complete 128-prompt cohorts are included. Mean-TPS speedup and summed-latency speedup are distinct measurements. Different output lengths can affect latency ratios. No unmeasured result is inferred.','','| Fit | Workload | Mean TPS | Aggregate TPS | × native (mean TPS) | Gain vs native | × native (latency) | Acceptance | Fit min | GPU h |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for x in rows:
 speed=x.get('mean_tps_speedup_vs_native');lat=x.get('latency_speedup_vs_native')
 vals=[x['fit'],x['task'],f"{x['mean_tps']:.2f}",f"{x['aggregate_tps']:.2f}",f'{speed:.4f}' if speed else 'unavailable',f'{100*(speed-1):+.2f}%' if speed else 'unavailable',f'{lat:.4f}' if lat else 'unavailable',f"{x['acceptance']:.3f}",f"{x['fit_seconds']/60:.2f}",f"{x['fit_gpu_hours']:.4f}"]
 lines.append('| '+' | '.join(vals)+' |')
if not rows:lines+=['','No completed rerun evaluation yet.']
lines+=['','## Matched previous MSE comparisons','','| Fit | Workload | Previous variant | Previous mean TPS | 50% mean TPS | 50% / previous | Previous acceptance | 50% acceptance |','|---|---|---|---:|---:|---:|---:|---:|']
for x in rows:
 for name,old in x.get('old_comparators',{}).items():
  if old is None:continue
  lines.append(f"| {x['fit']} | {x['task']} | {name} | {old['mean_tps']:.2f} | {x['mean_tps']:.2f} | {x['mean_tps']/old['mean_tps']:.4f}× | {old['acceptance']:.3f} | {x['acceptance']:.3f} |")
lines+=['','## Shared feature extraction cost','','One cache serves multiple fits; do not charge it once per fit. Times below are extraction and persistence wall time for one GPU, excluding fitting.','','| Cache | Examples | Seconds | GPU hours |','|---|---:|---:|---:|']
for node in ['node08','node09']:
 root=R/'results'/node/'dflash_mse50_20260914'
 for p in list(root.glob('cache/**/worker_0.json'))+list(root.glob('paired/*/summary.json')):
  d=read(p)
  if not d.get('complete',p.parent.name in ['math','kicad','nanocoder']):continue
  sec=d.get('seconds',d.get('wall_seconds_this_attempt'));n=d['examples']
  if sec is not None:lines.append(f'| {p.parent.name} | {n} | {sec:.2f} | {sec/3600:.4f} |')
(R/'results/table.md').write_text('\n'.join(lines)+'\n');print(len(rows),'completed workload comparisons')
