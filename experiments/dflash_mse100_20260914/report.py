"""Matched MSE100/MSE50 reporting from complete, unique 128-prompt cohorts."""
import csv,json,statistics
from pathlib import Path
R=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
manifest=read(R/'manifest.json')
half=read(R.parent/'dflash_mse50_20260914/results/table.json')
rows=[];fits=[]
for f in manifest['fits']:
 node=f.get('eval_node','node09' if f.get('domain')=='kicad' else 'node08');root=R/'results'/node
 if f['family']=='lora':
  p=root/'dflash_mse100_20260914/modules'/f['domain']/'summary.json'
 else:p=root/'dflash_phase2_20260913/runs'/f['id']/'summary.json'
 if not p.exists():continue
 fit=read(p);assert not fit.get('preflight',False)
 assert fit['updates']==f['recipe']['examples']*f['recipe']['epochs']//8
 fits.append({'fit':f['id'],'examples':fit['examples'],'epochs':f['recipe']['epochs'],'updates':fit['updates'],'training_seconds':fit['training_seconds'],'training_gpu_hours':fit['training_gpu_hours']})
 for task in f['tasks']:
  data=[];eval_nodes={node}
  if f['family']=='lora':
   for w in range(4):
    p=root/f'dflash_ready_20260913/measurements/{task}_bfloat16_full_mse100_part{w}.json'
    if not p.exists() or not read(p).get('complete'):break
    data+=read(p)['methods']['probe']
   key='acceptance_lengths'
  else:
   eval_nodes=set()
   for w in range(f.get('eval_workers',{}).get(task,1)):
    wn=f.get('eval_worker_nodes',{}).get(task,{}).get(str(w),node);eval_nodes.add(wn)
    p=R/f'results/{wn}/dflash_phase2_20260913/measurements/{f["id"]}_{task}_part{w}.json'
    if not p.exists() or not read(p).get('complete'):break
    data+=read(p)['rows']
   key='emitted_lengths'
  if len(data)!=128:continue
  ids=sorted(str(x.get('id',x.get('group_id'))) for x in data);assert len(set(ids))==128
  ref=next(x for x in half if x['fit']==f['comparators'][0] and x['task']==task)
  assert ids==ref['cohort_ids'],'Mismatched prompt cohort'
  tokens=sum(len(x['output_ids']) for x in data);sec=sum(x['seconds'] for x in data)
  tps=statistics.mean(len(x['output_ids'])/x['seconds'] for x in data)
  lengths=[v for x in data for v in x[key]];assert lengths
  row={'evaluation_node':'+'.join(sorted(eval_nodes)),'fit':f['id'],'task':task,'prompts':128,'tokens':tokens,'request_seconds':sec,'mean_tps':tps,'aggregate_tps':tokens/sec,'acceptance':statistics.mean(lengths),'mean_tps_vs_mse50':tps/ref['mean_tps'],'latency_speedup_vs_mse50':ref['request_seconds']/sec,'mse50_acceptance':ref['acceptance'],'fit_seconds':fit['training_seconds'],'fit_gpu_hours':fit['training_gpu_hours'],'cohort_ids':ids,'mse50_fit':ref['fit']}
  for name in ['native','ar']:
   row[f'mean_tps_speedup_vs_{name}']=tps/ref['mean_tps']*ref[f'mean_tps_speedup_vs_{name}']
   row[f'latency_speedup_vs_{name}']=ref['request_seconds']/sec*ref[f'latency_speedup_vs_{name}']
  rows.append(row)
(R/'results').mkdir(exist_ok=True)
(R/'results/table.json').write_text(json.dumps(rows,indent=2)+'\n')
(R/'results/training.json').write_text(json.dumps(fits,indent=2)+'\n')
cols=['fit','task','evaluation_node','prompts','tokens','mean_tps','aggregate_tps','mean_tps_speedup_vs_native','latency_speedup_vs_native','mean_tps_speedup_vs_ar','mean_tps_vs_mse50','acceptance','mse50_acceptance','fit_seconds','fit_gpu_hours']
with (R/'results/table.csv').open('w') as out:
 w=csv.DictWriter(out,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
lines=['# Complete-token MSE results','','Only complete 128-prompt cohorts appear below. All comparisons use the same prompt IDs and established MSE50 controls. Mean request TPS and summed-latency ratios are different statistics; output differences can affect latency ratios. Representative checks alone do not prove full-cohort token equivalence. T1 AR ratios are descriptive timing ratios; full standalone AR outputs differ from native DFlash and are not certified identical-output acceleration. The native-relative comparisons have a separate full-output audit.','','| Fit | Task | Mean TPS | × native (TPS) | × native (latency) | Observed AR TPS ratio | × MSE50 (TPS) | Acceptance | MSE50 acceptance | Fit min | GPU h |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for x in rows:
 lines.append('| '+' | '.join([x['fit'],x['task']]+[f'{x[k]:.4f}' for k in ['mean_tps','mean_tps_speedup_vs_native','latency_speedup_vs_native','mean_tps_speedup_vs_ar','mean_tps_vs_mse50','acceptance','mse50_acceptance']]+[f"{x['fit_seconds']/60:.2f}",f"{x['fit_gpu_hours']:.4f}"])+' |')
if not rows:lines+=['','No completed evaluation cohort yet.']
lines+=['','T1 4k MSE100 was evaluated on node09; its MSE50/native controls came from node08. Both use L40S GPUs and the pinned benchmark, but these are separate timing passes, not a repeat-controlled timing comparison. Do not attribute small throughput differences solely to coverage. Acceptance counters and saved output comparisons are reported separately.','','## Training','','| Fit | Examples | Epochs | Updates | Minutes | GPU hours |','|---|---:|---:|---:|---:|---:|']
for x in fits:lines.append(f"| {x['fit']} | {x['examples']} | {x['epochs']} | {x['updates']} | {x['training_seconds']/60:.2f} | {x['training_gpu_hours']:.4f} |")
(R/'results/table.md').write_text('\n'.join(lines)+'\n')
print(len(fits),'completed fits;',len(rows),'completed evaluations')
