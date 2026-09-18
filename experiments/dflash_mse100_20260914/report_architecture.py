"""Complete-cohort reporting for selected T1 architectures and native EAGLE-3."""
import json,statistics
from pathlib import Path
R=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
manifest=read(R/'architecture_manifest.json');half=read(R.parent/'dflash_mse50_20260914/results/table.json')
rows=[];status=[];training=[]
def measured(name,task,node,data,fit=None,eagle=False):
 assert data['complete'] and len(data['rows'])==128
 xs=data['rows'];ids=sorted(x['id'] for x in xs);assert len(set(ids))==128
 ref=next(x for x in half if x['fit']=='T1_mse50_n8192_e3_lr0.001' and x['task']==task)
 assert ids==ref['cohort_ids']
 sec=sum(x['seconds'] for x in xs);tokens=sum(len(x['output_ids']) for x in xs)
 assert all(x['seconds']>0 for x in xs)
 tps=statistics.mean(len(x['output_ids'])/x['seconds'] for x in xs)
 if eagle:
  steps=sum(x['verification_steps'] for x in xs)
  acceptance=tokens/steps
  raw_acceptance=sum(x['accepted_tokens_upstream'] for x in xs)/steps
 else:
  lengths=[z for x in xs for z in x['emitted_lengths']];assert lengths
  acceptance=statistics.mean(lengths);raw_acceptance=None
 row={'cell':name,'task':task,'node':node,'prompts':128,'tokens':tokens,'mean_tps':tps,'aggregate_tps':tokens/sec,'request_seconds':sec,'acceptance':acceptance,'eagle_upstream_emitted_per_verification':raw_acceptance,'fit_minutes':fit['training_seconds']/60 if fit else None,'fit_gpu_hours':fit['training_gpu_hours'] if fit else None,'cohort_ids':ids}
 for base in ['native','ar']:
  reference_path=R/'results/node08/dflash_phase2_20260913/measurements'/f'T1_{base}_{task}_part0.json'
  if reference_path.exists():
   reference=read(reference_path);expected={x['id']:x['output_ids'] for x in reference['rows']}
   row['exact_vs_'+base]=sum(x['output_ids']==expected[x['id']] for x in xs)
  row['speedup_vs_'+base]=tps/ref['mean_tps']*ref['mean_tps_speedup_vs_'+base]
  row['latency_speedup_vs_'+base]=ref['request_seconds']/sec*ref['latency_speedup_vs_'+base]
 rows.append(row)
for f in manifest['fits']:
 root=R/'results'/f['node']/'dflash_phase2_20260913';p=root/'runs'/f['cell']/'summary.json';fit=read(p) if p.exists() else None
 if fit:
  assert fit['complete'] and not fit['preflight_only'] and fit['examples']==8192 and fit['updates']==3072
  training.append({'cell':f['cell'],'node':f['node'],**{k:fit.get(k) for k in ['examples','updates','trainable_parameters','training_seconds','training_gpu_hours','model_setup_seconds','interface_initialization_seconds','export_seconds','peak_gpu_bytes']}})
 done=[]
 for task in f['tasks']:
  eval_node=f.get('eval_node',f['node']);p=R/'results'/eval_node/'dflash_phase2_20260913/measurements'/f"{f['cell']}_{task}_part0.json"
  if fit and p.exists() and read(p).get('complete'):
   measured(f['cell'],task,eval_node,read(p),fit);done.append(task)
 status.append({'cell':f['cell'],'training_complete':bool(fit),'evaluation_tasks_complete':done,'evaluation_tasks_required':f['tasks']})
for task in ['math','gsm','code','chat']:
 p=R/'results/node09/dflash_phase2_20260913/t1_eagle/measurements'/f'{task}.json'
 if p.exists() and read(p).get('complete'):measured('T1_native_EAGLE3',task,'node09',read(p),eagle=True)
# Reuse the main five-W fits in the architecture comparison; these are not new runs.
search_roots=[R/'results'/node/'dflash_phase2_20260913' for node in ['node08','node09']]
search_roots += [R.parent/'dflash_mse50_20260914/results'/node/'dflash_phase2_20260913' for node in ['node08','node09']]
search_roots += [R.parent/'dflash_phase2_20260913/results'/node for node in ['node08','node09']]
search_roots += [R.parent/'dflash_phase2_20260913']
for name in ['T1_sweep_auf_n8192_a32_e3','T1_sweep_decay7_n8192_a32_e3','T1_mse50_n8192_e3_lr0.001','T1_mse100_n8192_e3_lr0.001']:
 p=next(root/'runs'/name/'summary.json' for root in search_roots if (root/'runs'/name/'summary.json').exists())
 fit=read(p);assert fit['complete'] and fit['examples']==8192 and fit['updates']==3072
 training.append({'cell':name,**{k:fit.get(k) for k in ['examples','updates','trainable_parameters','training_seconds','training_gpu_hours','model_setup_seconds','interface_initialization_seconds','export_seconds','peak_gpu_bytes']}})
 for task in ['math','gsm','code','chat']:
  config=next((v for v in read(R/'manifest.json')['fits'] if v['id']==name),{})
  workers=config.get('eval_workers',{}).get(task,1)
  if workers>1:
   data={'complete':True,'rows':[]};nodes=set()
   for w in range(workers):
    wn=config['eval_worker_nodes'][task][str(w)];nodes.add(wn)
    part=read(R/'results'/wn/'dflash_phase2_20260913/measurements'/f'{name}_{task}_part{w}.json')
    assert part['complete'] and not part['preflight'];data['rows']+=part['rows']
   node='+'.join(sorted(nodes))
  else:
   p=next(root/'measurements'/f'{name}_{task}_part0.json' for root in search_roots if (root/'measurements'/f'{name}_{task}_part0.json').exists() and read(root/'measurements'/f'{name}_{task}_part0.json').get('complete') and len(read(root/'measurements'/f'{name}_{task}_part0.json')['rows'])==128)
   node=next((part for part in p.parts if part in ['node08','node09']),'recorded source');data=read(p)
  measured(name,task,node,data,fit)
 status.append({'cell':name,'training_complete':True,'evaluation_tasks_complete':['math','gsm','code','chat'],'evaluation_tasks_required':['math','gsm','code','chat'],'reused':True})
for task in ['math','gsm','code','chat']:
 p=R/'results/node08/dflash_phase2_20260913/measurements'/f'T1_native_{task}_part0.json'
 measured('T1_native_DFlash',task,'node08',read(p))
task_order={'math':0,'gsm':1,'code':2,'chat':3}
rows.sort(key=lambda x:(task_order[x['task']],-x['speedup_vs_native']))
out=R/'results';(out/'architecture.json').write_text(json.dumps({'rows':rows,'status':status,'training':training},indent=2)+'\n')
lines=['# Selected T1 architecture results','','Five-W AUF, decay CE, MSE50 and MSE100 reuse the completed 8k/three-epoch fits. Native DFlash is the 1× reference. Rows are grouped by task and sorted by native TPS ratio, highest first. MSE uses LR 1e-3; AUF/decay uses LR 1e-4. These are recipe comparisons, not a matched-learning-rate loss comparison.','','Only complete 128-prompt cohorts appear. All rows use the base Qwen3-8B target. Source-drafter interfaces and native-drafter body controls are different backbones. Ratios use the matching previously measured native/AR controls; separate timing passes and BF16 execution differences remain qualifications. AR columns are observed TPS ratios, not certified identical-output speedups; see the full saved-output audit. Native-relative output agreement is reported explicitly.','','| Cell | Task | TPS | × native | AR TPS ratio | Latency speedup × native | Emitted / verification | Fit min | Exact/native | Exact/AR |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
labels={'T1_sweep_auf_n8192_a32_e3':'Five-W — AUF','T1_sweep_decay7_n8192_a32_e3':'Five-W — decay CE','T1_mse50_n8192_e3_lr0.001':'Five-W — MSE50','T1_mse100_n8192_e3_lr0.001':'Five-W — MSE100','T1_native_DFlash':'Native DFlash (reference)'}
for x in rows:
 fields=[labels.get(x['cell'],x['cell']),x['task']]+[f"{x[k]:.4f}" for k in ['mean_tps','speedup_vs_native','speedup_vs_ar','latency_speedup_vs_native','acceptance']]+[f"{x['fit_minutes']:.2f}" if x['fit_minutes'] is not None else ('no fit' if x['cell']=='T1_native_DFlash' else 'external checkpoint')]
 fields += [str(x.get('exact_vs_native','pending')),str(x.get('exact_vs_ar','pending'))]
 lines.append('| '+' | '.join(fields)+' |')
if not rows:lines+=['','No complete architecture/EAGLE cohorts yet.']
lines+=['','EAGLE uses its pinned Transformers tree implementation. Its emitted/verification metric uses reported EOS/cap-trimmed tokens divided by upstream verification steps. Raw upstream acceptance is retained separately in JSON; all overshoot work remains timed. External pretraining cost is unknown. DFlash acceptance includes the correction/bonus token.']
lines+=['','Fit costs below exclude feature extraction and inference. GPU-hours are summed device time for each fit; peak memory is the reported peak GPU allocation, not summed across devices. Setup and export are listed separately.','','| Cell | Trainable parameters | Fit min | Fit GPU-hours | Setup s | Interface init s | Export s | Peak GiB |','|---|---:|---:|---:|---:|---:|---:|---:|']
for t in training:
 def fmt(key,scale=1):return f"{t[key]/scale:.2f}" if t.get(key) is not None else 'not recorded'
 fields=[t['cell'],f"{t['trainable_parameters']:,}" if t.get('trainable_parameters') is not None else 'not recorded',fmt('training_seconds',60),fmt('training_gpu_hours'),fmt('model_setup_seconds'),fmt('interface_initialization_seconds'),fmt('export_seconds'),fmt('peak_gpu_bytes',2**30)]
 lines.append('| '+' | '.join(fields)+' |')
lines+=['','| Cell | Training complete | Completed eval tasks |','|---|---|---|']
for s in status:lines.append('| '+s['cell']+' | '+str(s['training_complete'])+' | '+(', '.join(s['evaluation_tasks_complete']) or 'pending')+' |')
(out/'architecture.md').write_text('\n'.join(lines)+'\n');print(len(rows),'complete cohorts;',sum(s['training_complete'] for s in status),'of',len(status),'fits complete')
