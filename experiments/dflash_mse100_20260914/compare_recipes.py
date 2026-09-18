"""T1 4k/8k recipe comparison; all four workloads required before ranking."""
import json,math,statistics
from pathlib import Path
R=Path(__file__).resolve().parent;E=R.parent;P=E/'dflash_phase2_20260913'
read=lambda p:json.loads(p.read_text())
tasks=['math','gsm','code','chat'];out=[]
for n in [4096,8192]:
 for label,cell in [('AUF',f'T1_sweep_auf_n{n}_a32_e3'),('DFlash decay CE',f'T1_sweep_decay7_n{n}_a32_e3')]:
  row={'recipe':label,'examples':n,'lr':1e-4,'tasks':{},'fit':cell}
  for task in tasks:
   remote=R/f'results/node08/dflash_phase2_20260913/measurements/{cell}_{task}_part0.json'
   remote9=R/f'results/node09/dflash_phase2_20260913/measurements/{cell}_{task}_part0.json'
   local=P/f'measurements/{cell}_{task}_part0.json';p=next((x for x in [remote,remote9,local] if x.exists()),local)
   if not p.exists():continue
   d=read(p)
   if not d.get('complete') or len(d['rows'])!=128:continue
   rows=d['rows'];native=read(P/f'measurements/T1_native_{task}_part0.json')['rows']
   ids=lambda x:sorted(str(z['id']) for z in x)
   assert ids(rows)==ids(native) and len(set(ids(rows)))==128
   mean=lambda x:statistics.mean(len(z['output_ids'])/z['seconds'] for z in x)
   lengths=[a for z in rows for a in z['emitted_lengths']]
   row['tasks'][task]={'speedup':mean(rows)/mean(native),'acceptance':statistics.mean(lengths)}
  for p in [R/f'results/node08/dflash_phase2_20260913/runs/{cell}/summary.json',P/f'runs/{cell}/summary.json']:
   if p.exists():row['fit_seconds']=read(p)['training_seconds'];break
  out.append(row)
 for fraction in [50,100]:
  cell=f'T1_mse{fraction}_n{n}_e3_lr0.001';p=E/f'dflash_mse{fraction}_20260914/results/table.json'
  row={'recipe':f'MSE {fraction}%','examples':n,'lr':1e-3,'tasks':{},'fit':cell}
  for x in read(p) if p.exists() else []:
   if x['fit']==cell:
    row['tasks'][x['task']]={'speedup':x['mean_tps_speedup_vs_native'],'acceptance':x['acceptance']};row['fit_seconds']=x['fit_seconds']
  out.append(row)
for x in out:
 x['complete']=set(x['tasks'])==set(tasks)
 if x['complete']:x['equal_workload_geomean_speedup']=math.exp(sum(math.log(x['tasks'][t]['speedup']) for t in tasks)/4)
lines=['# T1 recipe comparison: 4k and 8k','','Three epochs, frozen draft body, five maps; 128 prompts per workload. AUF and decaying CE use 32 block anchors at LR 1e-4. MSE uses the stated fraction of prompt plus response tokens at LR 1e-3. This compares training recipes, not losses at a common learning rate. Acceptance includes the correction/bonus token.','','Each workload cell is **speedup versus native / pooled accepted length**. The geometric mean weights the four workloads equally; it is a comparison summary, not measured mixed-traffic throughput. Missing cells are pending, never treated as zero.','','| Recipe | Examples | Fit min | Math | GSM8K | Code | Chat | Geomean × native |','|---|---:|---:|---:|---:|---:|---:|---:|']
for x in out:
 values=[x['recipe'],str(x['examples']),f"{x['fit_seconds']/60:.2f}" if 'fit_seconds' in x else 'pending']
 for t in tasks:
  z=x['tasks'].get(t);values.append(f"{z['speedup']:.4f}× / {z['acceptance']:.3f}" if z else 'pending')
 values.append(f"{x['equal_workload_geomean_speedup']:.4f}" if x['complete'] else 'pending');lines.append('| '+' | '.join(values)+' |')
if (R/'selected_recipe.json').exists():
 selected=read(R/'selected_recipe.json')
 assert all(x['complete'] for x in out)
 lines+=['','Selected practical five-map recipe: **MSE50, 8,192 examples, three epochs, LR 1e-3**, final checkpoint. MSE100 gives nearly identical acceptance at about three times the 8k fitting time. Reuse the already completed matching 16k MSE50 result; no new 16k fit is scheduled. The authorized architecture controls retain AUF/decaying CE at LR 1e-4, using the common 8k/three-epoch schedule. Selection on these benchmarks is exploratory, not an independent held-out confirmation.']
else:
 lines+=['','Recipe selection remains pending until the requested comparisons finish. Existing 16k results are excluded from this selection table; no new 16k fit is automatically launched by this script.']
(R/'results/recipe_comparison.md').write_text('\n'.join(lines)+'\n');(R/'results/recipe_comparison.json').write_text(json.dumps(out,indent=2)+'\n');print(sum(x['complete'] for x in out),'of',len(out),'recipes fully evaluated')
