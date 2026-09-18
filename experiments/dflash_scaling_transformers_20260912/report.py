from pathlib import Path
import json,csv,collections,re
R=Path(__file__).resolve().parent;baseline={(x['domain'],x['method']):x for x in json.loads((R.parent/'dflash_transformers_20260912/results/rerun_table.json').read_text())}
manifest={(x['domain'],x['examples'],x['anchors']):x for x in json.loads((R/'setup/mapper_manifest.json').read_text())} if (R/'setup/mapper_manifest.json').exists() else {}
data=collections.defaultdict(list)
for p in (R/'measurements').glob('*json'):
 x=json.loads(p.read_text())
 for method,rows in x['methods'].items():
  match=re.fullmatch(r'scale_(maps|body)_n(\d+)_a(\d+)',method)
  if match is None:continue  # Collector also backs up the separate CE study.
  k,n,a=match.groups();data[x['domain'],k,int(n),int(a)].extend(rows)
output=[]
for d in ['math','kicad','nanocoder']:
 for k,old in [('maps','maps_full'),('body','body_r128')]:
  b=baseline[d,old];output.append(dict(domain=d,architecture=k,examples=4096,anchors=32,prompts=128,mean_rollout_tps=b['tokens_per_second'],speedup_pct_vs_native=100*(b['tps_speedup_vs_native']-1),acceptance=b['mean_acceptance_length'],training_seconds=b['original_fit_seconds'],training_gpu_hours=b['original_fit_gpu_hours'],parameters=b['trainable_parameters'],reused=True))
for (d,k,n,a),rows in sorted(data.items()):
 assert len({x['group_id'] for x in rows})==len(rows)
 if len(rows)!=128:continue
 if k=='maps':
  if (d,n,a) not in manifest:continue
  train=manifest[d,n,a]['train']
 else:train=json.loads((R/'modules'/f'{d}_n{n}_a{a}'/'body_r128/summary.json').read_text())
 lengths=[v for x in rows for v in x['acceptance_lengths']];tps=sum(len(x['output_ids'])/x['seconds'] for x in rows)/128
 output.append(dict(domain=d,architecture=k,examples=n,anchors=a,prompts=128,mean_rollout_tps=tps,speedup_pct_vs_native=100*(tps/baseline[d,'native']['tokens_per_second']-1),acceptance=sum(lengths)/len(lengths),training_seconds=train['training_seconds'],training_gpu_hours=train['training_gpu_hours'],parameters=train['trainable_parameters'],reused=False))
for x in output:
 x['pareto']=not any(y['domain']==x['domain'] and y['training_gpu_hours']<=x['training_gpu_hours'] and y['mean_rollout_tps']>=x['mean_rollout_tps'] and (y['training_gpu_hours']<x['training_gpu_hours'] or y['mean_rollout_tps']>x['mean_rollout_tps']) for y in output)
(R/'results').mkdir(exist_ok=True);(R/'results/table.json').write_text(json.dumps(output,indent=2))
with (R/'results/table.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=output[0]);w.writeheader();w.writerows(output)
try:
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 for cost in ['training_seconds','training_gpu_hours']:
  fig,axs=plt.subplots(1,3,figsize=(14,4))
  for ax,d in zip(axs,['math','kicad','nanocoder']):
   for k in ['maps','body']:
    rows=[x for x in output if x['domain']==d and x['architecture']==k];ax.scatter([x[cost] for x in rows],[x['speedup_pct_vs_native'] for x in rows],label=k)
    for x in rows:ax.annotate(f"{x['examples']}/{x['anchors']}",(x[cost],x['speedup_pct_vs_native']),fontsize=5)
   ax.set(title=d,xlabel=cost,ylabel='Mean rollout TPS gain vs native (%)');ax.legend()
  fig.tight_layout();fig.savefig(R/'results'/f'pareto_{cost}.pdf');plt.close(fig)
except ImportError:pass
print('Complete reported cells',len(output),'/48')
