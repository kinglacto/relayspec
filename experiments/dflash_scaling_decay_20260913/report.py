from pathlib import Path
import json,csv,re,collections
R=Path(__file__).resolve().parent
baseline={(x['domain'],x['method']):x for x in json.loads((R.parent/'dflash_transformers_20260912/results/rerun_table.json').read_text())}
out=[]
for x in json.loads((R.parent/'dflash_decay32_20260912/results/table.json').read_text()):
 if x['architecture'] in ['maps_full','body_r128'] and x['prompts']==128:
  out.append(dict(x,examples=4096,anchors=32,reused=True))
data=collections.defaultdict(list)
for p in (R/'measurements').glob('*.json'):
 x=json.loads(p.read_text())
 for method,rows in x['methods'].items():
  k,n,a=re.fullmatch(r'scale_ce_(maps_full|body_r128)_n(\d+)_a(\d+)',method).groups()
  data[x['domain'],k,int(n),int(a)].extend(rows)
for (d,k,n,a),rows in sorted(data.items()):
 assert len({x['group_id'] for x in rows})==len(rows)
 if len(rows)!=128:continue
 t=json.loads((R/'modules'/f'{d}_n{n}_a{a}'/k/'summary.json').read_text())
 v=sum(len(x['output_ids'])/x['seconds'] for x in rows)/128
 lengths=[v for x in rows for v in x['acceptance_lengths']]
 out.append(dict(domain=d,architecture=k,prompts=128,mean_rollout_tps=v,speedup_pct_vs_native=100*(v/baseline[d,'native']['tokens_per_second']-1),speedup_pct_vs_ar=100*(v/baseline[d,'ar']['tokens_per_second']-1),speedup_pct_vs_auf=None,acceptance_length=sum(lengths)/len(lengths),parameters=t['trainable_parameters'],training_seconds=t['training_seconds'],training_gpu_hours=t['training_gpu_hours'],examples=n,anchors=a,reused=False))
(R/'results').mkdir(exist_ok=True)
(R/'results/table.json').write_text(json.dumps(out,indent=2))
if out:
 with (R/'results/table.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print(f'{len(out)}/48 complete cells')
