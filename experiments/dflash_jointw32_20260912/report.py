from pathlib import Path
import json,csv,collections
R=Path(__file__).resolve().parent
baseline={(x['domain'],x['method']):x for x in json.loads((R.parent/'dflash_transformers_20260912/results/rerun_table.json').read_text())}
data=collections.defaultdict(list)
for p in (R/'measurements').glob('*json'):
 x=json.loads(p.read_text())
 for method,rows in x['methods'].items():data[x['domain'],method.removeprefix('joint32_')].extend(rows)
out=[]
for (d,k),rows in sorted(data.items()):
 assert len({x['group_id'] for x in rows})==len(rows)
 tps=sum(len(x['output_ids'])/x['seconds'] for x in rows)/len(rows);lengths=[v for x in rows for v in x['acceptance_lengths']]
 train=json.loads((R/'modules'/f'{d}_{k}'/k/'summary.json').read_text());complete=len(rows)==128
 out.append(dict(domain=d,architecture=k,prompts=len(rows),mean_rollout_tps=tps,speedup_pct_vs_native=100*(tps/baseline[d,'native']['tokens_per_second']-1) if complete else None,speedup_pct_vs_ar=100*(tps/baseline[d,'ar']['tokens_per_second']-1) if complete else None,speedup_pct_vs_auf=100*(tps/baseline[d,k]['tokens_per_second']-1) if complete and baseline.get((d,k),{}).get('complete') else None,acceptance_length=sum(lengths)/len(lengths),parameters=train['trainable_parameters'],training_seconds=train['training_seconds'],training_gpu_hours=train['training_gpu_hours']))
(R/'results').mkdir(exist_ok=True);(R/'results/table.json').write_text(json.dumps(out,indent=2))
if out:
 with (R/'results/table.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
print(json.dumps(out,indent=2))

lines=['| Domain | Architecture | Prompts | Mean TPS | vs native (%) | vs AR (%) | Acceptance | Params | Fit seconds |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for x in out:
 fmt=lambda v:'pending' if v is None else f'{v:+.1f}%'
 lines.append(f"| {x['domain']} | {x['architecture']} | {x['prompts']} | {x['mean_rollout_tps']:.2f} | {fmt(x['speedup_pct_vs_native'])} | {fmt(x['speedup_pct_vs_ar'])} | {x['acceptance_length']:.3f} | {x['parameters']:,} | {x['training_seconds']:.1f} |")
text='\n'.join(lines)+'\n'
(R/'results/table.md').write_text(text)
log=R.parents[1]/'experiment_logs'/('2026-09-12_'+R.name.removeprefix('dflash_').removesuffix('_20260912')+'.md')
log.write_text((R/'README.md').read_text()+'\n## Recorded results\n\n'+text)
