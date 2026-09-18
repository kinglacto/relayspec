from common import *
import statistics
base=json.loads((ROOT/'experiments/dflash_transformers_20260912/results/rerun_table.json').read_text());rows=[]
for d in ['math','kicad','nanocoder']:
 fit=R/f'modules/{d}/summary.json';data=[];complete=True
 for w in range(8):
  p=R/f'measurements/{d}_bfloat16_full_reconstruction_32_part{w}.json'
  if not p.exists():complete=False;continue
  x=json.loads(p.read_text());complete &= x['complete'];data+=x['methods'].get('probe',[])
 if not complete or len(data)!=128 or not fit.exists():continue
 assert len({x['group_id'] for x in data})==128
 summary=json.loads(fit.read_text());tps=statistics.mean(len(x['output_ids'])/x['seconds'] for x in data);native=next(x for x in base if x['domain']==d and x['method']=='native');auf=next(x for x in base if x['domain']==d and x['method']=='maps_full');ar=next(x for x in base if x['domain']==d and x['method']=='ar')
 accept=[v for x in data for v in x['acceptance_lengths']]
 rows.append(dict(domain=d,prompts=128,mean_rollout_tps=tps,speedup_pct_vs_native=100*(tps/native['tokens_per_second']-1),speedup_pct_vs_auf=100*(tps/auf['tokens_per_second']-1),speedup_vs_ar=tps/ar['tokens_per_second'],acceptance=statistics.mean(accept),training_seconds=summary['training_seconds'],training_gpu_hours=summary['training_gpu_hours'],parameters=summary['trainable_parameters']))
put(R/'results/table.json',rows)
log=ROOT/'experiment_logs/2026-09-13_dflash_reconstruction.md'
s=log.read_text() if log.exists() else '# Five-W reconstruction loss\n'
s=s.split('## Results')[0]+'## Results\n\n| Domain | Mean TPS | Gain vs native | Gain vs AUF | × AR | Acceptance | Params | Fit min | Fit GPU h |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
for d in ['math','kicad','nanocoder']:
 x=next((x for x in rows if x['domain']==d),None)
 if x:s+=f"| {d} | {x['mean_rollout_tps']:.2f} | {x['speedup_pct_vs_native']:+.2f}% | {x['speedup_pct_vs_auf']:+.2f}% | {x['speedup_vs_ar']:.3f} | {x['acceptance']:.3f} | {x['parameters']:,} | {x['training_seconds']/60:.2f} | {x['training_gpu_hours']:.4f} |\n"
 else:s+=f'| {d} | Pending | | | | | 32,768,000 | | |\n'
log.write_text(s);print(s[s.index('## Results'):])
