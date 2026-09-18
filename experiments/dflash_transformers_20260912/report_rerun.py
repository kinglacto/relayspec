"""Aggregate synchronized request timing; no token agreement or length validity tests."""
from pathlib import Path
import json,csv,collections
R=Path(__file__).resolve().parent;out=R/'results';out.mkdir(exist_ok=True)
manifest={(x['domain'],x['variant']):x for x in json.loads((R/'assets/manifest.json').read_text())}
data=collections.defaultdict(list)
for p in (R/'measurements').glob('*_full_rerun_*_part*.json'):
 x=json.loads(p.read_text())
 for method,rows in x['methods'].items():data[x['domain'],method].extend(rows)
results=[]
for (domain,method),rows in data.items():
 # Prompt coverage is completion tracking, not an output-validity check.
 assert len({x['group_id'] for x in rows})==len(rows),(domain,method,'duplicate prompt record')
 seconds=sum(x['seconds'] for x in rows);tokens=sum(len(x['output_ids']) for x in rows)
 acceptance=[v for x in rows for v in x['acceptance_lengths']]
 train=manifest.get((domain,method),{}).get('train',{})
 results.append(dict(domain=domain,method=method,prompts=len(rows),complete=len(rows)==128,generated_tokens=tokens,request_seconds=seconds,tokens_per_second=sum(len(x['output_ids'])/x['seconds'] for x in rows)/len(rows),aggregate_tokens_per_second=tokens/seconds,mean_acceptance_length=sum(acceptance)/len(acceptance) if acceptance else None,trainable_parameters=train.get('trainable_parameters',0),original_fit_seconds=train.get('training_seconds',0),original_fit_gpu_hours=train.get('training_gpu_hours',0)))
index={(x['domain'],x['method']):x for x in results}
for x in results:
 for baseline in ['ar','native']:
  b=index.get((x['domain'],baseline))
  ok=x['complete'] and b and b['complete']
  x['tps_speedup_vs_'+baseline]=x['tokens_per_second']/b['tokens_per_second'] if ok else None
  x['latency_speedup_vs_'+baseline]=b['request_seconds']/x['request_seconds'] if ok else None
order=['ar','native','maps_full','fusion_delta','body_r128','maps_r28','maps_r56','maps_r128']
results.sort(key=lambda x:(['math','kicad','nanocoder'].index(x['domain']),order.index(x['method'])))
(out/'rerun_table.json').write_text(json.dumps(results,indent=2))
if results:
 with (out/'rerun_table.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
lines=['# Transformers evaluation rerun','', 'Evaluation only, using existing checkpoints. Speedup columns are ratios of mean per-rollout tokens/s against fresh Transformers controls. Each prompt has equal weight: mean TPS = (1/n) sum_i (generated_tokens_i / seconds_i). Aggregate TPS and request-latency ratios are retained only as secondary CSV fields. Output agreement and output-length validity were not checked; these are observed generation-performance comparisons, not a claim of bitwise-identical outputs.','', '| Domain | Method | Prompts | Tokens/s | vs AR (%) | vs native (%) | Acceptance length | Trainable params | Original fit (s) |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
def fmt(v):return f'{100*(v-1):+.1f}%' if v is not None else 'pending'
for x in results:
 tau=f"{x['mean_acceptance_length']:.3f}" if x['mean_acceptance_length'] is not None and x['method']!='ar' else '—'
 lines.append(f"| {x['domain']} | {x['method']} | {x['prompts']} | {x['tokens_per_second']:.2f} | {fmt(x['tps_speedup_vs_ar'])} | {fmt(x['tps_speedup_vs_native'])} | {tau} | {x['trainable_parameters']:,} | {x['original_fit_seconds']:.1f} |")
lines+=['','Acceptance length is the upstream mean number of produced tokens per verification step, including the bonus token. The first prefill token is excluded. Fit times belong to the original checkpoint training and are not costs of this evaluation rerun.','']
(out/'rerun_table.md').write_text('\n'.join(lines));print('\n'.join(lines))
