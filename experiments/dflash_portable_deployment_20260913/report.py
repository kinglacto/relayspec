"""Serving comparisons keyed by hardware, capacity, policy and exact request order."""
from pathlib import Path
import json, hashlib, statistics, re
R=Path(__file__).resolve().parent;root=R.parents[1]
out=[]
for family in ['dflash_peak_deployment_20260912',R.name]:
 for path in (R.parent/family/'measurements').glob('*_full_*json'):
  x=json.loads(path.read_text())
  if not x.get('complete') or x.get('jit_events_during_measurement')!=0:continue
  rows=x['rows'];size='qwen8b' if 'qwen8b' in x['trial'] else 'qwen4b'
  assert len(rows)==(256 if size=='qwen8b' else 384)
  assert len({r['group_id'] for r in rows})==len(rows)
  scheduler=x['after']['resolved_configuration']['scheduler']
  match=re.search(r"max_num_seqs[\"']?\s*[:=]\s*(\d+)",scheduler);assert match,scheduler
  capacity=int(match[1]);counts={k:v-x['before']['counts'].get(k,0) for k,v in x['after']['counts'].items() if isinstance(v,(float,int))}
  cohort=hashlib.sha256(json.dumps([(r['group_id'],r['selected_domain']) for r in rows]).encode()).hexdigest()
  worker=x['after']['worker'][0]
  out.append(dict(file=str(path.relative_to(root)),trial=x['trial'],size=size,
   device=worker['device'],policy=x['route_policy'],concurrency=x['concurrency'],capacity=capacity,
   cohort_sha256=cohort,method=x['mode'],requests=len(rows),
   mean_request_tps=statistics.mean(len(r['output_ids'])/r['seconds'] for r in rows),
   aggregate_serving_tps=sum(len(r['output_ids']) for r in rows)/x['elapsed_seconds'],
   workload_seconds=x['elapsed_seconds'],mean_latency_seconds=statistics.mean(r['seconds'] for r in rows),
   mean_ttft_seconds=statistics.mean(r['ttft_seconds'] for r in rows),
   mean_tpot_seconds=statistics.mean(r['tpot_seconds'] for r in rows),
   acceptance=1+counts.get('num_accepted_tokens',0)/counts['num_drafts'] if counts.get('num_drafts') else None,
   allocated_bytes=worker['allocated_bytes'],reserved_bytes=worker['reserved_bytes']))
def key(x):return tuple(x[k] for k in ['size','device','policy','concurrency','capacity','cohort_sha256'])
for x in out:
 for control in ['ar','native']:
  matches=[b for b in out if key(b)==key(x) and b['method']==control]
  assert len(matches)<=1,('Repeated controls require explicit trial selection',matches)
  x['gain_pct_vs_'+control]=100*(x['mean_request_tps']/matches[0]['mean_request_tps']-1) if matches else None
(R/'results').mkdir(exist_ok=True)
(R/'results/comparison.json').write_text(json.dumps(out,indent=2))
print(len(out),'complete serving rows; unmatched denominators stay null')
