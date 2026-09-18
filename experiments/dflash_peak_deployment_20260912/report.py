from pathlib import Path
import json,csv,statistics
R=Path(__file__).resolve().parent;out=[]
for p in (R/'measurements').glob('*_full_*_c*.json'):
 x=json.loads(p.read_text());rows=x['rows'];counts={k:v-x['before']['counts'].get(k,0) for k,v in x['after']['counts'].items() if isinstance(v,(int,float))};drafts=counts.get('num_drafts',0);accepted=counts.get('num_accepted_tokens',0)
 out.append(dict(trial=x['trial'],concurrency=x['concurrency'],policy=x['route_policy'],method=x['mode'],requests=len(rows),mean_request_tps=statistics.mean(len(r['output_ids'])/r['seconds'] for r in rows),aggregate_serving_tps=sum(len(r['output_ids']) for r in rows)/x['elapsed_seconds'],wall_seconds=x['elapsed_seconds'],mean_latency_seconds=statistics.mean(r['seconds'] for r in rows),mean_ttft_seconds=statistics.mean(r['ttft_seconds'] for r in rows),mean_tpot_seconds=statistics.mean(r['tpot_seconds'] for r in rows),acceptance=1+accepted/drafts if drafts else None,router_accuracy=json.loads((R/'results/workload.json').read_text())[x['route_policy']]['accuracy'],router_fit_seconds=json.loads((R/'results/router.json').read_text())['training_seconds_cpu']))
index={(x['trial'],x['concurrency'],x['policy'],x['method']):x for x in out}
for x in out:
 for control in ['ar','native']:
  b=index.get((x['trial'],x['concurrency'],x['policy'],control));x['mean_tps_gain_pct_vs_'+control]=100*(x['mean_request_tps']/b['mean_request_tps']-1) if b else None
(R/'results/table.json').write_text(json.dumps(out,indent=2))
if out:
 with (R/'results/table.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
print(json.dumps(out,indent=2))
