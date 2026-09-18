"""Generate complete serving counters and latency tables from frozen paired trials."""
from pathlib import Path
import json
P=Path(__file__).resolve().parent
out=[r'\section{Detailed final serving metrics}\label{app:deploymentmetrics}',r'All entries below use the matched sampled-AUF bank and twelve clients. Inherited mapper fitting: GSM8K 3.83, KiCad 10.51, NanoCoder 4.54 minutes on two GPUs; no additional mapper fitting occurs here. Learned target-router fitting adds 0.944 CPU seconds. Allocator observations include runtime caches/workspaces and are not a weights-only memory comparison. Latency starts after admission. Policy abbreviations E/L denote explicit/learned target selection; N/M denote native/mapped draft.']
rows=[]
for name,label in [('oracle','E'),('learned','L')]:
 d=json.loads((P/f'data/auf_serving_{name}.json').read_text())
 assert d['complete'] and d['exact_requests']==1536
 for r in d['metrics']:rows.append((label+str(r['repeat'])+'/'+('N' if r['mode']=='native' else 'M'),r))
def table(caption,headers,values):
 out.extend([r'\begin{table}[H]\centering\scriptsize',r'\caption{'+caption+r'}',r'\begin{tabular}{l'+'r'*(len(headers)-1)+r'}\toprule',' & '.join(headers)+r'\\\midrule'])
 out.extend(' & '.join(str(c) for c in row)+r'\\' for row in values)
 out.extend([r'\bottomrule\end{tabular}\end{table}'])
table('Exact-output counts and pooled acceptance. Fitting costs are stated above; these are inference measurements.', ['Policy','Output tokens','Accepted','Proposed','Verify steps',r'$\tau$','A/P'],[[k,f"{r['tokens']:,}",f"{r['accepted']:,}",f"{r['proposed']:,}",f"{r['iterations']:,}",f"{r['tau']:.4f}",f"{r['accepted_proposed']:.4f}"] for k,r in rows])
table('Streaming latency percentiles. TTFT/TPOT and routing are milliseconds; request latency is seconds. All three mapper fit times are inherited.', ['Policy','Latency p50/p95','TTFT p50/p95','TPOT p50/p95','Route p50/p95'],[[k]+[f"{r[prefix+'_p50']*scale:.3f} / {r[prefix+'_p95']*scale:.3f}" for prefix,scale in [('seconds',1),('ttft_seconds',1000),('tpot_seconds',1000),('route_seconds',1000)]] for k,r in rows])
table('Workload makespan and allocator snapshot; native/mapped have the same selected-target output count within each pair.', ['Policy','Makespan s','Output tok/s','Allocator GiB'],[[k,f"{r['seconds']:.3f}",f"{r['tokens_per_second']:.2f}",f"{r['allocated_GiB']:.3f}"] for k,r in rows])
# Survival is identical across repeats; verify that instead of silently dropping an observation.
for name in ['oracle','learned']:
 d=json.loads((P/f'data/auf_serving_{name}.json').read_text())
 for mode in ['native','mapped']:
  rr=[r for r in d['metrics'] if r['mode']==mode]
  assert rr[0]['survival']==rr[1]['survival']
  for r in rr:assert abs(1+sum(r['survival'])-r['tau'])<1e-10
surv=[(k,r) for k,r in rows if k.startswith(('E0','L0'))]
table('All fifteen proposal-position survival probabilities. Repetitions have identical counters; one column per policy/mode is shown. Sum of the fifteen probabilities equals draft-only acceptance length.', ['Position']+[k for k,r in surv],[[str(i+1)]+[f"{r['survival'][i]:.5f}" for k,r in surv] for i in range(15)])
vals=[]
for name,label in [('oracle','Explicit'),('learned','Learned')]:
 d=json.loads((P/f'data/auf_serving_{name}.json').read_text())
 for r in d['per_source_domain']:
  if r['mode']=='mapped':vals.append([label+'/'+str(r['repeat']),r['domain'],str(r['requests']),f"{r['latency_speedup']:.4f}"])
table('Per-source-domain sum-latency ratios under contention. Each domain has 128 requests; this is not per-domain aggregate throughput. Mapper fit costs: Math 3.83, KiCad 10.51, NanoCoder 4.54 two-GPU minutes.', ['Policy/repeat','Source','Requests','Native/mapped latency'],vals)
d=json.loads((P/'data/auf_serving_learned.json').read_text())
table('Held-out source-domain confusion counts: columns are selected target. Router fit: 0.944 CPU seconds. Source labels are not expert-quality ground truth.', ['Source','Math','KiCad','NanoCoder'],[[name]+r for name,r in zip(['Math','KiCad','NanoCoder'],d['router']['confusion_matrix'])])
(P/'generated/deployment_metrics.tex').write_text('\n'.join(out)+'\n')
print('Built 6 detailed deployment metric tables.')
