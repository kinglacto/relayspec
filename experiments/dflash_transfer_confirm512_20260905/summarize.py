"""Paired confirmation; no AR extrapolation and no model selection on these data."""
import json, math, subprocess
from pathlib import Path
import numpy as np
R=Path('/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_confirm512_20260905')
P=R.with_name('dflash_transfer_cost_pilot_20260905')
MODES=['native4','native8','naive','mapped']
def read(p): return json.loads(p.read_text())
def rows(p): return [json.loads(s) for s in p.read_text().splitlines()]
def comparison(a,b):
 a=sorted(a,key=lambda x:x['index']);b=sorted(b,key=lambda x:x['index'])
 assert [x['group_id'] for x in a]==[x['group_id'] for x in b]
 at=np.array([x['wall_seconds'] for x in a]);bt=np.array([x['wall_seconds'] for x in b])
 an=np.array([x['output_tokens'] for x in a]);bn=np.array([x['output_tokens'] for x in b])
 # Keep the historical and each hardware stratum at its observed sample size.
 labels=np.array([x.get('worker_index',-1) for x in a])
 groups=[np.flatnonzero(labels==g) for g in np.unique(labels)]
 rng=np.random.default_rng(42);wall=[];norm=[]
 for _ in range(5000):
  idx=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
  w=at[idx].sum()/bt[idx].sum();wall.append(w)
  norm.append(w*bn[idx].sum()/an[idx].sum())
 return dict(examples=len(a),wall_ratio=float(at.sum()/bt.sum()),
  wall_ci95=np.quantile(wall,[.025,.975]).tolist(),
  token_normalized_ratio=float(at.sum()/bt.sum()*bn.sum()/an.sum()),
  token_normalized_ci95=np.quantile(norm,[.025,.975]).tolist(),
  exact_output_agreement=sum(x['output_ids']==y['output_ids'] for x,y in zip(a,b)))
def main():
 jobs=read(R/'setup/jobs.json')
 raw=subprocess.check_output(['sacct','-j',','.join(jobs['gpu_jobs']),'--format=JobID,State,ElapsedRaw','-n','-P'],text=True)
 accounting=[]
 for line in raw.splitlines():
  jid,state,seconds,*_=line.split('|')
  if '.' in jid:continue
  accounting.append(dict(job_id=jid,state=state,elapsed_seconds=int(seconds),gpu_count=1,charged_gpu_minutes=math.ceil(int(seconds)/60)))
 (R/'setup/accounting.json').write_text(json.dumps(accounting,indent=2))
 new={m:[] for m in MODES};repeat={m:[] for m in ['native8','mapped']};summaries={};missing=[]
 for w in range(2):
  for rep,modes,n in [(0,MODES,192),(1,['native8','mapped'],64)]:
   for m in modes:
    base=R/'evaluation'/('worker_'+str(w))/(m+'-r'+str(rep))
    jp=base.with_suffix('.jsonl');sp=base.with_suffix('.summary.json')
    if not jp.exists() or not sp.exists():missing.append(str(base));continue
    a=rows(jp);s=read(sp)
    assert len(a)==n and s['timing_valid']
    assert all(x['timing_valid'] and x['wall_seconds']>0 for x in a)
    expected=list(range(128+w,512 if rep==0 else 256,2))
    assert [x['index'] for x in a]==expected
    (new if rep==0 else repeat)[m].extend(a);summaries[f'{m}_w{w}_r{rep}']=s
 if missing:
  result=dict(status='incomplete',missing=missing,accounting=accounting)
  (R/'evaluation/summary.json').write_text(json.dumps(result,indent=2));raise SystemExit(2)
 for w in range(2):
  uuids={s['gpu_after'][0]['device_uuid'] for k,s in summaries.items() if f'_w{w}_' in k}
  assert len(uuids)==1,('GPU changed inside worker',w,uuids)
 combined={}
 for m in MODES:
  old=rows(P/'evaluation/fast128'/(m+'-r0.jsonl'));assert len(old)==128
  combined[m]=old+sorted(new[m],key=lambda x:x['index'])
  assert len(combined[m])==512 and len({x['group_id'] for x in combined[m]})==512
  (R/'evaluation'/(m+'-combined512.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in combined[m]))
 primary=comparison(new['native8'],new['mapped'])
 repeated=comparison(repeat['native8'],repeat['mapped'])
 first_subset=comparison([x for x in new['native8'] if x['index']<256],[x for x in new['mapped'] if x['index']<256])
 per_gpu={str(w):comparison([x for x in new['native8'] if x['worker_index']==w],[x for x in new['mapped'] if x['worker_index']==w]) for w in range(2)}
 verdict=('Evidence of a mapped speed advantage on this workload' if primary['wall_ci95'][0]>1 and primary['token_normalized_ci95'][0]>1 and repeated['wall_ratio']>1 and repeated['token_normalized_ratio']>1 and all(c['wall_ratio']>1 for c in per_gpu.values()) else 'A consistent mapped speed advantage is not confirmed')
 stats={}
 for m in MODES:
  stats[m]={}
  for label,a in [('new384',new[m]),('combined512',combined[m])]:
   total=sum(x['wall_seconds'] for x in a);tokens=sum(x['output_tokens'] for x in a)
   stats[m][label]=dict(examples=len(a),request_seconds=total,output_tokens=tokens,tokens_per_second=tokens/total,
    p50_seconds=float(np.quantile([x['wall_seconds'] for x in a],.5)),p95_seconds=float(np.quantile([x['wall_seconds'] for x in a],.95)),
    mean_ttft_seconds=float(np.mean([x['metrics']['first_token_latency'] for x in a])),truncation_fraction=sum(x['finish_reason']=='length' for x in a)/len(a))
 differences=[]
 for a,b in zip(sorted(new['native8'],key=lambda x:x['index']),sorted(new['mapped'],key=lambda x:x['index'])):
  if a['output_ids']==b['output_ids']:continue
  i=next((i for i,(x,y) in enumerate(zip(a['output_ids'],b['output_ids'])) if x!=y),min(a['output_tokens'],b['output_tokens']))
  differences.append(dict(index=a['index'],group_id=a['group_id'],first_divergence=i,status='Output disagreement; no task-accuracy label'))
 (R/'evaluation/differences.json').write_text(json.dumps(differences,indent=2))
 result=dict(status='complete',config=read(R/'config.json'),verdict=verdict,primary_new384_native_over_mapped=primary,
  reverse_order_repeat128=repeated,first_pass_same128=first_subset,per_gpu_new384=per_gpu,
  secondary_combined512_native_over_mapped=comparison(combined['native8'],combined['mapped']),
  naive_over_mapped_new384=comparison(new['naive'],new['mapped']),stats=stats,
  worker_summaries=summaries,accounting=accounting,total_gpu_hours=sum(x['charged_gpu_minutes'] for x in accounting)/60,
  limitations=['One frozen checkpoint and capped math workload','BF16 output differences; no accuracy equivalence claim',
  'Historical128 were inspected before this run and used different GPUs for native/mapped','Repeated128 are timing repetitions, not additional unique prompts',
  'Confidence intervals reflect prompt sampling; not independent training seeds or every source of system variance'])
 (R/'evaluation/summary.json').write_text(json.dumps(result,indent=2))
 lines=['#512-prompt speculative confirmation','',verdict+'.','',
  '384 new prompts through four speculative pipelines, plus128 retained observations. Two one-GPU workers; same prompt on the same GPU for every new comparison. Frozen mapper; vLLM; thinking disabled; greedy BF16;512-token cap; concurrency1. No autoregressive reruns.',
  '', '| Pipeline | New384 tok/s | Combined512 tok/s |','|---|---:|---:|']
 for m in MODES:lines.append(f'| {m} | {stats[m]["new384"]["tokens_per_second"]:.2f} | {stats[m]["combined512"]["tokens_per_second"]:.2f} |')
 lines += ['',f'Primary native8/mapped wall ratio: {primary["wall_ratio"]:.4f};95% CI {primary["wall_ci95"]}. Values above1 favor mapped.',
 f'Token-normalized ratio: {primary["token_normalized_ratio"]:.4f};95% CI {primary["token_normalized_ci95"]}.',
 f'Reverse-order repeat128 wall ratio: {repeated["wall_ratio"]:.4f};95% CI {repeated["wall_ci95"]}.',
 '', 'The historical128 and new384 are distinguished in summary.json. Native4 uses a different target and is a throughput reference, not an equivalent8B quality comparison.',
 '', 'BF16 token outputs can differ; this run does not establish task-accuracy equivalence or a broad/model-independent advantage.',
 '', 'GPU-hours: '+str(result['total_gpu_hours'])+'. GPU jobs: '+', '.join(jobs['gpu_jobs'])+'.',
 '', 'Run directory: '+str(R)+'. Exact config, source hashes, per-request outputs, GPU UUIDs and telemetry are retained.']
 (R/'evaluation/report.md').write_text('\n'.join(lines)+'\n')
 (R/'state.json').write_text(json.dumps(dict(status='complete',summary='evaluation/summary.json',report='evaluation/report.md'),indent=2))
 print('CONFIRMATION_COMPLETE',verdict,primary,flush=True)
if __name__=='__main__':main()
