"""Old/new generated-token throughput; preserve output differences explicitly."""
from pathlib import Path
import json,csv,hashlib
R=Path(__file__).resolve().parent;E=R.parent
ar_sources={'math':E/'dflash_workload_transfer_20260908/measurements/full_math_math_ar/ar.json','kicad':E/'dflash_kicad_auf_data_scale_20260910/setup/ar_kicad.json','nanocoder':E/'dflash_nanocoder_20260909/measurements/full_ar/ar.json'}
scale=json.loads((E/'dflash_auf_scaling_20260912/results/summary.json').read_text());out=[]
for d in ['math','kicad','nanocoder']:
 refs=json.loads((E/'dflash_auf32_20260912/setup'/f'{d}_references.json').read_text());old_tokens=sum(len(x['output_ids']) for x in refs)
 q=next(x for x in scale if x['domain']==d);native_seconds=q['seconds']*q['speedup_vs_native']
 oldar=json.loads(ar_sources[d].read_text());oldar=oldar['rows'] if isinstance(oldar,dict) else oldar
 old_ar_seconds=sum(x['seconds'] for x in oldar);assert sum(len(x['output_ids']) for x in oldar)==old_tokens
 results={}
 for side in ['ar','native']:
  p=R/'measurements'/f'{d}_optimized_full';files=sorted(p.glob(side+'_part*.json')) or list(p.glob(side+'.json'))
  if not files:continue
  objects=[json.loads(p.read_text()) for p in files];rows=[y for x in objects for y in x['rows']];assert len({x['group_id'] for x in rows})==len(rows)
  if len(rows)!=128 or not all(x['complete'] for x in objects):continue
  tokens=sum(len(x['output_ids']) for x in rows);seconds=sum(x['seconds'] for x in rows);oldsec=old_ar_seconds if side=='ar' else native_seconds;old_tps=old_tokens/oldsec
  agreement={x['group_id']:x for x in refs};exact=sum((x['output_ids'],x['finish_reason'])==(agreement[x['group_id']]['output_ids'],agreement[x['group_id']]['finish_reason']) for x in rows)
  n=sum(x.get('verification_iterations',0) for x in rows);accepted=sum(x.get('accepted_draft_tokens',0) for x in rows)
  v=dict(domain=d,method=side,prompts=128,old_tokens_per_second=old_tps,new_tokens_per_second=tokens/seconds,throughput_multiplier=(tokens/seconds)/old_tps,old_output_tokens=old_tokens,new_output_tokens=tokens,old_seconds=oldsec,new_seconds=seconds,exact_vs_old=exact,acceptance=1+accepted/n if n else None,training_seconds=0)
  results[side]=(v,rows);out.append(v)
 if set(results)=={'ar','native'}:
  a={x['group_id']:x for x in results['ar'][1]};n=results['native'][1]
  exact=sum((x['output_ids'],x['finish_reason'])==(a[x['group_id']]['output_ids'],a[x['group_id']]['finish_reason']) for x in n)
  for v,_ in results.values():v['exact_ar_vs_native']=exact
(R/'results').mkdir(exist_ok=True);(R/'results/summary.json').write_text(json.dumps(out,indent=2))
if out:
 keys=list(dict.fromkeys(k for x in out for k in x))
 with (R/'results/table.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(out)
lines=['# Optimized standalone AR / native DFlash','',f'{len(out)}/6 complete rows. Node09 L40S; same128prompts/domain, active target LoRA, one request/GPU, independent shards. No fitting.','', 'Compilation mode3; batch invariance disabled; backend-selected async scheduling and CUDA graphs. Pinned environment/configuration and custom frozen draft-weight sharing correction documented in the study README. BF16 greedy non-thinking; response caps2048/8192/2048. Startup/compilation/warmup excluded; detected JIT replays logged. Throughput = total generated tokens / sum(request latency).','', 'IMPORTANT: production settings are not bitwise invariant. Target-logit audits identified near-ties at initial divergent positions; preserve exact agreement and output lengths below. Throughput ratios are not fixed-output latency-reduction estimates. No proof of global peak performance or statistical uncertainty from one timing trial.','', '| Domain | Method | Old tok/s | New tok/s | Throughput ratio | Acceptance | Exact vs old | Training s |','|---|---|---:|---:|---:|---:|---:|---:|']
for x in out:lines.append(f'| {x["domain"]} | {x["method"]} | {x["old_tokens_per_second"]:.2f} | {x["new_tokens_per_second"]:.2f} | {x["throughput_multiplier"]:.3f}× | {x["acceptance"]} | {x["exact_vs_old"]}/128 | 0 |')
lines+=['','All output counts, summed times and pairwise exact agreement are in results/table.csv. Old AR source paths:','```json',json.dumps({k:str(v) for k,v in ar_sources.items()},indent=2),'```','Native denominators are the inherited controls recorded by the completed scaling study. Raw measurements and new resolved engine configuration remain in measurements/.']
log=R.parents[1]/'experiment_logs/2026-09-12_dflash_optimized_baselines.md';log.write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:9]))
