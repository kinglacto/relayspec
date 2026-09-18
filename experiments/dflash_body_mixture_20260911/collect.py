from pathlib import Path
import json
R=Path(__file__).resolve().parent
records=[]
for rep in range(2):
 pair={}
 for mode in ['mapped','body']:
  p=R/'measurements'/f'trial{rep}_full_oracle_{mode}_c12.json';d=json.loads(p.read_text())
  assert d['complete'] and not d['disagreements'] and len(d['rows'])==384 and d['jit_events_during_measurement']==0
  tokens=sum(len(x['output_ids']) for x in d['rows']);pair[mode]={'seconds':d['elapsed_seconds'],'tokens_per_second':tokens/d['elapsed_seconds'],'stats_before':d['before'],'stats_after':d['after'],'exact_requests':384}
  pair[mode]['training_wall_minutes_2gpu']=sum(json.loads((R.parent/'dflash_auf_followup_20260911/results/body_summary.json').read_text())['domains'][tag]['metrics']['body' if mode=='body' else 'mapper']['training_seconds'] for tag in ['math','kicad','nanocoder'])/60
 pair['mapper_speedup_vs_body']=pair['body']['seconds']/pair['mapped']['seconds'];pair['repetition']=rep;records.append(pair)
(R/'results').mkdir(exist_ok=True)
(R/'results/summary.json').write_text(json.dumps({'complete':True,'comparisons':records,'exact_requests':1536,'scope':'Explicit-ID mixture only; same384requests12clients; two fresh reversed-order pairs'},indent=2))
print(json.dumps(records,indent=2))
import numpy as np
lines=['# Explicit-ID multi-LoRA serving: fusion mapper versus body AUF','',
'Unchanged GSM8K/KiCad/NanoCoder target adapters,384 requests (128/domain),12 concurrent clients, two fresh reversed-order pairs. The target adapter is supplied explicitly; no learned router or MoE. One shared native DFlash body in both modes; three resident request-indexed adaptation banks. No training in this run.','',
'Body factors: rank16/alpha32 on q/k/v/o/gate/up/down in five blocks,4,587,520 trainable parameters/domain. Mapper: rank56/alpha56 fusion residual,860,160/domain. Both use the inherited matched AUF4096-unique,4096 response-cap,8-anchor,2000-update checkpoints. The standalone report at repository root gives the complete fitting formula and recipe.','',
'Implementation uses pinned vLLM AsyncLLM and Punica shrink/expand operations. Body context K/V and query projections use distinct request-indexed metadata, with all factors resident. No per-request weight swaps. Fused context normalization/RoPE/cache insertion, attention, target sampling and verification remain upstream. Factors execute in BF16 without merging; this differs numerically from the standalone BF16 folded exports. Input/finish contracts and target references are unchanged. Numerical and CUDA-graph replay audits are recorded in validation.','',
'Timing uses closed-loop loopback HTTP streaming; request latency excludes semaphore wait, throughput includes final drain. Startup and warmup are excluded. Retained full measurements have zero JIT events and exact output token/finish agreement. Response caps are2048/8192/2048; greedy, thinking disabled; L40S, one GPU per pair.','',
'| Repeat | Method | Tokens/s | Acceptance length | Median / p95 request seconds | Fit minutes (2 GPUs, inherited) |',
'|---|---|---:|---:|---:|---:|']
for rec in records:
 for mode in ['mapped','body']:
  d=json.loads((R/'measurements'/f"trial{rec['repetition']}_full_oracle_{mode}_c12.json").read_text())
  before=d['before']['counts'];after=d['after']['counts']
  delta={k:after[k]-before.get(k,0) for k in after if isinstance(after[k],(int,float))}
  accepted=delta.get('num_accepted_tokens',0);drafts=delta.get('num_drafts',0)
  tau=1+accepted/drafts if drafts else None
  rec[mode]['acceptance_length']=tau;rec[mode]['counter_deltas']=delta
  latency=np.quantile([x['seconds'] for x in d['rows']],[.5,.95])
  rec[mode]['latency_p50_p95_seconds']=latency.tolist()
  lines.append(f"| {rec['repetition']+1} | {mode} | {rec[mode]['tokens_per_second']:.2f} | {tau if tau is None else round(tau,4)} | {latency[0]:.3f} / {latency[1]:.3f} | {rec[mode]['training_wall_minutes_2gpu']:.2f} |")
lines+=['', 'Mapper/body throughput multipliers: '+', '.join(f"{x['mapper_speedup_vs_body']:.4f}x" for x in records)+'. Values above1 favor the mapper.','', 'All1,536 measured requests agree exactly with their selected-target references. Results are specific to this workload, concurrency, hardware and custom DFlash integration; no tuned-optimal serving claim. Source hashes, full latency/TTFT/TPOT records, routing traces and device memory are retained.']
(R/'results/summary.json').write_text(json.dumps({'complete':True,'comparisons':records,'exact_requests':1536},indent=2))
(R/'results/2026-09-11_dflash_body_mixture.md').write_text('\n'.join(lines)+'\n')
