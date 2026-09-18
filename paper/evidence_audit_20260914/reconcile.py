"""CPU-only reconciliation of retained request outputs and timing denominators."""
from pathlib import Path
import json,statistics,hashlib,collections
R=Path(__file__).resolve().parents[2];O=Path(__file__).parent;groups=collections.defaultdict(list);sources=[]
def add_source(p):sources.append({'path':str(p.relative_to(R)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
for p in (O/'shared/family-eval128-20260908').glob('wave*/lane*/shared/benchmark-rank0.jsonl'):
 add_source(p);lane=int(p.parts[-3][4:]);pair='T3' if lane<2 else 'T4'
 for line in p.read_text().splitlines():
  x=json.loads(line);groups[('Relay-K',pair,x['method'])].append(dict(id=x['problem_id'],tokens=x['output_tokens'],seconds=x['request_seconds'],ids=x['output_token_ids'],steps=x['acceptance_lengths'],decode_seconds=x['decode_seconds']))
for p in (O/'shared/transfer-reproduction-20260907/work/measurements').glob('**/*.jsonl'):
 add_source(p)
 for line in p.read_text().splitlines():
  x=json.loads(line);groups[('Relay-J','Numina128',x['mode'])].append(dict(id=x['group_id'],tokens=x['output_tokens'],seconds=x['wall_seconds'],ids=x['output_ids'],V=x.get('verification_iterations',0),A=x.get('accepted_draft_tokens',0)))
for p in (R/'experiments/dflash_transformers_20260912/measurements').glob('*_bfloat16_full_rerun_*_part*.json'):
 x=json.loads(p.read_text());add_source(p)
 for method,rows in x['methods'].items():
  if method not in ['ar','native','maps_full','body_r128','fusion_delta']:continue
  for r in rows:groups[('Ours-LoRA',x['domain'],method)].append(dict(id=r['group_id'],tokens=len(r['output_ids']),seconds=r['seconds'],ids=r['output_ids'],steps=r.get('acceptance_lengths',[])))
metrics=[]
for (study,domain,method),rows in sorted(groups.items()):
 assert len(rows)==len({str(x['id']) for x in rows}),(study,domain,method,'duplicate')
 n=sum(x['tokens'] for x in rows);s=sum(x['seconds'] for x in rows);steps=[z for x in rows for z in x.get('steps',[])]
 ref_method='ar8' if study=='Relay-J' else ('native_ar' if study=='Relay-K' else 'ar')
 refs={str(x['id']):x for x in groups.get((study,domain,ref_method),[])}
 V=sum(x.get('V',0) for x in rows);A=sum(x.get('A',0) for x in rows)
 m=dict(study=study,domain=domain,method=method,requests=len(rows),tokens=n,request_seconds=s,pooled_request_tps=n/s,mean_request_tps=statistics.mean(x['tokens']/x['seconds'] for x in rows),AR_exact=sum(x['ids']==refs[str(x['id'])]['ids'] for x in rows if str(x['id']) in refs),AR_compared=sum(str(x['id']) in refs for x in rows),over_cap=sum(x['tokens']>(8192 if domain=='kicad' else 2048) for x in rows))
 native_method='native8' if study=='Relay-J' else ('native' if study=='Ours-LoRA' else None)
 natives={str(z['id']):z for z in groups.get((study,domain,native_method),[])}
 m.update(native_exact=sum(z['ids']==natives[str(z['id'])]['ids'] for z in rows if str(z['id']) in natives),native_compared=sum(str(z['id']) in natives for z in rows))
 if steps:m.update(recorded_step_mean=statistics.mean(steps),recorded_step_count=len(steps),sum_recorded_steps=sum(steps),output_minus_steps=n-sum(steps))
 if V:m.update(vllm_accepted_plus_bonus=1+A/V,accepted_draft_tokens=A,verification_steps=V)
 metrics.append(m)
(O/'reconciled_metrics.json').write_text(json.dumps({'metrics':metrics,'sources':sources},indent=2)+'\n')
lines=['# Request metric reconciliation','', 'Read-only audit. Pooled TPS = total generated target tokens / summed end-to-end request seconds. It is not concurrent server throughput. Exact counts compare saved tokens to the local matched AR arm. Recorded step conventions remain separate until initial-token/EOS/cap treatment is matched.','', '| Study | Domain | Method | N | Pooled TPS | Mean-request TPS | AR exact | Over cap | Recorded step mean |','|---|---|---|---:|---:|---:|---:|---:|---:|']
for x in metrics:lines.append(f"| {x['study']} | {x['domain']} | {x['method']} | {x['requests']} | {x['pooled_request_tps']:.4f} | {x['mean_request_tps']:.4f} | {x['AR_exact']}/{x['AR_compared']} | {x['over_cap']} | {x.get('recorded_step_mean',x.get('vllm_accepted_plus_bonus','—'))} |")
(O/'metrics.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
