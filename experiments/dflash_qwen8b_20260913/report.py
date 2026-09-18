"""8B standalone table with only complete, matching 128-prompt measurements."""
from pathlib import Path
import json, statistics
R=Path(__file__).resolve().parent;ready=R.parent/'dflash_ready_20260913'
out=[]
for d in ['math','codealpaca']:
 for method in ['ar','native','mapped','eagle_ar','eagle3']:
  path=ready/'measurements'/(f'qwen8b_{d}_{method}_full_part0.json' if method.startswith('eagle') else f'{d}_bfloat16_full_l40s_qwen8b_{method}_part0.json')
  if not path.exists():continue
  x=json.loads(path.read_text());rows=x['rows'] if method.startswith('eagle') else x['methods'][method]
  if not x['complete'] or len(rows)!=128:continue
  assert len({r['group_id'] for r in rows})==128
  lengths=[v for r in rows for v in r.get('acceptance_lengths',[])]
  row=dict(domain=d,method=method,source=str(path),target_adapter=x['target_adapter'],
    mean_rollout_tps=statistics.mean(len(r['output_ids'])/r['seconds'] for r in rows),
    evaluation_seconds=sum(r['seconds'] for r in rows),
    acceptance=statistics.mean(lengths) if lengths else None,
    mapper_training_seconds=0,mapper_training_gpu_hours=0,trainable_parameters=0)
  if method=='mapped':
   s=json.loads((R/f'modules/{d}/maps_full/summary.json').read_text())
   row.update(mapper_training_seconds=s['training_seconds'],mapper_training_gpu_hours=s['training_gpu_hours'],trainable_parameters=s['trainable_parameters'])
  if method=='eagle3':
   row['acceptance']=sum(r.get('accepted_new_tokens_upstream',0) for r in rows)/max(1,sum(r.get('verification_steps',0) for r in rows))
  out.append(row)
for row in out:
 for control in ['ar','native']:
  # EAGLE AR companion isolates its different upstream Transformers runtime.
  wanted='eagle_ar' if row['method'].startswith('eagle') and control=='ar' else control
  b=next((x for x in out if x['domain']==row['domain'] and x['method']==wanted and x['target_adapter']==row['target_adapter']),None)
  row['speedup_vs_'+control]=row['mean_rollout_tps']/b['mean_rollout_tps'] if b else None
(R/'results').mkdir(exist_ok=True);(R/'results/standalone.json').write_text(json.dumps(out,indent=2))
print(len(out),'complete 8B standalone rows')
