"""Unified standalone metrics. No cross-hardware denominator comparisons."""
from pathlib import Path
import json,csv,statistics
R=Path(__file__).resolve().parent;out=[]
for p in (R/'measurements').glob('*.json'):
 x=json.loads(p.read_text())
 if x.get('phase')!='full' or not x.get('complete'):continue
 groups=x.get('methods') or {x['method']:x['rows']}
 for method,rows in groups.items():
  if not rows:continue
  lens=[v for row in rows for v in row.get('acceptance_lengths',[])]
  out.append({'file':str(p),'domain':x['domain'],'method':method,'prompts':len(rows),'mean_rollout_tps':statistics.mean(len(row['output_ids'])/row['seconds'] for row in rows),'total_seconds':sum(row['seconds'] for row in rows),'acceptance':sum(lens)/len(lens) if lens else (sum(row.get('accepted_new_tokens_upstream',0) for row in rows)/max(1,sum(row.get('verification_steps',0) for row in rows)) if method=='eagle3' else None),'backend':'upstream EAGLE custom KV+documented head_dim patch' if method.startswith('eagle') else 'upstream DFlash Transformers','target_adapter':x['target_adapter']})
(R/'results').mkdir(exist_ok=True);(R/'results/standalone.json').write_text(json.dumps(out,indent=2))
if out:
 with (R/'results/standalone.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print(len(out),'complete files; pair hardware/config/prompt cohorts before computing comparative speedups')
