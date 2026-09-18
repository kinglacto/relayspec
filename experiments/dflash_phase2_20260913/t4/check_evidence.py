"""Local review of retrieved preflight artifacts; no GPU and no job submission."""
from pathlib import Path
import json,math
r=Path(__file__).resolve().parent;v=r/'results/validation';audit={}
for name in ['initializer','native','mse','auf','decay','ce','body_auf','body_decay']:
 d=json.loads((v/f'{name}_diagnosed.json').read_text());assert len(d)==8
 differences=[]
 for x in d:
  seconds=x['wall_seconds'] if name=='initializer' else x['mapped_seconds']
  assert math.isfinite(seconds) and seconds>0
  if x['reference']==x['output']:continue
  z=x['diagnosis'];i=z['first_difference'];logits=z['spec_target_logits'][-1];values=dict(zip(logits['ids'],logits['values']));a,b=x['reference'][i],x['output'][i]
  assert a in values and b in values and values[a]==values[b]==max(values.values()),(name,x['id'],z)
  differences.append(dict(id=x['id'],task=x['task'],first_difference=i,ar_token=a,spec_token=b,tied_target_logit=values[a]))
 audit[name]={'requests':len(d),'exact':len(d)-len(differences),'divergences':differences}
for name in ['mse','auf','decay','ce']:
 d=json.loads((r/f'results/preflight_fits/{name}/summary.json').read_text());assert d['steps']==1 and d['parameters']==52428800 and d['initialization']=='fresh_xavier_seed42';assert all(math.isfinite(x) for x in d['losses'])
for name in ['auf','decay']:
 d=json.loads((r/f'results/preflight_body/{name}/summary.json').read_text());assert d['updates']==1 and not d['fusion_adapted'];assert all(math.isfinite(x) for x in d['losses'])
data=json.loads((v/'data.json').read_text());assert data['unique_rollouts']==4096 and len(data['chunks'])==64;assert all(c['rollout_sha'] and c['alignment_sha'] and c['min_eligible_anchors']>0 for c in data['chunks']);assert not any(data['confirmation_id_overlaps'].values())
(v/'numerical_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print('All collected functional checks passed; every observed first divergence is a verified target-logit tie.')
