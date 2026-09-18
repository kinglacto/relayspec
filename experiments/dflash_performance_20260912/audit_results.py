"""Extract same-prefix divergence evidence from untimed target-logit audits."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
reports={}
for d in ['math','nanocoder','kicad']:
 p=R/'measurements'/f'{d}_optimized_audit_gate'
 if not all((p/f'{side}.json').exists() for side in ['ar','native']):continue
 raw={side:json.loads((p/f'{side}.json').read_text()) for side in ['ar','native']}
 if not all(x['complete'] for x in raw.values()):continue
 streams={};sources={}
 for side in ['ar','native']:
  f=R/'validation'/f'{d}_{side}_optimized_verifier.jsonl';logs=[json.loads(s) for s in f.read_text().splitlines()];assert logs and all(x['passed'] for x in logs)
  sources[side]={'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'checked_steps':len(logs)}
  stream=[]
  for z in logs:
   if len(z['returned_ids'])!=1:continue # Exclude batched warmup from trace matching.
   for ids in z['returned_ids']:
    for i,t in enumerate(ids):
     if t>=0:stream.append({'token':t,'margin':z['target_top2_margins'][i] if i<len(z['target_top2_margins']) else None,'top2_ids':z['target_top2_ids'][i] if i<len(z['target_top2_ids']) else [],'top2_logits':z['target_top2_values'][i] if i<len(z['target_top2_values']) else []})
  streams[side]=stream
 rows=[]
 for a,b in zip(raw['ar']['rows'],raw['native']['rows']):
  assert a['group_id']==b['group_id']
  k=next((i for i,(u,v) in enumerate(zip(a['output_ids'],b['output_ids'])) if u!=v),None)
  evidence={'group_id':a['group_id'],'first_divergence':k,'ar_length':len(a['output_ids']),'native_length':len(b['output_ids'])}
  if k is not None:
   for side,row,off in [('ar',a,0),('native',b,1)]:
    stream=streams[side];seq=row['output_ids'][off:];tokens=[x['token'] for x in stream]
    starts=[i for i in range(len(tokens)-len(seq)+1) if tokens[i:i+len(seq)]==seq]
    assert starts,('Missing exact audited trace',d,side)
    evidence[side]=stream[starts[-1]+k-off]
  rows.append(evidence)
 reports[d]={'sources':sources,'rows':rows,'interpretation':'Greedy verifier audited against target logits. Compiled/non-invariant execution is not bitwise invariant; report throughput on generated outputs and exact agreement separately. No claim of fixed-output latency equivalence.'}
(R/'validation/divergence_report.json').write_text(json.dumps(reports,indent=2))
print(json.dumps(reports,indent=2))
