"""Saved-output gate: no full benchmark release without subsequent manual audit."""
from contract import *
import sys
pair=sys.argv[1];issues=[];cells=[]
for task in TASKS:
 for n in clients(pair):
  reference='ar' if pair=='T3' else 'native'
  a=read(run(pair)/f'preflight_serving/{reference}_{task}_c{n}.json');b=read(run(pair)/f'preflight_serving/mapped_{task}_c{n}.json')
  for d in [a,b]:
   assert d['complete'] and d['timing_valid'] and d['jit_events']==0
   assert d['fingerprint']==fingerprint(pair)
   assert len(d['rows'])==max(8,n)
   assert 'max_num_batched_tokens=32768' in d['before']['scheduler']
  aa={r['id']:r for r in a['rows']};assert len(aa)==len(a['rows'])
  matches=0
  for r in b['rows']:
   q=aa[r['id']]
   if all(r[k]==q[k] for k in ['input_ids','output_ids','cap','finish_reason']):matches+=1
   else:issues.append(dict(task=task,clients=n,id=r['id'],first_difference=next((i for i,(x,y) in enumerate(zip(r['output_ids'],q['output_ids'])) if x!=y),min(len(r['output_ids']),len(q['output_ids'])))))
  cells.append(dict(task=task,clients=n,matched=matches,total=len(b['rows'])))
put(run(pair)/'validation/checks.json',dict(passed=not issues,fingerprint=fingerprint(pair),profile=PROFILE,cells=cells,issues=issues))
print(cells,issues,flush=True)
raise SystemExit(bool(issues))
