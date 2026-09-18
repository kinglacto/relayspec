"""Compare mapped outputs with a reference from the same evaluation backend."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contract import *
pair=sys.argv[1];fp=fingerprint(pair);issues=[];counts=[]
for task in TASKS:
 for engine in ['standalone','serving']:
  suffix=f'_{task}.json' if engine=='standalone' else f'_{task}_c16.json'
  d=read(run(pair)/('preflight_'+engine)/('mapped'+suffix))
  if pair=='T3' and engine=='standalone':
   ref=read(OLD/f'measurements/T3_ar_{task}_part0.json');assert ref['complete'] and len(ref['rows'])==128 and ref['cap']==2048
   prompts={r['id']:r for r in read(resolve(config(pair)['eval'][task]))}
   rr={r['id']:dict(r,input_ids=prompts[r['id']]['prompt_token_ids'],cap=2048) for r in ref['rows']}
  else:
   method='ar' if pair=='T3' else 'native';ref=read(run(pair)/('preflight_'+engine)/(method+suffix));assert ref['complete'] and ref['fingerprint']==fp;rr={r['id']:r for r in ref['rows']}
  assert d['complete'] and d['fingerprint']==fp and len(d['rows'])==(8 if engine=='standalone' else 16)
  if engine=='serving':assert d['timing_valid'] and ref['timing_valid'] and d['jit_events']==ref['jit_events']==0
  matched=0
  for r in d['rows']:
   q=rr[r['id']];expected=q['output_ids'][:r['cap']]
   if r['input_ids']==q['input_ids'] and r['output_ids']==expected:matched+=1
   else:
    k=next((i for i,(a,b) in enumerate(zip(r['output_ids'],expected)) if a!=b),min(len(r['output_ids']),len(expected)))
    issues.append(dict(engine=engine,task=task,id=r['id'],first_difference=k,mapped_length=len(r['output_ids']),reference_length=len(expected)))
  counts.append(dict(engine=engine,task=task,matched=matched,total=len(d['rows'])));print(counts[-1])
put(run(pair)/'validation/non_ar_checks.json',dict(passed=not issues,fingerprint=fp,checkpoint_sha=sha(checkpoint(pair)/'export/overrides.safetensors'),counts=counts,issues=issues,scope='Within-backend small mapped/reference equality; full AR timing deferred. No cross-backend bitwise claim.'))
print('Issues',issues);raise SystemExit(bool(issues))
