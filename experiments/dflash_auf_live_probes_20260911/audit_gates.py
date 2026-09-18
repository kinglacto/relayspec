from common import *
import importlib.metadata
checks=[]
for d in ['math','kicad','nanocoder']:
 prep=json.loads((R/'validation'/f'prepare_{d}.json').read_text());assert prep['passed']
 refs={x['group_id']:x for x in json.loads((R/'setup'/f'{d}_references.json').read_text())}
 for v in ['svd2','mean','centered','radial','tangent']:
  p=R/'measurements'/f'{d}_gate_{v}'/'mapped.json';z=json.loads(p.read_text());assert z['complete'] and len(z['rows'])==2
  for x in z['rows']:
   y=refs[x['group_id']];assert (x['output_ids'],x['finish_reason'])==(y['output_ids'],y['finish_reason'])
   assert x['seconds']>0 and x['verification_iterations']>0
   assert len(x['accepted_by_position'])==15
   checks.append(dict(domain=d,variant=v,group_id=x['group_id'],output_tokens=len(x['output_ids']),finish_reason=x['finish_reason'],seconds=x['seconds']))
assert json.loads((R/'validation/runtime_algebra.json').read_text())['passed']
assert not list((R/'validation').glob('QUARANTINE*'))
put(R/'validation/manual_gate_audit.json',{'passed':True,'checks':checks,'source_hashes':{p.name:sha(p) for p in R.glob('*.py')},'vllm_version':importlib.metadata.version('vllm'),'manual_sample_review':'Inspected shortest/longest decoded target-reference outputs in all three domains: math arithmetic, complete and length-truncated netlists, HTML and longer code explanation. This audit concerns exact decoding equivalence, not a new task-quality verifier. No automated token or finish-reason disagreement. Runtime algebra separately verified with zero, batched and squeezed vectors.'})
print('ALL_30_GATE_REQUESTS_EXACT',flush=True)
