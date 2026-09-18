"""Check complete gated evidence. This does not grant manual release."""
from shared import *
import math
report={'source_hashes':source_hashes(),'stages':{}}
for stage in ['capture','diagnose','intervention','serving']:
 errors=[];detail=[]
 try:
  if stage=='capture':
   x=read(HERE/'validation/capture_preflight.json');assert x['complete'] and x['records']==8
   import torch
   for r in [r for i,r in enumerate(read(HERE/'selection.json')['rows']) if i%8 in (0,7)]:
    name=hashlib.sha256(r['id'].encode()).hexdigest();a=torch.load(HERE/'features'/f'{name}_target.pt',weights_only=True);b=torch.load(HERE/'features'/f'{name}_source.pt',weights_only=True)
    assert a['ids']==b['ids'] and a['positions']==b['positions'];assert a['features'].shape==(len(a['ids']),20480);assert b['features'].shape==(len(b['positions']),12800);assert torch.isfinite(a['features']).all() and torch.isfinite(b['features']).all();detail.append({'task':r['task'],'tokens':len(a['ids']),'positions':len(b['positions'])})
  elif stage=='diagnose':
   x=read(HERE/'validation/diagnose_preflight.json');assert x['complete'] and len(x['rows'])==80
   for r in x['rows']:
    assert math.isfinite(r['auf_loss']) and len(r['blocks'])>0
    for b in r['blocks']:
     live=True
     for valid,correct,support in zip(b['valid'],b['correct'],b['auf_support']):
      assert support==(valid and live)
      if valid and not correct:live=False
    detail.append({'task':r['task'],'variant':r['variant'],'blocks':len(r['blocks']),'loss':r['auf_loss']})
  elif stage=='intervention':
   for v in ['auf_half_mse','decay_half_mse']:
    for t in ['math','code']:
     x=read(HERE/'validation_intervention'/f'{v}_{t}.json');assert x['complete'] and len(x['rows'])==3
     assert all(r['native_exact'] and 0<len(r['output_ids'])<=64 for r in x['rows']);detail.append({'variant':v,'task':t,'exact':3})
  else:
   refs=None
   for method in ['ar','native','mapped']:
    for c in [1,4,8,16,32]:
     x=read(HERE/'validation_serving'/f'{method}_c{c}.json');assert x['complete'] and x['timing_valid'] and len(x['rows'])==32
     rows={r['id']:r for r in x['rows']}
     if refs is None:refs=rows
     assert rows.keys()==refs.keys()
     for key,r in rows.items():
      assert r['seconds']>0 and 0<len(r['output_ids'])<=r['cap'];assert r['finish_reason'] in ['stop','length']
      if r['output_ids']!=refs[key]['output_ids']:errors.append({'method':method,'clients':c,'id':key,'reason':'output disagreement','output':r['output_ids'],'reference':refs[key]['output_ids']})
     detail.append({'method':method,'clients':c,'rows':32,'jit':x['jit_during_measurement']})
 except Exception as e:errors.append(repr(e))
 report['stages'][stage]={'automated_pass':not errors,'errors':errors,'details':detail}
put(HERE/'validation/automated.json',report);print(json.dumps(report,indent=2))
