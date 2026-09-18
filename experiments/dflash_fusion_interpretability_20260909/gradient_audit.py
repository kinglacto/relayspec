"""Resolve two positive-local-slope / improved-endpoint CS examples."""
from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'dflash_coding_diagnosis_20260909'))
from probe_model import *
model,F0=build();A,B=factors(3);wanted={'cs/train-00003-of-00005/1705','cs/train-00002-of-00005/77'};records=[]
for path in sorted((R/'features/adapted_cs').glob('*.pt')):
 saved=torch.load(path,weights_only=True,mmap=True);row=saved['row']
 if row['group_id'] not in wanted:continue
 h=saved['h'].cuda().float();c=(h@A.T)@B.T;curve=[]
 for scale in [-.1,-.05,0.,.05,.1,.25,.5,1.]:
  def hook_fn(mod,args,out,scale=scale):return out.float()+scale*c[None]
  hook=model.draft_model.fc.register_forward_hook(hook_fn)
  try:z=score(model,row,saved['h'])
  finally:hook.remove()
  curve.append({'scale':scale,'ce':z['loss']})
 records.append({'group_id':row['group_id'],'curve_fp32_fusion':curve})
assert len(records)==2
put(OUT/'validation/cs_gradient_exceptions.json',{'records':records,'purpose':'Local derivative and full update endpoint are different tests; inspect nonmonotonic loss curves under the same FP32-output gradient convention.'})
