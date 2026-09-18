"""Actual-width forward/backward and folding checks on shortest/longest captured rows."""
import sys,json
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import config,put
from assets import load_training
pair=sys.argv[1];c=config(HERE.parent/f'dflash_phase2_20260913/configs/{pair}.json')
raw,draft,cfg=load_training(c,'fivew','mse',32)
root=HERE/'validation/prompt_response'/pair
paths=list(root.glob('*.pt'));rows=[torch.load(p,weights_only=True,mmap=True) for p in paths]
assert rows and all(r['previous_source_relative_error']==0 for r in rows)
results=[]
for row in [min(rows,key=lambda r:len(r['positions'])),max(rows,key=lambda r:len(r['positions']))]:
 x=row['paired_target'].float().cuda()[None];y=row['paired_source'].float().cuda()[None];mask=torch.ones(x.shape[:2],device='cuda')
 raw.zero_grad(set_to_none=True);loss=raw(x,y,mask);loss.backward()
 assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in raw.parameters() if p.requires_grad)
 with torch.no_grad():
  direct=draft.fc(x);fold=torch.nn.functional.linear(x,draft.fc.folded())
  err=float((direct-fold).norm()/direct.norm());assert err<1e-5
 results.append({'id':row['id'],'positions':len(row['positions']),'loss':float(loss.detach()),'folding_relative_error':err,'finite_gradients':True})
put(root/'training_check.json',{'passed':True,'cases':results,'peak_gpu_bytes':torch.cuda.max_memory_allocated()})
