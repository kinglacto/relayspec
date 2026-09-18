import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import *
from assets import load_training
sys.path.insert(0,str(HERE))
from cache import Cache
import torch
c=config(R/'configs/T1.json');cache=Cache(c,8192,root=HERE/'validation/prompt_response/T1');rows=cache.rows
raw,draft,cfg=load_training(c,'fivew','mse',32);results=[]
for i in [min(range(len(rows)),key=lambda i:rows[i]['length']),max(range(len(rows)),key=lambda i:rows[i]['length'])]:
 row=cache.load(i);assert len(row['positions'])==len(row['full_ids']);x,y,mask=cache.batch([i],mse=True);assert mask.sum()==len(row['full_ids'])
 raw.zero_grad(set_to_none=True);loss=raw(x,y,mask);loss.backward();assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in raw.parameters() if p.requires_grad)
 with torch.no_grad():
  z=draft.fc(x);f=torch.nn.functional.linear(x,draft.fc.folded());err=float((z-f).norm()/z.norm());assert err<1e-5
 results.append({'id':row['id'],'positions':len(row['positions']),'loss':float(loss.detach()),'finite_gradients':True,'folding_relative_error':err})
put(HERE/'validation/forward_backward.json',{'passed':True,'cases':results,'peak_gpu_bytes':torch.cuda.max_memory_allocated()})
