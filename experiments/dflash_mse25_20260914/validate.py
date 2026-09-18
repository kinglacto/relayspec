"""Representative original-cache, loss, gradient and folded-export checks."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import *
from assets import load_training
sys.path.insert(0,str(HERE))
from cache_view import Cache
from sampling import select_positions,m
import torch
c=config(R/'configs/T1.json');cache=Cache(c,16384);rows=cache.rows
raw,draft,cfg=load_training(c,'fivew','mse',32)
cases=sorted(set([0,4095,8191,16383,min(range(len(rows)),key=lambda i:rows[i]['length']),max(range(len(rows)),key=lambda i:rows[i]['length'])]))
results=[]
for i in cases:
 row=cache.load(i);half=super(Cache,cache).load(i)
 assert set(row['positions'])<=set(half['positions'])
 assert len(row['positions'])==(row['prompt_length']+3)//4+(row['sequence_length']-row['prompt_length']+3)//4
 x,y,mask=cache.batch([i],mse=True);raw.zero_grad(set_to_none=True);loss=raw(x,y,mask);loss.backward()
 assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in raw.parameters() if p.requires_grad)
 with torch.no_grad():
  z=draft.fc(x);fold=torch.nn.functional.linear(x,draft.fc.folded());error=float((z-fold).norm()/z.norm());assert error<1e-5
 results.append(dict(index=i,id=row['id'],positions=len(row['positions']),loss=float(loss),folding_error=error))
put(HERE/'validation/preflight.json',dict(passed=True,cases=results,code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},base_code_sha256=code_hashes(),contract_sha256=revision(c)))
print(json.dumps(results),flush=True)
