"""Warmed cost calibration only; uses actual training implementations and real states."""
import json,time,sys,statistics,gc
from pathlib import Path
import torch
from torch.nn import functional as F
from specs import ModuleSpec,ORDERS
from train import make
from modules import relative,kl
from data import BASE,pairs,tensor
R=Path(__file__).resolve().parent
worker=int(sys.argv[1]);results=[]
torch.manual_seed(42)
if worker==0:
 items=list(pairs('train',8,4096));x=torch.cat([a[1] for a in items]);y=torch.cat([a[2] for a in items]);x=x.repeat((2048+len(x)-1)//len(x),1)[:2048].cuda();y=y.repeat((2048+len(y)-1)//len(y),1)[:2048].cuda()
 specs=[ModuleSpec('C',4096,order=o,fusion=f) for f in ['added','replacement'] for o in ORDERS]
else:
 e4=tensor(BASE/'model_staging',4,'model.embed_tokens.weight').cuda();e8=tensor(BASE/'model_staging',8,'model.embed_tokens.weight').cuda();u8=tensor(BASE/'model_staging',8,'lm_head.weight').cuda()
 d=torch.load(R/'validation/probe/head_features/4096/train/00000.pt',weights_only=True);h=torch.cat(d['features'])[:128].cuda()
 from data import rows
 ids=torch.tensor([t for r in rows('train',8) for t in r['full_ids']][:2048],device='cuda')
 specs=[ModuleSpec(k,4096,order=o) for k in ['E','H'] for o in ORDERS]
for spec in specs:
 m=make(spec).cuda();opt=torch.optim.AdamW(m.parameters(),lr=1e-3,betas=(.9,.999),weight_decay=0,fused=True)
 n=128 if spec.interface=='H' else 2048
 def loss(a,b):
  if spec.interface=='C':return m.loss(a,b).mean()
  if spec.interface=='E':return relative(m(e8[a]),e4[a]).mean()
  return kl(F.linear(m(a),u8),F.linear(a,e4)).mean()
 def update():
  opt.zero_grad(set_to_none=True)
  if spec.interface=='H':
   for start in range(0,128,32):
    with torch.autocast('cuda',dtype=torch.bfloat16):l=loss(h[start:start+32],None)/4
    l.backward()
  else:
   with torch.autocast('cuda',dtype=torch.bfloat16):l=loss(x,y) if spec.interface=='C' else loss(ids,None)
   l.backward()
  torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
  return l
 for _ in range(4):update()
 torch.cuda.synchronize();times=[]
 for _ in range(12):
  start=time.perf_counter();l=update();torch.cuda.synchronize();times.append(time.perf_counter()-start);assert torch.isfinite(l)
 results.append({'spec':spec.__dict__,'batch_positions':n,'median_step_seconds':statistics.median(times),'min_step_seconds':min(times),'max_step_seconds':max(times),'step_seconds':times,'seconds_per_position':statistics.median(times)/n})
 print(json.dumps(results[-1]),flush=True);del opt,m;gc.collect();torch.cuda.empty_cache()
(R/f'setup/cost_probe_{worker}.json').write_text(json.dumps(results,indent=2))
