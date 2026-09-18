"""Original record-balanced five-map MSE optimizer; two GPUs, global eight."""
from contract import *
import argparse,math,random,time,contextlib,os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import save_file
from assets import tensor
from interfaces import Interface,Reconstruction
p=argparse.ArgumentParser();p.add_argument('--pair',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();assert a.pair!='T1','Reuse T1 selected checkpoint'
c=config(a.pair)
if not a.preflight:gate(a.pair,'fit')
rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==2;torch.cuda.set_device(rank);dist.init_process_group('nccl')
torch.manual_seed(42);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
src=resolve(c['source_draft']);cfg=read(src/'config.json');fusion=tensor(src,'fc.weight').cuda()
interface=Interface(fusion,c['target_width_expected'],'fivew').cuda();raw=Reconstruction(interface,tensor(src,'hidden_norm.weight').cuda(),cfg['rms_norm_eps']).cuda();model=DDP(raw,device_ids=[rank],broadcast_buffers=False)
cache=run(a.pair)/('preflight_features' if a.preflight else 'features');manifest=read(cache/'manifest.json');assert manifest['fingerprint']==fingerprint(a.pair)
rows=manifest['rows'];n=len(rows);assert a.preflight or n==16384
out=run(a.pair)/('preflight_fit' if a.preflight else 'fit');out.mkdir(parents=True,exist_ok=True)
steps=1 if a.preflight else 6144;opt=torch.optim.AdamW(raw.parameters(),lr=.001,weight_decay=0,fused=True);order=[]
for epoch in range(3):
 o=list(range(n));random.Random(42+epoch).shuffle(o);order+=o
# Small gate cycles its few records solely for a finite-gradient optimizer test.
if a.preflight:order=(order*8)[:8]
params=list(raw.parameters());start=0;elapsed=0.;resume=out/'resume.pt'
if resume.exists():
 z=torch.load(resume,weights_only=True);assert z['fingerprint']==fingerprint(a.pair);raw.load_state_dict(z['model']);opt.load_state_dict(z['optimizer']);start=z['step'];elapsed=z['seconds']
def batch(ix):
 rr=[]
 for i in ix:
  rid=rows[i]['id'];x=torch.load(cache/(digest(rid)+'_target.pt'),weights_only=True)['features'];y=torch.load(cache/(digest(rid)+'_source.pt'),weights_only=True)['features'];assert len(x)==len(y)>0;rr.append((x,y))
 k=max(len(x) for x,y in rr);x=torch.zeros(2,k,5*c['target_width_expected'],device='cuda');y=torch.zeros(2,k,5*c['source_width_expected'],device='cuda');mask=torch.zeros(2,k,device='cuda')
 for j,(xx,yy) in enumerate(rr):x[j,:len(xx)]=xx.cuda();y[j,:len(yy)]=yy.cuda();mask[j,:len(xx)]=1
 return x,y,mask
torch.cuda.synchronize();begin=time.perf_counter()
for step in range(start,steps):
 opt.zero_grad(set_to_none=True);value=0.
 for micro in range(2):
  ix=order[step*8+micro*4+rank*2:step*8+micro*4+rank*2+2]
  with model.no_sync() if micro==0 else contextlib.nullcontext():
   loss=model(*batch(ix));assert torch.isfinite(loss);(loss/2).backward();value+=float(loss.detach())/2
 torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);k=step+1;lr=.001*min(1,k/(.05*6144))*.5*(1+math.cos(math.pi*max(0,(k-.05*6144)/(.95*6144))))
 for g in opt.param_groups:g['lr']=lr
 opt.step();v=torch.tensor(value,device='cuda');dist.all_reduce(v);v/=2
 if rank==0 and (k%10==0 or k==steps):put(out/'progress.json',dict(step=k,total=steps,loss=float(v),seconds=elapsed+time.perf_counter()-begin))
 if k%128==0 or k==steps:
  if rank==0:
   tmp=resume.with_suffix('.tmp');torch.save(dict(model=raw.state_dict(),optimizer=opt.state_dict(),step=k,seconds=elapsed+time.perf_counter()-begin,fingerprint=fingerprint(a.pair)),tmp);tmp.replace(resume)
  dist.barrier()
torch.cuda.synchronize();seconds=elapsed+time.perf_counter()-begin
if rank==0:
 ex=out/'export';ex.mkdir(exist_ok=True);fold=interface.folded();save_file({'fc.weight':fold.detach().bfloat16().cpu().contiguous()},str(ex/'overrides.safetensors'))
 torch.save(dict(maps=interface.maps().detach().cpu(),initial=interface.initial.cpu(),fusion=interface.fusion.cpu()),out/'interface.pt')
 from common import revision
 put(ex/'export.json',dict(pair=a.pair,kind='fivew',base_draft=c['source_draft'],embedding_head_model=c['source_model'],layers=c['target_layers'],contract_sha256=revision(c)))
 put(out/'summary.json',dict(complete=True,recipe=RECIPE,training_seconds=seconds,training_gpu_hours=2*seconds/3600,updates=steps,fingerprint=fingerprint(a.pair),preflight=a.preflight))
 if a.preflight:
  x=batch([0,1])[0];err=(interface(x)-torch.nn.functional.linear(x,fold)).norm()/interface(x).norm();assert float(err)<1e-5
  record(a.pair,'fit',True,loss=float(v),fold_relative_error=float(err),note='Manually audit finite-gradient and sampled-feature checks')
dist.destroy_process_group()
