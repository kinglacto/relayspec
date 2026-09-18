import os,json,time,math,random,signal,sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
R=Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905")
ROOT=R.parents[1]
STOP=False
def stopping(*_):
 global STOP
 STOP=True
def relmse(x,y):
 x=x.float();y=y.float()
 return ((x-y).square().sum(-1)/(y.square().sum(-1)+1e-6)).mean()
class ContextMapper(nn.Module):
 def __init__(self):
  super().__init__();self.W=nn.Parameter(torch.empty(5,2560,4096))
  for w in self.W:nn.init.xavier_uniform_(w)
  with safe_open(ROOT/"model_staging/dflash_qwen3_4b/draft/model.safetensors",framework="pt") as f:
   self.register_buffer("fusion",f.get_tensor("fc.weight").float())
   self.register_buffer("norm_weight",f.get_tensor("hidden_norm.weight").float())
 def norm(self,x):
  y=x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)
  return y.to(x.dtype)*self.norm_weight.to(x.dtype)
 def forward(self,x,y):
  z=torch.bmm(x.view(-1,5,4096).transpose(0,1),self.W.transpose(1,2)).transpose(0,1)
  yh=y.view(-1,5,2560)
  a=self.norm(F.linear(z.reshape(-1,12800),self.fusion))
  b=self.norm(F.linear(y,self.fusion))
  return relmse(z,yh)+relmse(a,b),relmse(z,yh),relmse(a,b)
def pair(path):
 a=torch.load(R/"features/train/8"/path,weights_only=True)
 b=torch.load(R/"features/train/4"/path,weights_only=True)
 assert a["group_ids"]==b["group_ids"] and a["rollout_sha256"]==b["rollout_sha256"]
 for p,q in zip(a["positions"],b["positions"]):assert torch.equal(p,q)
 return torch.cat(a["features"]).pin_memory(),torch.cat(b["features"]).pin_memory()
def devloss(model):
 total=0.;n=0
 with torch.no_grad():
  for p in sorted((R/"features/dev/8").glob("*.pt")):
   a=torch.load(p,weights_only=True);b=torch.load(R/"features/dev/4"/p.name,weights_only=True)
   assert a["group_ids"]==b["group_ids"]
   x=torch.cat(a["features"]);y=torch.cat(b["features"])
   for start in range(0,len(x),2048):
    with torch.autocast("cuda",dtype=torch.bfloat16):
     loss,*_=model(x[start:start+2048].cuda(),y[start:start+2048].cuda())
    count=min(2048,len(x)-start);total+=loss.item()*count;n+=count
 assert n>0
 return total/n
def atomic_save(obj,path):
 temp=path.with_suffix(".tmp");torch.save(obj,temp);temp.replace(path)
def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument("--measure",action="store_true");a=ap.parse_args()
 torch.manual_seed(42);torch.cuda.manual_seed_all(42)
 out=R/("validation/fit_cost" if a.measure else "variants/context_linear_16k")
 out.mkdir(parents=True,exist_ok=True)
 model=ContextMapper().cuda()
 if a.measure:
  with torch.no_grad():
   original=model.W.detach().clone()
   model.W.zero_();model.W[:,:,:2560].copy_(torch.eye(2560,device="cuda").expand(5,-1,-1))
   test_x=torch.randn(16,5,4096,device="cuda",dtype=torch.bfloat16)
   test_y=test_x[:,:,:2560].contiguous().reshape(16,12800)
   with torch.autocast("cuda",dtype=torch.bfloat16):
    reference_loss,*_=model(test_x.reshape(16,20480),test_y)
   assert reference_loss.item()<1e-7,reference_loss.item()
   model.W.copy_(original);del original
  (out/"reference_check.json").write_text(json.dumps({"known_correct_identity_loss":reference_loss.item(),"passed":True}))
 opt=torch.optim.AdamW([model.W],lr=1e-3,betas=(.9,.999),weight_decay=0,fused=True)
 paths=sorted(p.name for p in (R/"features/train/8").glob("*.pt"))
 assert paths
 counts={p:sum(len(z) for z in torch.load(R/"features/train/8"/p,weights_only=True)["features"]) for p in paths}
 if not a.measure:
  problems=sum(json.loads((R/"features/train/8"/p).with_suffix(".meta.json").read_text())["count"] for p in paths)
  assert problems==16384,problems
 jobs=[]
 for epoch in range(3):
  order=paths[:];random.Random(42+epoch).shuffle(order)
  for p in order:
   for start in range(0,counts[p],2048):jobs.append((epoch,p,start))
 if a.measure:jobs=[(0,paths[0],0)]*32
 def lr(step):
  warm=max(1,math.ceil(.05*len(jobs)))
  if step<warm:return (step+1)/warm
  return .5*(1+math.cos(math.pi*(step-warm)/max(1,len(jobs)-warm)))
 sched=torch.optim.lr_scheduler.LambdaLR(opt,lr)
 resume=0;best=float("inf");stale=0
 if (out/"last.pt").exists():
  ck=torch.load(out/"last.pt",weights_only=False)
  model.W.data.copy_(ck["W"].cuda());opt.load_state_dict(ck["optimizer"]);sched.load_state_dict(ck["scheduler"])
  resume=ck["next_job"];best=ck["best"];stale=ck["stale"]
  torch.set_rng_state(ck["rng"]);torch.cuda.set_rng_state_all(ck["cuda_rng"])
 signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGUSR1,stopping)
 def save(next_job):
  atomic_save(dict(W=model.W.detach().cpu(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
   next_job=next_job,best=best,stale=stale,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
   jobs=jobs,seed=42),out/"last.pt")
 t0=time.perf_counter();times=[];loaded=None;initial=None;last=None
 for j in range(resume,len(jobs)):
  epoch,p,start=jobs[j]
  if loaded!=(epoch,p):
   t=time.perf_counter();x,y=pair(p)
   order=torch.randperm(len(x),generator=torch.Generator().manual_seed(42+epoch*100000+int(Path(p).stem)))
   x=x[order].pin_memory();y=y[order].pin_memory();loaded=(epoch,p)
  xx=x[start:start+2048].cuda(non_blocking=True);yy=y[start:start+2048].cuda(non_blocking=True)
  torch.cuda.synchronize();step_start=time.perf_counter()
  opt.zero_grad(set_to_none=True)
  with torch.autocast("cuda",dtype=torch.bfloat16):
   loss,layer_loss,fused_loss=model(xx,yy)
  if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
  loss.backward();gn=torch.nn.utils.clip_grad_norm_([model.W],1,error_if_nonfinite=True)
  opt.step();sched.step();torch.cuda.synchronize()
  duration=time.perf_counter()-step_start;times.append(duration);last=loss.item()
  if initial is None:initial=last
  event=dict(job=j,epoch=epoch,path=p,start=start,loss=last,layer_loss=layer_loss.item(),
   fused_loss=fused_loss.item(),step_gpu_wall_seconds=duration,elapsed=time.perf_counter()-t0)
  with (out/"steps.jsonl").open("a") as f:f.write(json.dumps(event)+"\n")
  if (j+1)%32==0:print("FIT",j+1,len(jobs),event,flush=True);save(j+1)
  epoch_done=(j+1==len(jobs) or jobs[j+1][0]!=epoch)
  if epoch_done and not a.measure:
   score=devloss(model)
   if score<best:
    best=score;stale=0;atomic_save(dict(W=model.W.detach().cpu(),dev_loss=score,epoch=epoch),out/"best.pt")
   else:stale+=1
   save(j+1)
   print("DEV",epoch,score,"best",best,flush=True)
   if stale>=2:break
  if STOP:
   save(j+1);raise SystemExit(99)
 save(j+1)
 # The cost probe must prove finite gradients and decreasing loss before scaling.
 if a.measure:assert last<initial,(initial,last)
 summary=dict(measure_only=a.measure,initial_loss=initial,final_loss=last,best_dev_loss=best if not a.measure else None,
  optimizer_steps=len(times),mean_step_seconds=sum(times[3:])/max(1,len(times[3:])),
  wall_seconds=time.perf_counter()-t0,trainable_parameters=model.W.numel(),
  max_gpu_allocated=torch.cuda.max_memory_allocated(),slurm_job_id=os.environ.get("SLURM_JOB_ID"))
 (out/"summary.json").write_text(json.dumps(summary,indent=2));print("FIT_DONE",summary,flush=True)
if __name__=="__main__":main()
