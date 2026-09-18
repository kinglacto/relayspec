"""Synthetic-state kernel cost only; discarded weights, no quality experiment."""
import json,time,math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
R=Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905")
ROOT=R.parents[1]
def weight(size,key):
 p=ROOT/"model_staging"/("dflash_qwen3_"+str(size)+"b")/"target"
 index=json.loads((p/"model.safetensors.index.json").read_text())["weight_map"]
 with safe_open(p/index[key],framework="pt") as f:return f.get_tensor(key).cuda()
def norm(x):return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)).to(x.dtype)
def rel(x,y):return ((x.float()-y.float()).square().sum(-1)/(y.float().square().sum(-1)+1e-6)).mean()
def project(x,w,order):
 if order=="pre":x=norm(x)
 z=F.linear(x,w)
 return norm(z) if order=="post" else z
def main():
 torch.manual_seed(42)
 E4=weight(4,"model.embed_tokens.weight");E8=weight(8,"model.embed_tokens.weight")
 U4=E4;U8=weight(8,"lm_head.weight")
 with safe_open(ROOT/"model_staging/dflash_qwen3_4b/draft/model.safetensors",framework="pt") as f:
  fusion=f.get_tensor("fc.weight").cuda();nw=f.get_tensor("hidden_norm.weight").cuda()
 results=[]
 # Small shape/reference test for exact KL, with no top-k approximation.
 logits=torch.randn(8,151936,device="cuda")
 lp=logits.log_softmax(-1);zero=(lp.exp()*(lp-lp)).sum(-1).mean()
 assert zero.item()==0
 del logits,lp
 for interface in ["C_added","C_replacement","E","H"]:
  for order in ["linear","pre","post"]:
   dims=(5,2560,4096) if interface=="C_added" else ((2560,20480) if interface=="C_replacement" else ((2560,4096) if interface=="E" else (4096,2560)))
   W=nn.Parameter(torch.empty(dims,device="cuda"))
   if W.ndim==3:
    for w in W:nn.init.xavier_uniform_(w)
   else:nn.init.xavier_uniform_(W)
   opt=torch.optim.AdamW([W],lr=1e-3,weight_decay=0,fused=True)
   x=torch.randn(2048,20480,device="cuda",dtype=torch.bfloat16) if interface.startswith("C") else None
   y=torch.randn(2048,12800,device="cuda",dtype=torch.bfloat16) if interface.startswith("C") else None
   ids=torch.randint(0,151936,(2048,),device="cuda")
   h=torch.randn(128,2560,device="cuda",dtype=torch.bfloat16) if interface=="H" else None
   times=[];torch.cuda.reset_peak_memory_stats()
   for step in range(20):
    torch.cuda.synchronize();t=time.perf_counter();opt.zero_grad(set_to_none=True)
    if interface=="H":
     for start in range(0,128,32):
      hh=h[start:start+32]
      with torch.no_grad():lp=F.linear(hh,U4).float().log_softmax(-1);p=lp.exp()
      with torch.autocast("cuda",dtype=torch.bfloat16):
       z=project(hh,W,order);lq=F.linear(z,U8).float().log_softmax(-1)
       loss=(p*(lp-lq)).sum(-1).mean()/4
      loss.backward()
    else:
     with torch.autocast("cuda",dtype=torch.bfloat16):
      if interface=="E":loss=rel(project(E8[ids],W,order),E4[ids])
      elif interface=="C_replacement":
       z=project(x,W,order);loss=rel(norm(z)*nw,norm(F.linear(y,fusion))*nw)
      else:
       xx=x.view(-1,5,4096).transpose(0,1)
       if order=="pre":xx=norm(xx)
       z=torch.bmm(xx,W.transpose(1,2)).transpose(0,1)
       if order=="post":z=norm(z)
       loss=rel(z,y.view(-1,5,2560))+rel(norm(F.linear(z.reshape(-1,12800),fusion))*nw,norm(F.linear(y,fusion))*nw)
     loss.backward()
    assert torch.isfinite(loss)
    torch.nn.utils.clip_grad_norm_([W],1,error_if_nonfinite=True);opt.step()
    torch.cuda.synchronize();times.append(time.perf_counter()-t)
   result=dict(interface=interface,order=order,mean_step_seconds=sum(times[4:])/16,
    effective_batch=128 if interface=="H" else 2048,microbatch=32 if interface=="H" else 2048,
    trainable_parameters=W.numel(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    synthetic_states=True,steps=20,measurement_steps=16)
   results.append(result);print(result,flush=True)
   del W,opt,x,y,h
   torch.cuda.empty_cache()
 (R/"validation/interface_cost.json").write_text(json.dumps(dict(results=results,
  contract="Real frozen checkpoint embeddings/heads; synthetic states for kernel timing only. Discarded optimizer weights. Exact full-vocabulary H KL. Does not measure H-state capture or model quality.",
  known_correct_kl=zero.item()),indent=2))
if __name__=="__main__":main()
