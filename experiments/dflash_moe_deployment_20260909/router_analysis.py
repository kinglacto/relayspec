"""Post-fit router description on fixed cached training-context samples; no selection."""
from common import *
import torch
@torch.no_grad()
def analyze(layer,bank,dst):
 result={}
 for d,name in enumerate(domains(bank)):
  layer.select(d);prob=[]
  for path in sorted((R.parent/FAMILIES[d]/'features/full').glob('*.pt'))[:4]:
   s=torch.load(path,weights_only=True,mmap=True);h=s['features'][0];idx=torch.linspace(0,len(h)-1,min(128,len(h))).long();h=h[idx].cuda().unsqueeze(0);prob.append(layer.weights(h)[0].cpu())
  p=torch.cat(prob);result[name]={'positions':len(p),'mean_expert_probabilities':p.mean(0).tolist(),'argmax_fractions':torch.bincount(p.argmax(-1),minlength=len(domains(bank))).float().div(len(p)).tolist(),'mean_entropy_nats':float(-(p*p.clamp_min(1e-30).log()).sum(-1).mean())}
 put(dst/'routing.json',{'scope':'fixed training diagnostic only: first row in first four sorted feature shards, up to128 uniformly spaced context positions/row','domains':result})
