"""DFlash interface adaptation of MixLoRA routing, not an official MixLoRA run.
Reference: TUDB-Labs/MixLoRA d59d09b647a9b07b0808cb0b669306c9c9215b29.
Two experts, top-k=2: softmax/topk/renormalize reduces to a dense weighted sum.
Changes: conditioning projection instead of FFN; known target-ID bias; normalized
router inputs; no attention adapters or auxiliary balancing loss (all experts active).
"""
import torch
from torch import nn
from torch.nn import functional as F

class InterfaceMixture(nn.Module):
 def __init__(self,base,bank,joint=False):
  super().__init__();self.register_buffer('base',base.detach().clone());self.residual=bank['residual'];self.domain=0
  self.A=nn.Parameter(bank['A'].clone().float(),requires_grad=joint)
  self.B=nn.Parameter(bank['B'].clone().float(),requires_grad=joint)
  E,G,rank,I=self.A.shape;assert E==2
  self.gate=nn.Parameter(torch.zeros(G,E,I,device=base.device))
  bias=torch.full((G,2,E),-2.,device=base.device)
  bias[:,0,0]=2;bias[:,1,1]=2
  self.domain_bias=nn.Parameter(bias)
  self.register_buffer('domain_selector',torch.tensor([1.,0.],device=base.device),persistent=False)
 def weights(self,h):
  # [G,N,I] -> [G,N,E]. Constant router decisions are explicit baselines.
  with torch.autocast('cuda',enabled=False):
   x=h.float();x=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
   logits=torch.einsum('gni,gei->gne',x,self.gate.float())
   bias=torch.einsum('gde,d->ge',self.domain_bias.float(),self.domain_selector.float())
   return (logits+bias[:,None,:]).softmax(-1)
 def forward(self,x):
  shape=x.shape;E,G,r,I=self.A.shape;h=x.reshape(-1,G,I).transpose(0,1)
  latent=torch.matmul(h.unsqueeze(0),self.A.transpose(-1,-2))
  out=torch.matmul(latent,self.B.transpose(-1,-2)).permute(1,2,0,3)
  prob=self.weights(h)
  y=(out.float()*prob[...,None]).sum(2).sum(0)
  if self.residual:y=y+F.linear(x.reshape(-1,shape[-1]),self.base).float()
  return y.to(x.dtype).reshape(*shape[:-1],self.base.shape[0])
 def select(self,domain):
  assert domain in [0,1]
  self.domain=domain;self.domain_selector.zero_();self.domain_selector[domain]=1
 def effective_weight(self,domain):
  E,G,r,I=self.A.shape
  blocks=[self.B[domain,i].float()@self.A[domain,i].float() for i in range(G)]
  w=torch.cat(blocks,1)
  return w+self.base.float() if self.residual else w
