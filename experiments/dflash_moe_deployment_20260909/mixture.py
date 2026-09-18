"""Residual fusion experts, softmax routing with top-k=all (2 or 3).
Adaptation of pinned MixLoRA softmax/topk/renormalization, NOT official MixLoRA.
Dense tiny expert bank: no sparse-compute claim, no auxiliary load-balancing loss.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
class InterfaceMixture(nn.Module):
 def __init__(self,base,bank,scratch=False):
  super().__init__();self.register_buffer('base',base.detach().clone());self.residual=True
  self.A=nn.Parameter(bank['A'].clone().float(),requires_grad=scratch)
  self.B=nn.Parameter(bank['B'].clone().float(),requires_grad=scratch)
  E,G,r,I=self.A.shape;assert E in [2,3] and G==1
  if scratch:
   with torch.no_grad():
    for e in range(E):nn.init.kaiming_uniform_(self.A[e,0],a=math.sqrt(5))
    self.B.zero_()
  self.gate=nn.Parameter(torch.zeros(G,E,I,device=base.device))
  bias=torch.full((G,E,E),-2.,device=base.device)
  for e in range(E):bias[:,e,e]=2.
  self.domain_bias=nn.Parameter(bias)
  self.register_buffer('domain_selector',torch.eye(E,device=base.device)[0].clone(),persistent=False)
 def weights(self,h):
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
  y=(out.float()*prob[...,None]).sum(2).sum(0)+F.linear(x.reshape(-1,shape[-1]),self.base).float()
  return y.to(x.dtype).reshape(*shape[:-1],self.base.shape[0])
 def select(self,domain):
  if not isinstance(domain,int) or not 0<=domain<self.A.shape[0]:raise ValueError('Unknown target domain')
  self.domain_selector.zero_();self.domain_selector[domain]=1
 def effective_weight(self,domain):return self.base.float()+self.B[domain,0].float()@self.A[domain,0].float()
