"""Custom transfer objectives. Frozen teacher/draft tensors never receive gradients."""
import torch
from torch import nn
from torch.nn import functional as F
EPS=1e-6
def rms(x):return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+EPS)).to(x.dtype)
def relative(x,y):return (x.float()-y.float()).square().sum(-1)/(y.float().square().sum(-1)+EPS)
class Projection(nn.Module):
 def __init__(self,di,do,order):
  super().__init__();assert order in ('linear','pre','post');self.order=order;self.weight=nn.Parameter(torch.empty(do,di));nn.init.xavier_uniform_(self.weight)
 def forward(self,x):
  if self.order=='pre':x=rms(x)
  x=F.linear(x,self.weight)
  return rms(x) if self.order=='post' else x
class Context(nn.Module):
 def __init__(self,fusion,norm,spec,d8=4096,d4=2560,layers=5):
  super().__init__();self.spec=spec;self.d8=d8;self.d4=d4;self.layers=layers
  self.register_buffer('fusion',fusion.detach().clone());self.register_buffer('norm',norm.detach().clone())
  if spec.fusion=='added':self.maps=nn.ModuleList([Projection(d8,d4,spec.order) for _ in range(layers)])
  else:self.map=Projection(d8*layers,d4,spec.order)
 def frozen_norm(self,x):return rms(x)*self.norm.to(x.dtype)
 def forward(self,x):
  if self.spec.fusion=='added':
   z=torch.cat([m(a) for m,a in zip(self.maps,x.split(self.d8,dim=-1))],dim=-1)
   return self.frozen_norm(F.linear(z,self.fusion)),z
  return self.frozen_norm(self.map(x)),None
 def loss(self,x,y):
  c,z=self(x);target=self.frozen_norm(F.linear(y,self.fusion));loss=relative(c,target)
  if z is not None:loss=loss+relative(z.reshape(-1,self.layers,self.d4),y.reshape(-1,self.layers,self.d4)).mean(-1)
  return loss

def kl(student_logits,teacher_logits):
 """Exact full-vocabulary KL(p_teacher || p_student), one value per state."""
 t=F.log_softmax(teacher_logits.float(),dim=-1);s=F.log_softmax(student_logits.float(),dim=-1)
 return (t.exp()*(t-s)).sum(-1)

class ContextServing(nn.Module):
 """Fixed export graph returning pre-N4 fusion output (upstream applies N4)."""
 def __init__(self,kind,order,fc,adapter=None,layers=5):
  super().__init__();self.kind=kind;self.order=order;self.layers=layers
  self.register_buffer('fc',fc);self.register_buffer('adapter',adapter)
  self.input_size=fc.shape[1] if adapter is None else adapter.shape[0]*adapter.shape[2]
 def forward(self,x):
  if self.kind=='added' and self.order=='post':
   z=torch.stack([F.linear(a,w) for a,w in zip(x.chunk(self.layers,dim=-1),self.adapter)],dim=-2)
   return F.linear(rms(z).flatten(-2),self.fc)
  if self.order=='pre':
   x=rms(x.reshape(*x.shape[:-1],self.layers,-1)).flatten(-2) if self.kind=='added' else rms(x)
  y=F.linear(x,self.fc)
  return rms(y) if self.kind=='replacement' and self.order=='post' else y

def context_export(m):
 if m.spec.fusion=='added':
  if m.spec.order=='post':return m.fusion,torch.stack([a.weight for a in m.maps])
  return torch.cat([m.fusion[:,i*m.d4:(i+1)*m.d4].float()@a.weight.float() for i,a in enumerate(m.maps)],dim=1),None
 return m.map.weight,None
