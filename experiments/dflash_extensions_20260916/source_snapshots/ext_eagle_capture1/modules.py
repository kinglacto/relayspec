"""Custom transfer interfaces; upstream draft bodies and verification remain frozen."""
import torch
from torch import nn
from torch.nn import functional as F

class Mapper(nn.Module):
 def __init__(self,fusion,target_width,layers=5,rank=256,mlp=True):
  super().__init__(); self.layers=layers;self.ds=fusion.shape[0];self.dt=target_width;self.rank=rank;self.mlp=mlp
  assert fusion.shape==(self.ds,layers*self.ds)
  self.register_buffer('fusion',fusion.detach().float().clone())
  gen=torch.Generator(device=fusion.device).manual_seed(42)
  w=torch.empty(layers,self.ds,target_width,device=fusion.device,dtype=torch.float32)
  for v in w:nn.init.xavier_uniform_(v,generator=gen)
  self.W=nn.Parameter(w)
  if mlp:
   a=torch.empty(layers,rank,target_width,device=fusion.device,dtype=torch.float32)
   for v in a:nn.init.xavier_uniform_(v,generator=gen)
   self.A=nn.Parameter(a);self.B=nn.Parameter(torch.zeros(layers,self.ds,rank,device=fusion.device))
 def map_features(self,x):
  h=x.reshape(*x.shape[:-1],self.layers,self.dt).to(self.W.dtype)
  y=torch.einsum('...id,iod->...io',h,self.W)
  if self.mlp:
   z=F.silu(torch.einsum('...id,ird->...ir',h,self.A))
   y=y+torch.einsum('...ir,ior->...io',z,self.B)
  return y.flatten(-2)
 def forward(self,x):return F.linear(self.map_features(x),self.fusion)
 def folded(self):return torch.cat([f@w for f,w in zip(self.fusion.chunk(self.layers,1),self.W)],1)

class Loss(nn.Module):
 def __init__(self,mapper,gain,eps):
  super().__init__();self.interface=mapper;self.register_buffer('gain',gain.detach().float());self.eps=eps
 def norm(self,x):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+self.eps)*self.gain
 def forward(self,x,y,mask):
  def distance(a,b):return (a-b).square().sum(-1)/(b.square().sum(-1)+1e-6)
  m=self.interface;z=m.map_features(x)
  perlayer=distance(z.reshape(*z.shape[:-1],m.layers,m.ds),y.reshape(*y.shape[:-1],m.layers,m.ds)).mean(-1)
  context=distance(self.norm(F.linear(z,m.fusion)),self.norm(F.linear(y,m.fusion)))
  return (((perlayer+context)*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()

class MLPInference(nn.Module):
 """Fold the linear path and each F_i B_i once; retain only small nonlinear branches."""
 def __init__(self,m):
  super().__init__();self.layers=m.layers;self.dt=m.dt
  self.register_buffer('linear',m.folded().detach().to(torch.bfloat16))
  self.register_buffer('A',m.A.detach().to(torch.bfloat16))
  self.register_buffer('FB',torch.stack([f@b for f,b in zip(m.fusion.chunk(m.layers,1),m.B)]).detach().to(torch.bfloat16))
 def forward(self,x):
  x=x.to(self.linear.dtype);h=x.reshape(*x.shape[:-1],self.layers,self.dt)
  z=F.silu(torch.einsum('...id,ird->...ir',h,self.A))
  return F.linear(x,self.linear)+torch.einsum('...ir,ior->...o',z,self.FB)
