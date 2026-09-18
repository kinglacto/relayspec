"""Rectangular interfaces. Frozen fusion preserved; no LoRA in the body-only fc."""
import math,time
import torch
from torch import nn
from torch.nn import functional as F

def initial_maps(ds,dt,seed=42,device='cpu'):
 g=torch.Generator(device=device).manual_seed(seed)
 out=torch.empty(5,ds,dt,device=device)
 for w in out:nn.init.xavier_uniform_(w,generator=g)
 return out

class Interface(nn.Module):
 def __init__(self,fusion,target_width,kind,seed=42):
  super().__init__();started=time.perf_counter();ds=fusion.shape[0]
  assert fusion.shape==(ds,5*ds)
  self.kind=kind;self.ds=ds;self.dt=target_width
  self.register_buffer('fusion',fusion.detach().float().clone())
  self.register_buffer('initial',initial_maps(ds,target_width,seed,device=str(fusion.device)))
  if kind=='fivew':self.W=nn.Parameter(self.initial.clone())
  elif kind.startswith('ba'):
   rank=int(kind[2:]);assert 0<rank<=min(ds,target_width)
   u,s,v=torch.linalg.svd(self.initial,full_matrices=False)
   root=s[:,:rank].sqrt();self.B=nn.Parameter(u[:,:,:rank]*root[:,None,:]);self.A=nn.Parameter(root[:,:,None]*v[:,:rank,:])
  elif kind=='fusion':self.G=nn.Parameter(self.initial_fused())
  elif kind=='joint':self.J=nn.Parameter(torch.block_diag(*self.initial))
  else:raise ValueError(kind)
  if fusion.is_cuda:torch.cuda.synchronize(fusion.device)
  self.initialization_seconds=time.perf_counter()-started
 def initial_fused(self):return torch.cat([f@w for f,w in zip(self.fusion.chunk(5,1),self.initial)],dim=1)
 def maps(self):
  if self.kind=='fivew':return self.W
  if self.kind.startswith('ba'):return self.B@self.A
  raise ValueError('Only five-W/BA have five source-feature outputs')
 def map_features(self,x):
  z=torch.einsum('...id,iod->...io',x.reshape(*x.shape[:-1],5,self.dt).float(),self.maps())
  return z.flatten(-2)
 def folded(self):
  if self.kind=='fusion':return self.G
  if self.kind=='joint':return self.fusion@self.J
  return torch.cat([f@w for f,w in zip(self.fusion.chunk(5,1),self.maps())],1)
 def forward(self,x):
  # Training factorization remains explicit; export folds all linear maps.
  if self.kind in ['fivew'] or self.kind.startswith('ba'):
   return F.linear(self.map_features(x),self.fusion)
  return F.linear(x.float(),self.folded())

def relative_mse(a,b):return (a-b).square().sum(-1)/(b.square().sum(-1)+1e-6)
class Reconstruction(nn.Module):
 def __init__(self,interface,gain,eps):
  super().__init__();assert interface.kind=='fivew';self.interface=interface
  self.register_buffer('gain',gain.detach().float());self.eps=eps
 def norm(self,x):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+self.eps)*self.gain
 def forward(self,x,y,mask):
  ds=self.interface.ds;z=self.interface.map_features(x)
  layer=relative_mse(z.reshape(*z.shape[:-1],5,ds),y.reshape(*y.shape[:-1],5,ds)).mean(-1)
  context=relative_mse(self.norm(F.linear(z,self.interface.fusion)),self.norm(F.linear(y,self.interface.fusion)))
  return (((layer+context)*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()

def rms_intervention(x,full,initial,mode):
 z0=F.linear(x,initial);delta=F.linear(x,full)-z0
 radial=(delta.float()*z0.float()).sum(-1,keepdim=True)/z0.float().square().sum(-1,keepdim=True).clamp_min(1e-12)*z0.float()
 if mode=='radial':return (z0.float()+radial).to(x.dtype)
 if mode=='perpendicular':return (z0.float()+delta.float()-radial).to(x.dtype)
 if mode=='hook_control':return (z0.float()+delta.float()).to(x.dtype)
 raise ValueError(mode)
