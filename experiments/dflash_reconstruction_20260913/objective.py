import torch
from torch import nn
from torch.nn import functional as F
class Reconstruction(nn.Module):
 def __init__(self,fc,gain,eps):
  super().__init__();self.register_buffer('fc',fc.float());self.register_buffer('gain',gain.float());self.eps=eps
  self.width=fc.shape[0];assert fc.shape[1]==5*self.width
  self.maps=nn.Parameter(torch.eye(self.width).repeat(5,1,1))
 def norm(self,z):return z*torch.rsqrt(z.square().mean(-1,keepdim=True)+self.eps)*self.gain
 def mapped(self,x):return torch.einsum('bpid,pod->bpio',x.reshape(*x.shape[:-1],5,self.width).transpose(1,2),self.maps).transpose(1,2).flatten(-2)
 def forward(self,x,y,mask):
  # [examples, positions, five*width]; FP32 reduction, equal example weight.
  z=self.mapped(x);dif=(z-y).reshape(*z.shape[:-1],5,self.width)
  yr=y.reshape(*y.shape[:-1],5,self.width)
  layer=(dif.square().sum(-1)/(yr.square().sum(-1)+1e-6)).mean(-1)
  c=self.norm(F.linear(z,self.fc));ref=self.norm(F.linear(y,self.fc))
  context=(c-ref).square().sum(-1)/(ref.square().sum(-1)+1e-6)
  return (((layer+context)*mask).sum(-1)/mask.sum(-1).clamp_min(1)).mean()
 def folded(self):return torch.cat([f@w for f,w in zip(self.fc.chunk(5,1),self.maps)],1)
def check():
 torch.manual_seed(42);m=Reconstruction(torch.randn(4,20),torch.rand(4)+.5,1e-6);x=torch.randn(2,3,20);mask=torch.tensor([[1,1,1],[1,0,0.]])
 assert m(x,x,mask).item()<1e-10
 with torch.no_grad():m.maps.add_(torch.randn_like(m.maps)*.03)
 z=m.mapped(x);explicit=torch.cat([F.linear(a,w) for a,w in zip(x.chunk(5,-1),m.maps)],-1)
 assert torch.allclose(z,explicit,atol=1e-6)
 assert torch.allclose(F.linear(z,m.fc),F.linear(x,m.folded()),atol=1e-5)
 y=torch.randn_like(x);l=m(x,y,mask);l.backward();assert l>0 and torch.isfinite(m.maps.grad).all()
 x2=x.clone();y2=y.clone();x2[1,1:]=1000;y2[1,1:]=-2000
 assert torch.allclose(m(x2,y2,mask),l)
 return {'zero_reference':True,'column_orientation':True,'folding':True,'finite_gradient':True,'padding_invariance':True,'loss':float(l)}
if __name__=='__main__':print(check())
