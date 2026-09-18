import unittest,torch
from probes import variant,fold,norm,radial
class MathTests(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(42);self.f=[torch.randn(4,4,dtype=torch.float64) for _ in range(5)];self.w=[torch.eye(4)+torch.randn(4,4)*.1 for _ in range(5)];self.f=[x.float() for x in self.f]
 def test_endpoints(self):
  f,w=self.f,self.w
  torch.testing.assert_close(variant(f,w,'strength',alpha=0),torch.cat(f,1))
  torch.testing.assert_close(variant(f,w,'strength',alpha=1),fold(f,w))
  torch.testing.assert_close(variant(f,w,'reparameterized'),fold(f,w))
  for kind in ('whole_rank','delta_rank'):torch.testing.assert_close(variant(f,w,kind,rank=4),fold(f,w))
 def test_projector_partition(self):
  f,w=self.f,self.w
  for kinds in [('fusion_top','fusion_complement'),('shift_top','shift_complement')]:
   q=torch.linalg.qr(torch.randn(4,2)).Q
   total=sum(variant(f,w,k,rank=2,projector=q) for k in kinds)-torch.cat(f,1)
   torch.testing.assert_close(total,fold(f,w))
 def test_norm(self):
  z=torch.randn(8,4,dtype=torch.float64);d=torch.randn_like(z);g=torch.randn(4,dtype=torch.float64);eps=1e-6
  r=radial(d,z);torch.testing.assert_close(((d-r)*z).sum(-1),torch.zeros(8,dtype=z.dtype),atol=1e-12,rtol=0)
  s=(z.square().mean(-1,keepdim=True)+eps).sqrt();j=g*(d/s-z*(z*d).sum(-1,keepdim=True)/(4*s**3))
  fd=(norm(z+1e-5*d,g,eps)-norm(z-1e-5*d,g,eps))/2e-5
  torch.testing.assert_close(j,fd)
if __name__=='__main__':unittest.main()
