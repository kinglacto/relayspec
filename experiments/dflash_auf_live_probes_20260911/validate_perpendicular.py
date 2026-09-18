from common import *
import torch
u=torch.randn(16,2560,dtype=torch.float64);c=torch.randn_like(u);u[0]=0
parallel=(c*u).sum(-1,keepdim=True)/u.square().sum(-1,keepdim=True).clamp_min(1e-20)*u
p=c-parallel
assert torch.allclose(p+parallel,c,atol=1e-12,rtol=1e-12)
assert (p*u).sum(-1).abs().max()<1e-10
assert torch.equal(p[0],c[0])
put(R/'validation/perpendicular_algebra.json',{'passed':True,'zero_shift_preserves_correction':True,'orthogonal_residual':True,'reconstruction':True})
print('PERPENDICULAR_ALGEBRA_PASSED')
