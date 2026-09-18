"""CPU algebra tests. Does not authorize a GPU run or create release receipts."""
import torch
from modules import IdentityMapper,EagleMSE
for layers in [3,5]:
 torch.manual_seed(42);f=torch.randn(8,layers*8);m=IdentityMapper(f,layers,mlp=layers==5,rank=4);x=torch.randn(2,7,layers*8)
 torch.testing.assert_close(m.map_features(x),x)
 torch.testing.assert_close(m(x),torch.nn.functional.linear(x,f))
 if layers==3:
  loss=EagleMSE(f,torch.ones(8),1e-6);mask=torch.ones(2,7)
  assert loss(x,x,mask).item()==0
  value=loss(x,x+.1,mask);value.backward();assert torch.isfinite(loss.maps.grad).all()
 else:
  m(x).square().mean().backward();assert m.B.grad.abs().sum()>0 and m.A.grad.abs().sum()==0
print('Identity initialization, zero reconstruction loss and gradients passed.')
