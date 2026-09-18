"""Small numeric validation of initialization, loss, masking, folding and gradients."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
import torch
from interfaces import Interface,Reconstruction
from modules import Mapper,Loss,MLPInference
from common import put,sha

def main():
 torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
 f=torch.randn(8,40,device='cuda');gain=torch.randn(8,device='cuda');m=Mapper(f,12,rank=4).cuda();old=Interface(f,12,'fivew').cuda()
 assert torch.equal(m.W,old.W)
 x=torch.randn(2,7,60,device='cuda');y=torch.randn(2,7,40,device='cuda');mask=torch.tensor([[1,1,1,0,0,0,0],[1,1,1,1,1,1,1]],device='cuda')
 loss=Loss(m,gain,1e-6);a=loss(x,y,mask);b=Reconstruction(old,gain,1e-6)(x,y,mask)
 torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
 yy=y.clone();yy[0,3:]=1000;torch.testing.assert_close(a,loss(x,yy,mask))
 a.backward();assert m.W.grad.abs().sum()>0 and m.B.grad.abs().sum()>0 and m.A.grad.abs().sum()==0
 with torch.no_grad():m.B.normal_(std=.1)
 ref=m(x).detach();deploy=MLPInference(m).cuda();actual=deploy(x).float()
 assert ((actual-ref).square().mean()/ref.square().mean()).item()<.001
 loss.zero_grad();loss(x,y,mask).backward();assert m.A.grad.abs().sum()>0
 # Check three-map EAGLE shape and finite objective separately.
 em=Mapper(torch.randn(8,24,device='cuda'),12,layers=3,mlp=False)
 el=Loss(em,torch.ones(8,device='cuda'),1e-6)(torch.randn(2,7,36,device='cuda'),torch.randn(2,7,24,device='cuda'),mask);el.backward();assert torch.isfinite(el)
 put(HERE/'validation/numeric.json',dict(passed=True,linear_initial_loss=float(a),reference_loss=float(b),folded_relative_mse=float((actual-ref).square().mean()/ref.square().mean()),tests=['same Xavier W','exact initial objective','padding mask','zero B gradient behavior','nonzero A gradient after B update','BF16 deployed path','three-map EAGLE objective'],code={p.name:sha(p) for p in HERE.glob('*.py')}))
if __name__=='__main__':main()
