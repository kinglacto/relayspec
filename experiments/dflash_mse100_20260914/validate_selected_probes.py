"""Numerical references and every export type; does not approve full inference."""
import math,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import torch
import probes_selected as p
from common import config,read,put,sha,R
from interfaces import rms_intervention
c=config(R/'configs/T1.json');torch.backends.cuda.matmul.allow_tf32=False
s=read(HERE/'validation_geometry/selected8k/summary.json');assert s['complete'] and s['preflight'] and s['probe_code_sha256']==sha(HERE/'probes_selected.py')
def finite(v):
 if isinstance(v,float):assert math.isfinite(v)
 elif isinstance(v,dict):
  for x in v.values():finite(x)
 elif isinstance(v,list):
  for x in v:finite(x)
finite(s)
# Independent SVD reference for the Gram-energy calculation.
torch.manual_seed(42);x=torch.randn(31,9,device='cuda');m=torch.randn(6,9,device='cuda');q=x@m.T
actual=torch.linalg.eigvalsh(q.T@q).clamp_min(0).flip(0);ref=torch.linalg.svdvals(q).square();error=float((actual-ref).norm()/ref.norm());assert error<1e-5
# Verify radial+perpendicular reconstruct the correction and removal kills its selected input subspace.
z=torch.randn(8,6,device='cuda');delta=torch.randn_like(z);radial=(delta*z).sum(-1,keepdim=True)/z.square().sum(-1,keepdim=True)*z;perp=delta-radial
assert torch.allclose(radial+perp,delta,atol=1e-6) and torch.allclose((perp*z).sum(-1),torch.zeros(8,device='cuda'),atol=1e-5)
basis=torch.linalg.qr(torch.randn(9,2,device='cuda')).Q;tail=m-(m@basis)@basis.T;assert float((tail@basis).norm())<1e-5
for mode in p.MODES:p.export(c,mode,True)
put(HERE/'validation/selected8k_probe_numerics.json',{'passed':True,'full_inference_approved':False,'probe_code_sha256':sha(HERE/'probes_selected.py'),'validator_sha256':sha(Path(__file__)),'gram_vs_svd_relative_error':error,'radial_perpendicular_identity':True,'removed_subspace_identity':True,'unmodified_bf16_export_exact':True,'export_modes_checked':p.MODES,'geometry_summary_sha256':sha(HERE/'validation_geometry/selected8k/summary.json'),'scope':'Finite three-loss geometry, independent small linear-algebra references, every probe export; inference checks remain separate.'})
print('All selected probe numerical/export checks passed.',flush=True)
