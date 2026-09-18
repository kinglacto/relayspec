"""Audited native verifier plus explicit interface-presence assertions."""
from safe_benchmark_worker import SafeWorker
class DirectWorker(SafeWorker):
 def sd_assert_sharing(self):
  result=super().sd_assert_sharing()
  import os,torch
  d=self.model_runner.drafter.model;path=os.environ.get('SD_DIRECT_MLP')
  assert hasattr(d,'direct_A')==bool(path),'Requested nonlinear interface was not installed'
  if path:
   x=torch.load(path,weights_only=True,map_location='cpu')
   assert torch.equal(d.direct_A.cpu(),x['A'].bfloat16()) and torch.equal(d.direct_B.cpu(),x['B'].bfloat16())
   assert float(d.direct_B.float().norm())>0,'Nonlinear export is a no-op'
   result.update(nonlinear_loaded=True,B_norm=float(d.direct_B.float().norm()))
  else:result['nonlinear_loaded']=False
  print('SD_DIRECT_INTERFACE',result,flush=True)
  return result
