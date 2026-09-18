"""Audit pinned upstream positional CE, including padding and post-failure labels."""
from common import *
import torch,types
from torch.nn import functional as F
_,Online,_=load_upstream()
obj=types.SimpleNamespace(lm_head=torch.nn.Identity(),draft_model=types.SimpleNamespace(),loss_type='dflash',loss_decay_gamma=7.,block_size=16,lk_loss_type='ce',_selector_objective_enabled=False)
torch.manual_seed(7);z=torch.randn(2,3,16,19,requires_grad=True);y=torch.randint(19,(2,3,16))
checks=[]
for label,mask in [('full',torch.ones(2,3,16)),('padded',torch.cat([torch.ones(2,3,9),torch.zeros(2,3,7)],-1)),('all_masked',torch.zeros(2,3,16))]:
 mask[:,:,0]=0
 terms=Online._dflash_objective_chunk_terms(obj,z,y,mask,y)
 ce=F.cross_entropy(z.reshape(-1,19),y.reshape(-1),reduction='none').reshape_as(y)
 w=mask*torch.exp(-(torch.arange(16)-1).clamp(min=0)/7.)
 torch.testing.assert_close(terms.ce_loss_num,(ce*w).sum());torch.testing.assert_close(terms.loss_den,w.sum())
 g=torch.autograd.grad(terms.ce_loss_num,z,retain_graph=True)[0]
 assert torch.isfinite(g).all();assert (g[mask==0]==0).all()
 checks.append(dict(case=label,passed=True,numerator=float(terms.ce_loss_num.detach()),denominator=float(terms.loss_den)))
assert w.sum()==0
put(R/'validation/loss.json',dict(passed=True,checks=checks,source_sha256=sha(UP/'specforge/algorithms/common/dflash_family_model.py'),formula='sum m_j exp(-max(j-1,0)/7) CE_j / sum m_j exp(-max(j-1,0)/7); j is zero-based including known anchor slot',output_agreement_checked=False,output_length_validity_checked=False))
print('LOSS_CHECK_PASSED',flush=True)
