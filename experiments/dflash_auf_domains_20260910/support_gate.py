from model import *
from types import SimpleNamespace
from objectives import configure
load_upstream()
m=SimpleNamespace(lm_head=torch.nn.Identity(),draft_model=SimpleNamespace(candidate_selector=None),lk_loss_type='ce',_selector_objective_enabled=False)
configure(m,'auf');cases=[]
for failure in [None,1,3,5]:
 labels=torch.zeros(1,1,6,dtype=torch.long);logits=torch.zeros(1,1,6,3,requires_grad=True)
 with torch.no_grad():
  logits[...,0]=2
  if failure is not None:logits[0,0,failure,1]=4
 weights=torch.tensor([[[0.,1,1,1,1,1]]]);terms=m._dflash_objective_chunk_terms(logits,labels,weights,labels)
 expected=weights.clone()
 if failure is not None:expected[...,failure+1:]=0
 ce=F.cross_entropy(logits.reshape(-1,3),labels.flatten(),reduction='none').reshape_as(weights)
 reference=(ce*expected).sum();assert torch.allclose(terms.ce_loss_num,reference) and terms.loss_den==expected.sum()
 terms.ce_loss_num.backward();assert (logits.grad[expected==0]==0).all()
 cases.append({'first_failure':failure,'weights':expected.flatten().tolist(),'loss_sum':float(reference.detach())})
# Invalid/padding positions must not terminate the valid prefix.
logits=torch.tensor([[[[0.,4,0],[4.,0,0],[0.,4,0],[4.,0,0]]]],requires_grad=True);labels=torch.zeros(1,1,4,dtype=torch.long);weights=torch.tensor([[[0.,1,0,1]]]);terms=m._dflash_objective_chunk_terms(logits,labels,weights,labels);assert terms.loss_den==2
put(R/'validation'/f'{DOMAIN}_support.json',{'passed':True,'cases':cases,'padding_ignored':True,'invalid_gradients_zero':True})
print('SUPPORT_PASS',cases)
