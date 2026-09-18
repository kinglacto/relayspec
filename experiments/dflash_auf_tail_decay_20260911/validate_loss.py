"""Reference cases and actual objective-path gradient/chunk checks; no GPU needed."""
import math,json,hashlib
from pathlib import Path
from types import SimpleNamespace
from collections import namedtuple
import torch
import objectives as o
R=Path(__file__).resolve().parent
def reference(correct,valid):
 first=next((j for j,(c,v) in enumerate(zip(correct,valid)) if v and not c),None)
 return [1. if first is None or j<=first else math.exp(-(j-first)/7) for j in range(len(correct))]
cases=[('all_correct',[1,1,1,1],[0,1,1,1]),('first_wrong',[1,0,1,0],[0,1,1,1]),('middle_wrong',[1,1,0,1],[0,1,1,1]),('last_wrong',[1,1,1,0],[0,1,1,1]),('padding_not_failure',[0,1,0,1],[0,1,0,1]),('all_padding',[0,0,0,0],[0,0,0,0])]
records=[]
for name,c,v in cases:
 got=o.tail_weights(torch.tensor([c],dtype=torch.bool),torch.tensor([v],dtype=torch.bool))[0]
 want=torch.tensor(reference(c,v));torch.testing.assert_close(got,want)
 assert not got.requires_grad
 records.append({'case':name,'correct':c,'valid':v,'weights':got.tolist()})
# Inject return containers only; call the actual production objective function.
fields='ce_loss_num tv_loss_num loss_den target_probability_num correct_num accuracy_den selector_ce_num selector_probability_num selector_correct_num selector_weight_den selector_covered_num'
o.DFlashObjectiveTerms=namedtuple('Terms',fields)
o.SelectorTerms=SimpleNamespace(zeros=lambda x:SimpleNamespace(**{k:x.new_zeros(()) for k in ['ce_num','probability_num','correct_num','weight_den','covered_num']}))
model=SimpleNamespace(lm_head=torch.nn.Identity(),draft_model=SimpleNamespace(),lk_loss_type='ce',_selector_objective_enabled=False)
torch.manual_seed(42)
x=torch.randn(2,4,16,9,dtype=torch.float64,requires_grad=True);y=torch.randint(0,9,(2,4,16));m=torch.ones_like(y,dtype=torch.float64);m[:,:,0]=0;m[1,3,10:]=0
terms=o._dflash_objective_chunk_terms(model,x,y,m,y);loss=terms.ce_loss_num/terms.loss_den;grad=torch.autograd.grad(loss,x)[0]
w=torch.tensor([[reference(c.tolist(),v.tolist()) for c,v in zip(cs,vs)] for cs,vs in zip(x.argmax(-1)==y,m.bool())],dtype=torch.float64)*m
ce=torch.nn.functional.cross_entropy(x.reshape(-1,9),y.reshape(-1),reduction='none').reshape_as(y)
ref=(ce*w).sum()/w.sum();gref=torch.autograd.grad(ref,x)[0]
torch.testing.assert_close(loss,ref,rtol=1e-6,atol=1e-7);torch.testing.assert_close(grad,gref,rtol=1e-6,atol=1e-7)
chunks=[o._dflash_objective_chunk_terms(model,x[:,i:i+2],y[:,i:i+2],m[:,i:i+2],y[:,i:i+2]) for i in [0,2]]
cl=sum(t.ce_loss_num for t in chunks)/sum(t.loss_den for t in chunks);cg=torch.autograd.grad(cl,x)[0]
torch.testing.assert_close(cl,loss);torch.testing.assert_close(cg,grad)
assert torch.equal(grad[m==0],torch.zeros_like(grad[m==0]))
result={'passed':True,'cases':records,'actual_loss':float(loss.detach()),'scalar_reference_loss':float(ref.detach()),'gradient_max_error':float((grad-gref).abs().max()),'chunk_gradient_max_error':float((grad-cg).abs().max()),'objective_sha256':hashlib.sha256((R/'objectives.py').read_bytes()).hexdigest()}
(R/'validation').mkdir(exist_ok=True);(R/'validation/loss.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
