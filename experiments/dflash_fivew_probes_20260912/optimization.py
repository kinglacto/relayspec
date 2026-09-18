"""Compare zero-moment Adam updates using an ACTUAL AUF effective-weight gradient.
Input: F [5,d,d], W [5,d,d], H=dL/dG [5,d,d], batch/anchor/checkpoint provenance.
H must come from identical effective weights and canonical AUF batch, not surrogate CE.
This is a first-step coordinate comparison, not resumed Adam or a training result.
"""
import argparse,torch
from probes import put,digest
p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--lr',type=float,default=1e-4);a=p.parse_args()
x=torch.load(a.input,weights_only=True);assert x['provenance'] and x['objective']=='auf'
f,w,h=[x[k].float() for k in ('F','W','H')];assert f.shape==w.shape==h.shape
wp=torch.nn.Parameter(w.clone());gp=torch.nn.Parameter(f@w)
wp.grad=f.transpose(-1,-2)@h;gp.grad=h.clone()
# Same recipe: global clipping before zero-state AdamW, wd=0.
for par in (wp,gp):
 torch.nn.utils.clip_grad_norm_([par],1.)
 torch.optim.AdamW([par],lr=a.lr,weight_decay=0).step()
dw=f@(wp.detach()-w);dg=gp.detach()-f@w
put(a.output,{'source_sha256':digest(a.input),'provenance':x['provenance'],'optimizer_state':'fresh zero moments','speedup':None,
 'effective_update_cosine':float(torch.nn.functional.cosine_similarity(dw.flatten(),dg.flatten(),dim=0)),
 'fivew_effective_update_norm':float(dw.norm()),'delta_effective_update_norm':float(dg.norm()),
 'sgd_identity_error':float((f@(f.transpose(-1,-2)@h)-(f@f.transpose(-1,-2))@h).norm())})
