"""Compare zero-state AdamW coordinate updates and verify the exact SGD identity."""
from pathlib import Path
import argparse,json,time
import torch
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--domain',required=True);a=p.parse_args();start=time.perf_counter();torch.set_num_threads(2)
x=torch.load(R/f'results/{a.domain}_gradient.pt',weights_only=True);out=[];lr=1e-4;eps=1e-8
wgrad=torch.stack([f.float().T@h.float() for f,h in zip(x['F'],x['H'])]);wclip=min(1.,1./(float(wgrad.norm())+1e-6));gclip=min(1.,1./(float(x['H'].float().norm())+1e-6))
for i,(f,w,h) in enumerate(zip(x['F'].float(),x['W'].float(),x['H'].float())):
 gw=f.T@h
 # AdamW zero state, first update, bias-corrected moments, zero weight decay.
 cw=gw*wclip;cg=h*gclip
 dgw=f@(-lr*cw/(cw.abs()+eps));dgd=-lr*cg/(cg.abs()+eps)
 u,_,_=torch.linalg.svd(f,full_matrices=False)
 alignment={str(k):dict(w_update=float((u[:,:k].T@dgw).square().sum()/dgw.square().sum()),direct_update=float((u[:,:k].T@dgd).square().sum()/dgd.square().sum())) for k in [16,64,256]}
 sgd=f@(-lr*gw);expected=-lr*(f@f.T)@h
 residual=float((sgd-expected).norm()/expected.norm().clamp_min(1e-20));assert residual<1e-4
 cosine=lambda a,b:float(torch.nn.functional.cosine_similarity(a.flatten(),b.flatten(),dim=0))
 out.append(dict(layer=i,fusion_output_top_subspace_energy=alignment,sgd_identity_relative_error=residual,adam_effective_update_cosine=cosine(dgw,dgd),adam_effective_update_norm_ratio=float(dgw.norm()/dgd.norm()),w_update_descent_cosine=cosine(dgw,-h),direct_update_descent_cosine=cosine(dgd,-h)))
(R/f'results/{a.domain}_gradient_analysis.json').write_text(json.dumps(dict(domain=a.domain,objective='AUF',provenance=x['provenance'],lr=lr,adam_epsilon=eps,weight_decay=0,gradient_clip_norm=1.,w_coordinate_clip_factor=wclip,g_coordinate_clip_factor=gclip,optimizer_state='zero moments; one mathematical AdamW step at identical fitted effective fusion, not resumed optimizer state',layers=out,speedup=None,interpretation='Coordinate dependence of the first update; not a measured training trajectory or proof of the cause of final quality differences.',analysis_seconds=time.perf_counter()-start),indent=2))
