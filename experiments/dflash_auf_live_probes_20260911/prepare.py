"""Training-only mean calibration; exact FP64 low-rank SVD; static BF16 exports.
No labels optimized, no evaluation selection, frozen AUF checkpoints.
"""
from common import *
import torch,time
from safetensors.torch import load_file,save_file
V=['svd1','svd2','svd4','without_svd2','mean','centered','radial','tangent']
torch.backends.cuda.matmul.allow_tf32=False
start=time.perf_counter();E=R.parent
p=E/'dflash_auf_scale_20260910/modules'/DOMAIN/'seen_16000/final.pt'
if DOMAIN=='nanocoder':p=E/'dflash_nanocoder_sampled_auf_20260911/modules/full/fusion_r56/final.pt'
s=torch.load(p,weights_only=True,map_location='cuda');assert len(s)==2
A=next(v.double() for k,v in s.items() if 'lora_A' in k);B=next(v.double() for k,v in s.items() if 'lora_B' in k)
assert A.shape==(56,12800) and B.shape==(2560,56)
Qb,Rb=torch.linalg.qr(B);Qa,Ra=torch.linalg.qr(A.T);U,S,Vh=torch.linalg.svd(Rb@Ra.T,full_matrices=False)
W=B@A;reconstructed=(Qb@U*S)@(Vh@Qa.T);error=float((W-reconstructed).norm()/W.norm());assert error<1e-10
prior=json.loads((E/'dflash_auf_followup_20260911/results'/f'probe_{DOMAIN}.json').read_text())
assert prior['passed'] and prior['geometry']['individual']['checkpoint_sha256']==sha(p)
mu=torch.tensor(prior['geometry']['individual']['training_mean'],device='cuda',dtype=torch.float64)
trainids={x['group_id'] for x in json.loads((R/'setup'/f'{DOMAIN}_train.json').read_text())}
assert set(prior['calibration_ids'])<=trainids
state=load_file(PAIR/'draft/model.safetensors');F0=state['fc.weight'].cuda().double()
updates={f'svd{k}':(Qb@U[:,:k]*S[:k])@(Vh[:k]@Qa.T) for k in [1,2,4]}
updates.update(without_svd2=W-updates['svd2'],centered=W)
assert torch.allclose(updates['svd2']+updates['without_svd2'],W,atol=1e-12,rtol=1e-10)
checks={}
for v in V:
 dst=R/'exports'/DOMAIN/v;dst.mkdir(parents=True,exist_ok=True)
 delta=updates.get(v,torch.zeros_like(W));out=dict(state);out['fc.weight']=(F0+delta).to(device='cpu',dtype=torch.bfloat16).contiguous()
 save_file(out,str(dst/'model.safetensors'));(dst/'config.json').write_text((PAIR/'draft/config.json').read_text())
 if v in ['mean','centered','radial','tangent']:torch.save(((-mu) if v=='centered' else mu).float().cpu(),dst/'context_bias.pt')
 checks[v]={'weight_sha256':sha(dst/'model.safetensors'),'weight_finite':bool(torch.isfinite(out['fc.weight']).all()),'dynamic':v in ['radial','tangent']}
 assert checks[v]['weight_finite']
# Analytic partition and epsilon-aware Jacobian audit on representative vectors.
gen=torch.Generator(device='cuda').manual_seed(42);u=torch.randn(32,2560,device='cuda',dtype=torch.float64,generator=gen);b=mu
rad=(u*b).sum(-1,keepdim=True)/u.square().sum(-1,keepdim=True)*u;tan=b-rad
assert torch.allclose(rad+tan,b.expand_as(u),atol=1e-10,rtol=1e-10)
assert (tan*u).sum(-1).abs().max()<1e-8
u[0]=0;rad=(u*b).sum(-1,keepdim=True)/u.square().sum(-1,keepdim=True).clamp_min(1e-20)*u;assert torch.isfinite(rad).all() and rad[0].abs().max()==0
put(R/'validation'/f'prepare_{DOMAIN}.json',{'passed':True,'checkpoint':str(p),'checkpoint_sha256':sha(p),'svd_relative_error':error,'singular_values':S.cpu().tolist(),'calibration_ids':prior['calibration_ids'],'calibration_positions':prior['calibration_response_positions'],'exports':checks,'seconds':time.perf_counter()-start,'new_training_seconds':0,'runtime_sha256':sha(R/'intervention_runtime.py')})
print('PREPARED',DOMAIN,flush=True)
