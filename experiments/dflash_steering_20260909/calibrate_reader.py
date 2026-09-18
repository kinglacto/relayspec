"""Training-only constant-reading direction inside the learned input row space.
CPU sufficient; no model forward, gradient update, or evaluation fitting.
"""
from common import *
import torch,time
start=time.perf_counter();torch.set_num_threads(2)
s=torch.load(R/'modules'/DOMAIN/'fusion_r56/final.pt',weights_only=True,map_location='cpu');A=next(v.float() for k,v in s.items() if 'lora_A' in k);B=next(v.float() for k,v in s.items() if 'lora_B' in k)
Q,Ra=torch.linalg.qr(A.T,mode='reduced');Qb,Rb=torch.linalg.qr(B,mode='reduced');U,sv,Vh=torch.linalg.svd(Rb@Ra.T,full_matrices=False)
assert torch.allclose(Q.T@Q,torch.eye(56),atol=1e-5,rtol=1e-4)
paths=sorted((PREV/'features/full').glob('*.pt'));paths=[paths[i] for i in torch.linspace(0,len(paths)-1,32).round().long().tolist()]
first=torch.zeros(56,dtype=torch.float64);second=torch.zeros(56,56,dtype=torch.float64);n=0;ids=[]
for path in paths:
 x=torch.load(path,weights_only=True,mmap=True);z=(x['features'][0].float()@Q).double();first+=z.sum(0);second+=z.T@z;n+=len(z);ids.append(x['rows'][0]['group_id'])
mu=first/n;cov=second/n-mu[:,None]*mu[None,:];cov=(cov+cov.T)/2;lam=max(1e-8,.01*float(torch.trace(cov))/56)
q=torch.linalg.solve(cov+lam*torch.eye(56),mu);q/=q@mu;assert abs(float(q@mu)-1)<1e-8
nu=torch.tensor(json.loads((R/'results'/f'mean_{DOMAIN}.json').read_text())['mean'])
expected=(B@Ra.T).double()@mu;assert float((expected-nu).norm()/nu.norm())<1e-3
state={'reader_input':(Q.double()@q).float(),'reader_output':nu,'svd_input':Q@Vh[0],'svd_output':(Qb@U[:,0])*sv[0]}
torch.save(state,R/'results'/f'reader_{DOMAIN}.pt')
v=Vh[0].double();svmean=float(v@mu);svvar=float(v@cov@v)
put(R/'results'/f'reader_{DOMAIN}.json',{'passed':True,'training_group_ids':ids,'training_tokens':n,'source_shards':[str(p) for p in paths],'lambda':lam,'lambda_rule':'0.01*trace(covariance)/56, floor1e-8','rowspace_rank':56,'training_reader_mean':float(q@mu),'training_reader_std':max(0,float(q@cov@q))**.5,'training_svd1_scalar_mean':svmean,'training_svd1_scalar_std':max(0,svvar)**.5,'seconds':time.perf_counter()-start,'device':'CPU,2threads','fusion_checkpoint_sha256':sha(R/'modules'/DOMAIN/'fusion_r56/final.pt'),'no_evaluation_fitting':True})
print('READER_CALIBRATED',DOMAIN,n,time.perf_counter()-start)
