"""Random-rowspace control for the training-only constant-reader probe."""
from common import *
import torch,time
start=time.perf_counter();torch.set_num_threads(2)
Q=torch.linalg.qr(torch.randn(12800,56,generator=torch.Generator().manual_seed(20260909)),mode='reduced').Q
assert torch.allclose(Q.T@Q,torch.eye(56),atol=1e-5,rtol=1e-4)
paths=sorted((PREV/'features/full').glob('*.pt'));paths=[paths[i] for i in torch.linspace(0,len(paths)-1,32).round().long().tolist()]
first=torch.zeros(56,dtype=torch.float64);second=torch.zeros(56,56,dtype=torch.float64);n=0;ids=[]
for path in paths:
 x=torch.load(path,weights_only=True,mmap=True);z=(x['features'][0].float()@Q).double();first+=z.sum(0);second+=z.T@z;n+=len(z);ids.append(x['rows'][0]['group_id'])
m=first/n;C=second/n-m[:,None]*m[None,:];C=(C+C.T)/2;lam=max(1e-8,.01*float(torch.trace(C))/56)
q=torch.linalg.solve(C+lam*torch.eye(56),m);q/=q@m;assert abs(float(q@m)-1)<1e-8
mean=json.loads((R/'results'/f'mean_{DOMAIN}.json').read_text());assert ids==mean['training_group_ids']
state={'reader_input':(Q.double()@q).float(),'reader_output':torch.tensor(mean['mean'])}
torch.save(state,R/'results'/f'random_reader_{DOMAIN}.pt')
put(R/'results'/f'random_reader_{DOMAIN}.json',dict(passed=True,training_group_ids=ids,training_tokens=n,seed=20260909,rowspace='independent Gaussian QR,56 dimensions',lambda_value=lam,training_reader_mean=float(q@m),training_reader_std=max(0,float(q@C@q))**.5,seconds=time.perf_counter()-start,device='CPU,2threads',no_evaluation_fitting=True))
print('RANDOM_READER_CALIBRATED',DOMAIN,n,time.perf_counter()-start)
