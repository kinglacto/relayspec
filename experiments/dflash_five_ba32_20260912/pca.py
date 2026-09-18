from common import *
import torch,time
for d in ['math','kicad','nanocoder']:
 t=time.perf_counter();moment=torch.zeros(5,2560,2560,dtype=torch.float64,device='cuda');count=0;files=[]
 for p in sorted((R/'features'/d).glob('*.pt')):
  s=torch.load(p,mmap=True,weights_only=True);batch=[]
  for i,row in enumerate(s['rows']):
   start=len(row['prompt_token_ids']);end=len(row['full_ids']);idx=[start,(start+end-1)//2,end-1];batch.append(s['features'][i][idx].reshape(3,5,2560))
  h=torch.cat(batch).cuda().double().transpose(0,1);moment+=h.transpose(1,2)@h;count+=h.shape[1];files.append(p.name)
 assert count==12288,(d,count)
 values,Q=torch.linalg.eigh(moment/count);basis=Q[:,:,-128:].flip(-1).float().cpu();err=(basis.transpose(1,2)@basis-torch.eye(128)).abs().max().item();assert err<1e-4
 torch.save({'basis':basis,'eigenvalues':values.cpu()},R/'setup'/f'{d}_pca.pt')
 put(R/'validation'/f'{d}_pca.json',{'samples':count,'positions':'response first/midpoint/last','uncentered':True,'orthogonality_error':err,'seconds':time.perf_counter()-t,'files':files})
 print('PCA_DONE',d,time.perf_counter()-t,flush=True)
