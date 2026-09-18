"""Analyze singular energy of learned fusion updates; no evaluation-driven selection."""
from common import *
import torch,time
from safetensors import safe_open

def tensor(path,key):
    with safe_open(path,framework='pt',device='cpu') as f:return f.get_tensor(key).float().cuda()
def analyze(w):
    # Left Gram eigensystem avoids a large rectangular SVD workspace.
    gram=w@w.T
    e=torch.linalg.eigvalsh(gram).clamp_min(0).flip(0)
    total=e.sum();assert total>0
    cum=e.cumsum(0)/total
    return {'shape':list(w.shape),'squared_frobenius_norm':float(total),
            'energy_by_rank':{str(r):float(cum[min(r,len(cum))-1]) for r in [1,8,16,32,56,64,112,128,224,256,512,1024,2048,2560]},
            'ranks_for_energy':{str(q):int(torch.searchsorted(cum,torch.tensor(q,device='cuda')))+1 for q in [.5,.9,.95,.99]},
            'eigenvalues':e.cpu().tolist()}
def main():
    torch.manual_seed(19);torch.backends.cuda.matmul.allow_tf32=False
    a=torch.randn(10,3,device='cuda');b=torch.randn(3,8,device='cuda');w=a@b
    actual=analyze(w);s=torch.linalg.svdvals(w)
    assert abs(actual['energy_by_rank']['1']-float(s[0].square()/s.square().sum()))<1e-5
    assert actual['energy_by_rank']['8']>.99999
    zero=torch.zeros_like(w)
    # The zero update is explicitly rejected rather than producing a fictitious rank.
    try:analyze(zero)
    except AssertionError:pass
    else:raise AssertionError('Zero energy should be undefined')
    put(R/'validation/spectrum.json',{'passed':True,'known_rank':3,'reference':'torch.linalg.svdvals on 10x8 rank-3 matrix','tf32':False})
    base=tensor(str(PAIR/'draft/model.safetensors'),'fc.weight')
    records={};t=time.perf_counter()
    for label,path in [('full_direct',R/'exports/full/fusion_full/model.safetensors'),('full_mapped',PREV/'exports/full/mapper/model.safetensors')]+[(k,R/f'exports/full/{k}/model.safetensors') for k in ['fusion_r56','fusion_r112','fusion_r224']]:
        w=tensor(str(path),'fc.weight');records[label]=analyze(w-base)
        records[label]['relative_update_norm']=float(torch.linalg.vector_norm(w-base)/torch.linalg.vector_norm(base))
        records[label]['export_sha256']=sha(path)
        print(label,records[label]['ranks_for_energy'],flush=True)
    put(R/'results/spectrum.json',{'variants':records,'seconds':time.perf_counter()-t,
        'interpretation':'Spectrum of BF16-exported weight difference, not evidence that singular energy predicts acceptance. BF16 merge rounding can add numerical rank to a low-rank update.'})
if __name__=='__main__':main()
