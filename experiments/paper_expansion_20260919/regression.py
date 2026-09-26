"""Record-balanced normalized feature LS. NOT a solver for post-RMS context MSE.

For stream i: weight(record,token)=1/[N_record*(||y_i||²+1e-6)].
Accumulate H=sum(w*x*x^T), B=sum(w*y*x^T), solve W=B*pinv(H).
Use FP64 sufficient statistics and eigensolve; rank tolerance is recorded.
"""
import argparse,sys,time
from common import *
from cross_data import pair_record

def solve_stats(h,b,rtol):
    import torch
    eigen,u=torch.linalg.eigh((h+h.T)/2)
    cutoff=rtol*eigen[-1].clamp_min(0)
    keep=eigen>cutoff
    inv=torch.where(keep,eigen.reciprocal(),torch.zeros_like(eigen))
    w=(b@u*inv)@u.T
    return w,dict(rank=int(keep.sum()),dimension=len(eigen),cutoff=float(cutoff),
                  max_eigenvalue=float(eigen[-1]),min_eigenvalue=float(eigen[0]))

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--preflight',action='store_true');p.add_argument('--rtol',type=float,default=1e-10);a=p.parse_args()
    execution_guard(preflight=a.preflight)
    import torch
    from safetensors.torch import load_file,save_file
    m=read(resolve(a.manifest));c=read(ROOT/'experiments/dflash_phase2_20260913/configs'/f"{m['pair']}.json")
    assert m['fraction']==.25
    contract=digest(dict(manifest=m,rtol=a.rtol,code=source_hashes(),objective='feature_only_normalized_record_balanced'))
    run_id=m['pair']+'_weighted_ls'
    if not a.preflight:require_release(HERE/'validation'/f'{run_id}_release.json',contract)
    out=HERE/('preflight' if a.preflight else 'fits')/run_id;out.mkdir(parents=True,exist_ok=True)
    dt,ds=c['target_width_expected'],c['source_width_expected']
    torch.backends.cuda.matmul.allow_tf32=False
    items=m['items'][:8] if a.preflight else m['items']
    # One stream at a time limits FP64 accumulator memory; mmap input avoids copying caches.
    all_w=[];diagnostics=[];torch.cuda.synchronize();t0=time.perf_counter()
    for layer in range(5):
        h=torch.zeros(dt,dt,dtype=torch.float64,device='cuda');b=torch.zeros(ds,dt,dtype=torch.float64,device='cuda')
        for record in items:
            xx,yy=pair_record(record)
            x=xx[:,layer*dt:(layer+1)*dt].to(device='cuda',dtype=torch.float64)
            y=yy[:,layer*ds:(layer+1)*ds].to(device='cuda',dtype=torch.float64)
            w=1/(len(x)*(y.square().sum(-1)+1e-6))
            h.addmm_(x.T,x*w[:,None]);b.addmm_(y.T,x*w[:,None])
        weights,diag=solve_stats(h,b,a.rtol);assert torch.isfinite(weights).all()
        all_w.append(weights.cpu());diagnostics.append(diag)
        torch.save(dict(W=weights.cpu(),diagnostics=diag),out/f'stream_{layer}.pt')
        del h,b,weights
    w=torch.stack(all_w);torch.cuda.synchronize();seconds=time.perf_counter()-t0
    fusion=load_file(str(resolve(c['source_draft'])/'model.safetensors'))['fc.weight'].double()
    folded=torch.cat([f@wi for f,wi in zip(fusion.chunk(5,1),w)],1).bfloat16().contiguous()
    ex=out/'export';ex.mkdir(exist_ok=True);save_file({'fc.weight':folded},str(ex/'overrides.safetensors'))
    torch.save(dict(maps=w,fusion=fusion),out/'interface.pt')
    write(ex/'export.json',dict(pair=m['pair'],kind='fivew',base_draft=c['source_draft'],embedding_head_model=c['source_model'],layers=c['target_layers'],expansion_contract=contract))
    write(out/'summary.json',dict(complete=True,preflight=a.preflight,contract=contract,seconds=seconds,gpu_hours=seconds/3600,diagnostics=diagnostics,objective='feature only; no fused-context term',dtype='float64',rtol=a.rtol))

if __name__=='__main__':main()
