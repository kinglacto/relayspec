"""Post-training SVD compression of the direct fusion update, not its base weight."""
from common import *
import torch,time
from safetensors.torch import load_file,save_file

def factors(delta,rank):
    _,u=torch.linalg.eigh(delta@delta.T)
    b=u[:,-rank:].flip(1).contiguous();a=(b.T@delta).contiguous()
    return b,a

def main():
    torch.manual_seed(12);torch.backends.cuda.matmul.allow_tf32=False
    w=torch.randn(10,8,device='cuda');b,a=factors(w,2);ss=torch.linalg.svdvals(w)
    assert torch.allclose((w-b@a).square().sum(),ss[2:].square().sum(),rtol=1e-5)
    b0,a0=factors(w,8);assert torch.allclose(b0@a0,w,rtol=1e-4,atol=1e-5)
    put(R/'validation/truncate.json',{'passed':True,'reference':'torch.linalg.svdvals tail energy; full-rank reconstruction on 10x8 matrix'})
    t=time.perf_counter();base=load_file(PAIR/'draft/model.safetensors');trained=load_file(R/'exports/full/fusion_full/model.safetensors')
    assert all(torch.equal(base[k],trained[k]) for k in base if k!='fc.weight')
    delta=(trained['fc.weight'].float()-base['fc.weight'].float()).cuda();b,a=factors(delta,56)
    approx=b@a;energy=float(approx.square().sum()/delta.square().sum())
    state=dict(base);state['fc.weight']=(base['fc.weight'].float().cuda()+approx).to(dtype=torch.bfloat16,device='cpu').contiguous()
    dst=R/'exports/full/fusion_svd56';dst.mkdir(parents=True,exist_ok=True)
    save_file(state,str(dst/'model.safetensors'));(dst/'config.json').write_text((PAIR/'draft/config.json').read_text())
    out=R/'modules/full/fusion_svd56';out.mkdir(parents=True,exist_ok=True)
    save_file({'B':b.cpu(),'A':a.cpu()},str(out/'factors.safetensors'))
    put(out/'summary.json',{'rank':56,'stored_factor_parameters':b.numel()+a.numel(),'retained_update_energy':energy,'seconds':time.perf_counter()-t,
       'method':'Truncate delta between trained direct-fusion BF16 export and original fusion. Preserve original base weight. Gram eigh with TF32 disabled.',
       'training_cost_note':'Requires the full 32.77M-parameter fusion fit first; factor count is deployment storage, not training budget.',
       'source_sha256':sha(Path(__file__))})
if __name__=='__main__':main()
