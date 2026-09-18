"""Blockwise optimal rank1 compression of a trained rank3 drafter LoRA."""
from common import *
import torch,time
from safetensors.torch import load_file,save_file

def small_svd(b,a):
    qb,rb=torch.linalg.qr(b);qa,ra=torch.linalg.qr(a.T)
    u,s,v=torch.linalg.svd(rb@ra.T,full_matrices=False)
    return (qb@u[:,:1])*s[0].sqrt(),s[0].sqrt()*(v[:1]@qa.T),s

def main():
    torch.manual_seed(71);torch.backends.cuda.matmul.allow_tf32=False
    b=torch.randn(10,3,device='cuda');a=torch.randn(3,8,device='cuda');bb,aa,ss=small_svd(b,a);truth=torch.linalg.svdvals(b@a)
    assert torch.allclose((b@a-bb@aa).square().sum(),truth[1:].square().sum(),rtol=1e-5)
    base=load_file(PAIR/'draft/model.safetensors');trained=load_file(R/'exports/full/draft_r3/model.safetensors')
    factors=torch.load(R/'modules/full/draft_r3/final.pt',weights_only=True,map_location='cuda')
    names=sorted(k.removesuffix('.lora_A.default.weight') for k in factors if k.endswith('.lora_A.default.weight'))
    assert len(names)==35 and len(factors)==70
    exported=dict(base);saved={};records=[];start=time.perf_counter()
    keys={n+'.weight' for n in names};assert all(torch.equal(base[k],trained[k]) for k in base if k not in keys)
    for name in names:
        a=factors[name+'.lora_A.default.weight'];b=factors[name+'.lora_B.default.weight'];w0=base[name+'.weight'].float().cuda();delta=b@a
        assert torch.equal((w0+delta).to(dtype=torch.bfloat16,device='cpu'),trained[name+'.weight'])
        bb,aa,ss=small_svd(b,a);update=bb@aa
        exported[name+'.weight']=(w0+update).to(dtype=torch.bfloat16,device='cpu').contiguous()
        saved[name+'.lora_B.default.weight']=bb.cpu().contiguous();saved[name+'.lora_A.default.weight']=aa.cpu().contiguous()
        records.append({'module':name,'retained_energy':float(ss[0].square()/ss.square().sum()),'total_update_energy':float(ss.square().sum()),'parameters':bb.numel()+aa.numel()})
    dst=R/'exports/full/draft_svd1_from_r3';dst.mkdir(parents=True,exist_ok=True)
    save_file(exported,str(dst/'model.safetensors'));(dst/'config.json').write_text((PAIR/'draft/config.json').read_text())
    out=R/'modules/full/draft_svd1_from_r3';out.mkdir(parents=True,exist_ok=True);save_file(saved,str(out/'factors.safetensors'))
    total=sum(x['total_update_energy'] for x in records);n=sum(x['parameters'] for x in records);assert n==286720
    put(out/'summary.json',{'factor_parameters':n,'factor_file_bytes':(out/'factors.safetensors').stat().st_size,'source_training':'draft_r3, seed42, 860160 trainable parameters','rank_per_projection':1,'modules':records,'pooled_retained_energy':sum(x['retained_energy']*x['total_update_energy'] for x in records)/total,'seconds':time.perf_counter()-start,'method':'QR of low-rank factors, SVD of3x3 core, retain leading component in each projection; preserve frozen base weights'})
    put(R/'validation/body_compression.json',{'passed':True,'small_svd_reference':True,'all35_original_merged_weights_reconstruct_exactly':True,'other_weights_unchanged':True})
if __name__=='__main__':main()
