"""Exploratory interventions motivated by the measured update spectra."""
from common import *
from truncate import factors
import torch,time
from safetensors.torch import load_file,save_file

def main():
    torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(12)
    w=torch.randn(10,8,device='cuda');ss=torch.linalg.svdvals(w)
    for rank in [2,4]:
        b,a=factors(w,rank);assert torch.allclose((w-b@a).square().sum(),ss[rank:].square().sum(),rtol=1e-5)
    base=load_file(PAIR/'draft/model.safetensors');w0=base['fc.weight'].float().cuda()
    state=torch.load(R/'modules/full/fusion_r56/final.pt',weights_only=True,map_location='cuda')
    assert set(state)=={'fc.lora_A.default.weight','fc.lora_B.default.weight'}
    learned=state['fc.lora_B.default.weight']@state['fc.lora_A.default.weight']
    original_export=load_file(R/'exports/full/fusion_r56/model.safetensors')['fc.weight']
    assert torch.equal((w0+learned).to(dtype=torch.bfloat16,device='cpu'),original_export)
    mapped=load_file(PREV/'exports/full/mapper/model.safetensors')['fc.weight'].float().cuda()-w0
    alias=R/'exports/full/full_mapper'
    if not alias.exists():alias.symlink_to(PREV/'exports/full/mapper',target_is_directory=True)
    assert alias.resolve()==(PREV/'exports/full/mapper').resolve()
    results={}
    for label,delta,rank,source in [('fusion_svd2_from_r56',learned,2,'Trained fusion-r56 FP32 factors'),('fusion_svd4_from_r56',learned,4,'Trained fusion-r56 FP32 factors'),('fusion_svd56_from_mapper',mapped,56,'Previously trained full-mapper BF16 export difference')]:
        t=time.perf_counter();b,a=factors(delta,rank);approx=b@a
        dst=R/'exports/full'/label;dst.mkdir(parents=True,exist_ok=True)
        exported=dict(base);exported['fc.weight']=(w0+approx).to(dtype=torch.bfloat16,device='cpu').contiguous()
        save_file(exported,str(dst/'model.safetensors'));(dst/'config.json').write_text((PAIR/'draft/config.json').read_text())
        out=R/'modules/full'/label;out.mkdir(parents=True,exist_ok=True);save_file({'B':b.cpu(),'A':a.cpu()},str(out/'factors.safetensors'))
        d={'rank':rank,'factor_parameters':b.numel()+a.numel(),'factor_file_bytes':(out/'factors.safetensors').stat().st_size,'factor_dtype':'float32',
           'retained_update_energy':float(approx.square().sum()/delta.square().sum()),'relative_residual_energy':float((delta-approx).square().sum()/delta.square().sum()),
           'source':source,'seconds':time.perf_counter()-t,'compression_type':'post-training; source training budget unchanged'}
        put(out/'summary.json',d);results[label]=d
    put(R/'validation/compression_more.json',{'passed':True,'toy_svd_tail_reference':True,'source_r56_exact_weight_reconstruction':True})
    put(R/'results/compression_factors.json',results);print(json.dumps(results),flush=True)
if __name__=='__main__':main()
