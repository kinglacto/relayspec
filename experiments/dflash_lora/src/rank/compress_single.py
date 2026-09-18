"""Compress a saved fusion update or remove its leading singular directions."""
from common import *
from truncate import factors
import torch,argparse,time
from safetensors.torch import load_file,save_file

def main(a):
    torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(12)
    toy=torch.randn(10,8,device='cuda');b,c=factors(toy,a.rank);sv=torch.linalg.svdvals(toy)
    assert torch.allclose((toy-b@c).square().sum(),sv[a.rank:].square().sum(),rtol=1e-5)
    base=load_file(PAIR/'draft/model.safetensors');w0=base['fc.weight'].float().cuda()
    saved=torch.load(R/f'modules/{a.tag}/fusion_r56/final.pt',weights_only=True,map_location='cuda')
    delta=saved['fc.lora_B.default.weight']@saved['fc.lora_A.default.weight']
    current=load_file(R/f'exports/{a.tag}/fusion_r56/model.safetensors')['fc.weight']
    assert torch.equal((w0+delta).to(dtype=torch.bfloat16,device='cpu'),current)
    t=time.perf_counter();b,c=factors(delta,a.rank);top=b@c
    label=f'fusion_tail_after{a.rank}' if a.tail else f'fusion_svd{a.rank}_from_r56'
    update=delta-top if a.tail else top
    dst=R/'exports'/a.tag/label;assert not dst.exists(),'Preserve existing exports'
    dst.mkdir(parents=True);state=dict(base);state['fc.weight']=(w0+update).to(dtype=torch.bfloat16,device='cpu').contiguous()
    save_file(state,str(dst/'model.safetensors'));(dst/'config.json').write_text((PAIR/'draft/config.json').read_text())
    out=R/'modules'/a.tag/label;out.mkdir(parents=True,exist_ok=True)
    if not a.tail:save_file({'B':b.cpu(),'A':c.cpu()},str(out/'factors.safetensors'))
    meta={'rank':a.rank,'intervention':'remove leading directions' if a.tail else 'retain leading directions',
          'retained_update_energy':float(update.square().sum()/delta.square().sum()),'source_tag':a.tag,'seconds':time.perf_counter()-t,
          'factor_parameters':None if a.tail else b.numel()+c.numel(),'factor_file_bytes':None if a.tail else (out/'factors.safetensors').stat().st_size,
          'source_training':'fusion_r56; no retraining for this intervention'}
    put(out/'summary.json',meta);put(R/f'validation/compress_{a.tag}_{label}.json',{'passed':True,'small_svd_reference':True,'source_weights_reconstruct_exactly':True})
    print(label,json.dumps(meta),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='full');p.add_argument('--rank',type=int,required=True);p.add_argument('--tail',action='store_true');main(p.parse_args())
