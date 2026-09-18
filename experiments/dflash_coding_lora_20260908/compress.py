from common import *
import torch
from safetensors.torch import load_file,save_file
import sys
sys.path.append(str(R.parent/'dflash_lora_rank_20260907'))
from truncate import factors
torch.backends.cuda.matmul.allow_tf32=False
base=load_file(PAIR/'draft/model.safetensors');saved=torch.load(R/'modules/full/fusion_r56/final.pt',map_location='cuda',weights_only=True)
delta=saved['fc.lora_B.default.weight']@saved['fc.lora_A.default.weight'];w0=base['fc.weight'].float().cuda()
assert torch.equal((w0+delta).to(dtype=torch.bfloat16,device='cpu'),load_file(R/'exports/full/fusion_r56/model.safetensors')['fc.weight'])
b,a=factors(delta,2);dst=R/'exports/full/fusion_svd2';dst.mkdir(parents=True,exist_ok=False);base['fc.weight']=(w0+b@a).to(dtype=torch.bfloat16,device='cpu').contiguous();save_file(base,str(dst/'model.safetensors'));(dst/'config.json').write_text((PAIR/'draft/config.json').read_text())
out=R/'modules/full/fusion_svd2';out.mkdir(parents=True);save_file({'B':b.cpu(),'A':a.cpu()},str(out/'factors.safetensors'));put(out/'summary.json',{'rank':2,'parameters':30720,'retained_energy':float((b@a).square().sum()/delta.square().sum()),'method':'raw FP32 rank56 delta Gram eigenspace projection; no retraining'})
