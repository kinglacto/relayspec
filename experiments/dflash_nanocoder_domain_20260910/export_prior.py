from common import *
import torch,shutil
from safetensors.torch import load_file,save_file
s=torch.load(R/'setup/prior_auf.pt',weights_only=True,map_location='cpu');assert len(s)==2
a=next(v for k,v in s.items() if 'lora_A' in k);b=next(v for k,v in s.items() if 'lora_B' in k);assert a.shape==(56,12800) and b.shape==(2560,56)
w=load_file(PAIR/'draft/model.safetensors');w['fc.weight']=(w['fc.weight'].float()+b.float()@a.float()).to(torch.bfloat16).contiguous()
p=R/'exports/prior/fusion_r56';p.mkdir(parents=True,exist_ok=True);save_file(w,str(p/'model.safetensors'));shutil.copy2(PAIR/'draft/config.json',p/'config.json')
put(R/'setup/prior_auf_provenance.json',{'source':'original saved NanoCoder AUF final factors,18,016 examples,three continued epochs,16,384 cap,dense AUF','factor_sha256':sha(R/'setup/prior_auf.pt'),'export_sha256':sha(p/'model.safetensors'),'fold':'native fc FP32 + B@A; castBF16; alpha/r1'})
