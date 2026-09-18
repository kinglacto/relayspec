"""Reconstruct the immutable AUF control with the original export algebra."""
from common import *
import torch
from safetensors.torch import load_file,save_file
raw=R.parent/'dflash_nanocoder_objectives_20260909/modules/auf/fusion_r56/final.pt'
factors=torch.load(raw,weights_only=True,map_location='cpu')
state=load_file(PAIR/'draft/model.safetensors')
a=factors['fc.lora_A.default.weight'];b=factors['fc.lora_B.default.weight']
state['fc.weight']=(state['fc.weight'].float()+b.float()@a.float()).bfloat16().contiguous()
out=R/'exports/auf';out.mkdir(parents=True,exist_ok=True)
save_file(state,str(out/'model.safetensors'));(out/'config.json').write_text((PAIR/'draft/config.json').read_text())
put(out/'provenance.json',{'factors_sha256':sha(raw),'export_sha256':sha(out/'model.safetensors'),'alpha_over_rank':1})
