from common import *
import torch
from safetensors.torch import load_file
for k in ['fusion_r56','draft_r32']:
 p=R/'modules/gate'/k
 s=json.loads((p/'summary.json').read_text());assert s['optimizer_steps']==2 and s['objective']=='auf'
 state=torch.load(p/'final.pt',weights_only=True)
 assert all(torch.isfinite(x).all() for x in state.values()) and any('lora_B' in n and bool(x.abs().max()>0) for n,x in state.items())
 exported=load_file(R/'exports/gate'/k/'model.safetensors');native=load_file(PAIR/'draft/model.safetensors')
 changed=[n for n in native if not torch.equal(native[n],exported[n])]
 assert changed and all((n=='fc.weight') if k=='fusion_r56' else n!='fc.weight' and any(s in n for s in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']) for n in changed)
put(R/'validation/training.json',{'passed':True,'architectures':['fusion_r56','draft_r32'],'steps_per_architecture':2,'export_checks':'only intended modules change; finite trainable weights and nonzero B'})
