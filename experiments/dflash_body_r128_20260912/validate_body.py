"""Audit exact frozen tensors, practical LoRA scope, updates, and export algebra."""
from common import *
import torch,argparse
from safetensors.torch import load_file
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);a=p.parse_args()
meta=json.loads((R/'modules'/a.tag/'body_r128/summary.json').read_text())
s=torch.load(R/'modules'/a.tag/'body_r128/final.pt',map_location='cpu',weights_only=True)
assert len(s)==70 and meta['trainable_parameters']==36700160,(len(s),meta['trainable_parameters'])
assert all(torch.isfinite(v).all() and '.lora_' in k and not k.startswith('fc.') for k,v in s.items())
x=load_file(str(R/'exports'/a.tag/'body_r128/model.safetensors'));base=load_file(str(PAIR/'draft/model.safetensors'))
assert set(x)==set(base)
changed=[];errors=[]
for k,v in base.items():
 prefix=k.removesuffix('.weight');ak=prefix+'.lora_A.default.weight';bk=prefix+'.lora_B.default.weight'
 if ak in s:
  expected=(v.cuda().float()+2*(s[bk].cuda().float()@s[ak].cuda().float())).to(v.dtype).cpu()
  assert torch.equal(expected,x[k]),k
  if not torch.equal(v,x[k]):changed.append(k)
 else:assert torch.equal(v,x[k]),k
assert len(changed)==35,len(changed)
put(R/'validation'/f'body_{a.tag}.json',{'passed':True,'changed_tensors':changed,'train':meta,'checkpoint_sha256':sha(R/'modules'/a.tag/'body_r128/final.pt'),'frozen_fusion_embed_norm_head':True,'export_exact_BF16':True})
print('BODY_VALIDATED',a.tag,meta['training_seconds'],flush=True)
