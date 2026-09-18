from common import *
import torch,argparse
from safetensors.torch import load_file
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--kind',required=True);a=p.parse_args()
s=torch.load(R/'modules'/a.tag/a.kind/'final.pt',weights_only=True,map_location='cpu');m=json.loads((R/'modules'/a.tag/a.kind/'summary.json').read_text())
assert m['trainable_parameters']==(36700160 if a.kind=='body_r128' else 32768000)
assert m['anchors_per_example']==int(os.environ['SD_ANCHORS']) and all(torch.isfinite(v).all() for v in s.values())
b=load_file(str(PAIR/'draft/model.safetensors'));out=load_file(str(R/'exports'/a.tag/a.kind/'model.safetensors'));assert set(out)==set(b)
if a.kind=='maps_full':
 assert set(s)=={f'fc.A.{i}' for i in range(5)}
 expected=torch.cat([b['fc.weight'][:,i*2560:(i+1)*2560].cuda().float()@s[f'fc.A.{i}'].cuda().float() for i in range(5)],1).bfloat16().cpu()
elif a.kind=='fusion_delta':
 assert set(s)=={'fc.delta'}
 expected=(b['fc.weight'].float()+s['fc.delta']).bfloat16()
else:
 assert len(s)==70 and all('.lora_' in k and not k.startswith('fc.') for k in s)
 expected=None
for k,v in b.items():
 if expected is not None and k=='fc.weight':assert torch.equal(expected,out[k]);continue
 prefix=k.removesuffix('.weight');ak=prefix+'.lora_A.default.weight';bk=prefix+'.lora_B.default.weight'
 if ak in s:
  vv=(v.cuda().float()+2*(s[bk].cuda().float()@s[ak].cuda().float())).bfloat16().cpu();assert torch.equal(vv,out[k]),k
 else:assert torch.equal(v,out[k]),k
put(R/'validation'/f'{a.tag}.json',{'passed':True,'train':m,'export_and_frozen_tensors_verified':True})
print('VALIDATED',a.tag,flush=True)
