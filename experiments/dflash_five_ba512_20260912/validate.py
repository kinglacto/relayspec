from common import *
import torch,argparse
from safetensors.torch import load_file
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--kind',required=True);a=p.parse_args();rank=int(a.kind.split('_r')[1])
s=torch.load(R/'modules'/a.tag/a.kind/'final.pt',weights_only=True,map_location='cuda');m=json.loads((R/'modules'/a.tag/a.kind/'summary.json').read_text())
assert m['trainable_parameters']==25600*rank and m['anchors_per_example']==512
assert set(s)=={f'fc.{letter}.{i}' for letter in ['A','B'] for i in range(5)}
assert all(torch.isfinite(v).all() for v in s.values())
b=load_file(str(PAIR/'draft/model.safetensors'));x=load_file(str(R/'exports'/a.tag/a.kind/'model.safetensors'));assert set(b)==set(x)
w=b['fc.weight'].cuda().float();expected=torch.cat([w[:,i*2560:(i+1)*2560]@(s[f'fc.B.{i}']@s[f'fc.A.{i}']) for i in range(5)],1).bfloat16().cpu()
assert torch.equal(expected,x['fc.weight'])
assert all(torch.equal(v,x[k]) for k,v in b.items() if k!='fc.weight')
put(R/'validation'/f'{a.tag}.json',{'passed':True,'train':m,'frozen_body_and_exact_export':True});print('VALIDATED',a.tag,flush=True)
