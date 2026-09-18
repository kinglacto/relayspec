from common import *
import torch,argparse
from safetensors.torch import load_file
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);a=p.parse_args()
s=torch.load(R/'modules'/a.tag/'maps_full/final.pt',map_location='cpu',weights_only=True)
meta=json.loads((R/'modules'/a.tag/'maps_full/summary.json').read_text())
assert set(s)=={f'fc.A.{i}' for i in range(5)} and meta['trainable_parameters']==32768000
assert all(torch.isfinite(v).all() for v in s.values())
base=load_file(str(PAIR/'draft/model.safetensors'));out=load_file(str(R/'exports'/a.tag/'maps_full/model.safetensors'))
assert set(base)==set(out)
expected=torch.cat([base['fc.weight'][:,i*2560:(i+1)*2560].cuda().float()@s[f'fc.A.{i}'].cuda().float() for i in range(5)],1).bfloat16().cpu()
assert torch.equal(expected,out['fc.weight'])
assert all(torch.equal(v,out[k]) for k,v in base.items() if k!='fc.weight')
assert not torch.equal(base['fc.weight'],out['fc.weight'])
put(R/'validation'/f'{a.tag}.json',{'passed':True,'parameters':32768000,'only_fusion_export_changes':True,'summary':meta})
print('VALIDATED',a.tag,flush=True)
