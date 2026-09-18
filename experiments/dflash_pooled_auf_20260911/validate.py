from common import *
import argparse,torch
p=argparse.ArgumentParser();p.add_argument('phase',choices=['check','trained']);a=p.parse_args()
for policy in ['oracle','learned']:
 for mode in (['pooled','ar'] if a.phase=='check' else ['pooled']):
  x=json.loads((R/'measurements'/f'trial0_gate_{policy}_{mode}_c12.json').read_text())
  assert x['complete'] and not x['disagreements'] and len(x['rows'])>=9
  assert x['after']['worker'][0]['device']=='NVIDIA L40S'
  expected=0 if mode=='ar' else 1
  assert x['after']['worker'][0]['drafter_count']==expected
meta=json.loads((R/'modules'/('check' if a.phase=='check' else 'full')/'fusion_r56/summary.json').read_text())
assert meta['optimizer_steps']==(6 if a.phase=='check' else 6000)
assert meta['trainable_parameters']==860160
state=torch.load(R/'modules'/('check' if a.phase=='check' else 'full')/'fusion_r56/final.pt',map_location='cpu',weights_only=True)
assert len(state)==2 and all(torch.isfinite(v).all() for v in state.values())
assert next(v for k,v in state.items() if 'lora_B' in k).abs().max()>0
from safetensors.torch import load_file
exported=load_file(str(R/'exports'/('check' if a.phase=='check' else 'full')/'fusion_r56/model.safetensors'))
native=load_file(str(PAIR/'draft/model.safetensors'))
assert set(exported)==set(native)
for key in native:
 if key!='fc.weight':assert torch.equal(exported[key],native[key]),key
A=next(v for k,v in state.items() if 'lora_A' in k).float();B=next(v for k,v in state.items() if 'lora_B' in k).float()
expected=(native['fc.weight'].float()+B@A).to(torch.bfloat16)
relative=float((exported['fc.weight'].float()-expected.float()).norm()/expected.float().norm())
assert relative<.001,relative
put(R/'validation'/f'{a.phase}_release.json',{'passed':True,'train':meta,'checked_modes':['pooled','ar'] if a.phase=='check' else ['pooled'],'output_contract':'all bounded outputs match existing selected-target references exactly','parameter_contract':'only two fusion LoRA matrices trained; finite nonzero update','export_relative_error':relative,'frozen_tensors_exact':True,'coverage':'three target domains, both policies, long/capped gate examples and invalid HTTP input cases'})
print('VALIDATED',a.phase,flush=True)
