from common import *
import torch
for tag in ['gate_math','gate_kicad']:
 for n in [8,16]:
  p=R/'modules'/tag/f'seen_{n}'
  x=torch.load(p/'checkpoint.pt',map_location='cpu',weights_only=False)
  s=json.loads((p/'summary.json').read_text())
  assert x['step']==n//8 and x['processed_examples']==n and s['processed_examples']==n
  assert x['optimizer']['state'] and sum(v.numel() for v in x['parameters'].values())==860160
  assert all(torch.isfinite(v).all() for v in x['parameters'].values())
  assert (R/'exports'/tag/f'seen_{n}/model.safetensors').exists()
 a=torch.load(R/'modules'/tag/'seen_8/final.pt',weights_only=True)
 b=torch.load(R/'modules'/tag/'seen_16/final.pt',weights_only=True)
 assert any(not torch.equal(a[k],b[k]) for k in a)
put(R/'validation/snapshots.json',{'passed':True,'milestones_checked':[8,16],'production_milestones':[4000,8000,12000,16000],'optimizer_saved':True,'no_checkpoint_evaluation_in_gate':True})
print('SNAPSHOTS_PASS')
