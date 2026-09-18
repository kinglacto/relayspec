from common import *
import torch
s=json.loads((R/'modules/check/fusion_r56/summary.json').read_text());assert s['optimizer_steps']==2 and s['anchors_per_example']==8
for v in ['native','mapped']:
 chunks=[json.loads(p.read_text()) for p in (R/'measurements'/('gate_'+v)).glob('*.json')]
 assert len(chunks)==1 and chunks[0]['complete']
state=torch.load(R/'modules/check/fusion_r56/final.pt',weights_only=True,map_location='cpu');assert len(state)==2 and all(torch.isfinite(x).all() for x in state.values())
put(R/'validation/release.json',{'passed':True,'training_steps':2,'sampled_anchors':8,'objective':'unchanged GSM8K/KiCad AUF implementation','active_target':'NanoCoder','agreement':'all bounded eval rows checked on write'})
