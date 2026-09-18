"""Training-only mean of this study's fitted fusion correction."""
from common import *
import torch
s=torch.load(R/'modules'/DOMAIN/'fusion_r56/final.pt',weights_only=True,map_location='cuda')
A=next(v for k,v in s.items() if 'lora_A' in k).float();B=next(v for k,v in s.items() if 'lora_B' in k).float()
paths=sorted((PREV/'features/full').glob('*.pt'));selected=[paths[i] for i in torch.linspace(0,len(paths)-1,32).round().long().tolist()]
total=torch.zeros(2560,device='cuda',dtype=torch.float64);n=0;ids=[]
for path in selected:
 x=torch.load(path,weights_only=True,mmap=True);h=x['features'][0].cuda().float();total+=((h@A.T)@B.T).double().sum(0);n+=len(h);ids.append(x['rows'][0]['group_id'])
bias=(total/n).float().cpu();dst=R/'exports'/DOMAIN/'training_mean';dst.mkdir(parents=True,exist_ok=True)
for name in ['model.safetensors','config.json']:
 p=dst/name
 if not p.exists():p.symlink_to(PAIR/'draft'/name)
torch.save(bias,dst/'context_bias.pt')
put(R/'results'/f'mean_{DOMAIN}.json',dict(training_group_ids=ids,tokens=n,mean=bias.tolist(),checkpoint_sha256=sha(R/'modules'/DOMAIN/'fusion_r56/final.pt')))
