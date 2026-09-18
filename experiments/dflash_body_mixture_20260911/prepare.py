"""Reuse immutable explicit-ID workloads and fitted factors; no training."""
from pathlib import Path
import torch,json,shutil,hashlib
R=Path(__file__).resolve().parent;prev=R.parent/'dflash_pooled_auf_20260911';fits=R.parent/'dflash_auf_followup_20260911'
for name in ['router','systems.json','triple_bank.pt','requests_oracle_trial0.json','requests_oracle_trial1.json']:
 src=prev/'setup'/name;dst=R/'setup'/name
 if src.is_dir():shutil.copytree(src,dst,dirs_exist_ok=True)
 else:shutil.copy2(src,dst)
bank={'domains':['math','kicad','nanocoder'],'rank':16,'alpha':32,'layers':{}}
states=[torch.load(fits/'modules'/domain/'body_r16/final.pt',map_location='cpu',weights_only=True) for domain in bank['domains']]
for i in range(5):
 bank['layers'][str(i)]={}
 for name in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']:
  group='self_attn' if name in ['q_proj','k_proj','v_proj','o_proj'] else 'mlp'
  prefix=f'layers.{i}.{group}.{name}'
  vals={}
  for factor in ['A','B']:
   key=prefix+f'.lora_{factor}.default.weight'
   assert all(key in s for s in states),(key,list(states[0])[:5])
   vals[factor]=torch.stack([s[key] for s in states])
  bank['layers'][str(i)][name]=vals
assert sum(t.numel() for layer in bank['layers'].values() for v in layer.values() for t in v.values())==3*4587520
torch.save(bank,R/'setup/body_bank.pt')
files=[*list((R/'setup').glob('requests*.json')),R/'setup/body_bank.pt',R/'setup/triple_bank.pt']
(R/'setup/provenance.json').write_text(json.dumps({str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
print('READY: exact explicit-ID workloads and existing factors, no training')
