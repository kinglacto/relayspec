"""Explicit standalone selection; actual deployment remains separately measured."""
from pathlib import Path
import json,torch,math,hashlib
R=Path(__file__).resolve().parent;S=R.parent/'dflash_steering_20260909';m=json.loads((S/'results/summary.json').read_text())['metrics']
variants=['training_mean','bias','fusion_r56','bias_fusion'];scores={v:math.sqrt(m['math/'+v]['speedup_vs_native']*m['kicad/'+v]['speedup_vs_native']) for v in variants};winner=max(scores,key=scores.get)
As=[];Bs=[];biases=[];active=[];sources=[]
for domain in ['math','kicad','rust']:
 if domain=='rust':p=R.parent/'dflash_coding_lora_20260908/modules/full/fusion_r56/final.pt';kind='fusion_r56'
 else:p=S/'modules'/domain/winner/'final.pt';kind=winner
 if kind=='training_mean':
  p=S/'results'/f'mean_{domain}.json';b=torch.tensor(json.loads(p.read_text())['mean'],dtype=torch.float32);A=torch.zeros(56,12800);B=torch.zeros(2560,56);matrix=False
 else:
  s=torch.load(p,weights_only=True,map_location='cpu');matrix=kind!='bias'
  A=next(v for k,v in s.items() if 'lora_A' in k) if matrix else torch.zeros(56,12800)
  B=next(v for k,v in s.items() if 'lora_B' in k) if matrix else torch.zeros(2560,56)
  b=s['fc.bias'] if kind in ['bias','bias_fusion'] else torch.zeros(2560)
 As.append(A[None].float());Bs.append(B[None].float());biases.append(b.float());active.append(matrix);sources.append(dict(domain=domain,variant=kind,path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
bank=dict(A=torch.stack(As),B=torch.stack(Bs),bias=torch.stack(biases),matrix_active=active,rank=56,alpha=56,residual=True,domains=['math','kicad','rust'])
torch.save(bank,R/'setup/triple_bank.pt');(R/'setup/selection.json').write_text(json.dumps(dict(variant=winner,scores=scores,sources=sources,selection_uses_standalone_eval=True),indent=2)+'\n');print(winner,scores)
