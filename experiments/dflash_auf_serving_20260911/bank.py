from pathlib import Path
import json,torch,hashlib,shutil
R=Path(__file__).resolve().parent;E=R.parent
paths=[E/'dflash_auf_scale_20260910/modules/math/seen_16000/final.pt',E/'dflash_auf_scale_20260910/modules/kicad/seen_16000/final.pt',E/'dflash_nanocoder_sampled_auf_20260911/modules/full/fusion_r56/final.pt']
A=[];B=[];sources=[]
for domain,p in zip(['math','kicad','nanocoder'],paths):
 s=torch.load(p,weights_only=True,map_location='cpu');assert len(s)==2
 a=next(v for k,v in s.items() if 'fc.lora_A' in k);b=next(v for k,v in s.items() if 'fc.lora_B' in k);assert a.shape==(56,12800) and b.shape==(2560,56)
 A.append(a.float()[None]);B.append(b.float()[None]);meta=json.loads((p.parent/'summary.json').read_text());assert meta['optimizer_steps']==2000 and meta['anchors_per_example']==8
 sources.append({'domain':domain,'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'training_seconds':meta['training_seconds'],'training_gpu_hours':meta['training_gpu_hours']})
state={'A':torch.stack(A),'B':torch.stack(B),'bias':torch.zeros(3,2560),'matrix_active':[True]*3,'rank':56,'alpha':56,'residual':True,'domains':['math','kicad','nanocoder']};torch.save(state,R/'setup/triple_bank.pt')
(R/'setup/selection.json').write_text(json.dumps({'sources':sources,'architecture':'fusion-r56 alpha56','loss':'sampled AUF','unique_examples_per_domain':4096,'rollout_cap':4096,'anchors':8,'updates':2000,'cumulative_presentations':16000},indent=2)+'\n')
print('BANK_READY')
