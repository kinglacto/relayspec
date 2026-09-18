from common import *
import torch
sources=[R.parent/'dflash_moe_deployment_20260909/setup/math_r56.pt',R.parent/'dflash_kicad_mapping_20260908/modules/full/fusion_r56/final.pt',R.parent/'dflash_cs_awq_20260909/modules/full/fusion_r56/final.pt']
As=[];Bs=[];provenance=[]
for d,p in zip(DOMAINS,sources):
 s=torch.load(p,weights_only=True,map_location='cpu');ak=[k for k in s if 'lora_A' in k];bk=[k for k in s if 'lora_B' in k]
 assert len(ak)==len(bk)==1 and ak[0].startswith('fc.')
 A=s[ak[0]];B=s[bk[0]];assert A.shape==(56,12800) and B.shape==(2560,56)
 As.append(A[None]);Bs.append(B[None]);provenance.append({'domain':d,'path':str(p),'sha256':sha(p),'keys':list(s)})
for name in ['triple']:
 E=len(domains(name));torch.save({'A':torch.stack(As[:E]),'B':torch.stack(Bs[:E]),'residual':True,'domains':domains(name),'rank':56,'alpha':56},R/'setup'/f'{name}_bank.pt')
put(R/'setup/bank_provenance.json',{'sources':provenance,'alpha_over_rank':1})
