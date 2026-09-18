from probe_model import *
import argparse,time
p=argparse.ArgumentParser();p.add_argument('--gate',action='store_true');p.add_argument('--checkpoint',default='original');a=p.parse_args();model,F0=build()
cp=(R.parent/'dflash_nanocoder_20260909/modules/full/fusion_r56/final.pt') if a.checkpoint=='original' else R/f'modules/{a.checkpoint}/fusion_r56/final.pt'
s=torch.load(cp,weights_only=True,map_location='cuda');A=next(v for k,v in s.items() if 'lora_A' in k);B=next(v for k,v in s.items() if 'lora_B' in k);delta=B.float()@A.float();out=[];t=time.perf_counter();csum=torch.zeros(2560,device='cuda');energy=0.;base_energy=0.;ntokens=0
paths=sorted((R/'features'/('probe_gate' if a.gate else 'probe_all')).glob('*.pt'));assert paths
for pth in paths:
 shard=torch.load(pth,weights_only=True,mmap=True)
 for row,h in zip(shard['rows'],shard['features']):
  conditions={}
  for scale in [0.,1.]:
   model.draft_model.fc.weight.copy_((F0+scale*delta).to(torch.bfloat16));conditions[str(scale)]=score(model,row,h,check=a.gate)
  with torch.no_grad():
   response=h[len(row['prompt_token_ids']):].cuda().float();correction=response@delta.T;csum+=correction.sum(0);energy+=float(correction.square().sum());base_energy+=float((response@F0.T).square().sum());ntokens+=len(response)
  out.append({'group_id':row['group_id'],'conditions':conditions,'response_length':len(row['output_ids'])})
assert len(out)==(2 if a.gate else 128)
qb,rb=torch.linalg.qr(B.float(),mode='reduced');qa,ra=torch.linalg.qr(A.float().T,mode='reduced');sv=torch.linalg.svdvals(rb@ra.T);weight_energy=sv.square()/sv.square().sum()
geometry={'response_tokens':ntokens,'correction_mean_energy_fraction':float(csum.square().sum())/ntokens/energy,'correction_to_native_energy':energy/base_energy,'top1_weight_energy':float(weight_energy[0]),'top2_weight_energy':float(weight_energy[:2].sum())}
put(R/('validation' if a.gate else 'results')/f'probe_{a.checkpoint}.json',{'passed':True,'rows':out,'seconds':time.perf_counter()-t,'checkpoint_sha256':sha(cp),'fixed_anchors':True,'geometry':geometry})
print('PROBE_DONE',a.checkpoint,len(out))
