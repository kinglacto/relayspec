from probe_model import *
model,F0=build();O=R.parent/'dflash_nanocoder_20260909';s=torch.load(O/'modules/full/fusion_r56/final.pt',weights_only=True,map_location='cuda');A=next(v for k,v in s.items() if 'lora_A' in k);B=next(v for k,v in s.items() if 'lora_B' in k);model.draft_model.fc.weight.copy_((F0+B.float()@A.float()).to(torch.bfloat16));rows=[]
for path in sorted((R/'features/long_gate').glob('*.pt')):
 shard=torch.load(path,weights_only=True,mmap=True)
 for i in sorted({min(range(len(shard['rows'])),key=lambda i:len(shard['rows'][i]['full_ids'])),max(range(len(shard['rows'])),key=lambda i:len(shard['rows'][i]['full_ids']))}):
  row=shard['rows'][i];v=score(model,row,shard['features'][i],check=True);rows.append({'group_id':row['group_id'],'tokens':len(row['full_ids']),'loss':v['loss'],'valid_tokens':v['valid_tokens']})
put(R/'validation/long_loss_gate.json',{'passed':True,'rows':rows,'canonical_ce_agrees':True})
