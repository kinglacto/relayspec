from probe_model import *
import argparse,time
p=argparse.ArgumentParser();p.add_argument('--domain',choices=DOMAINS,required=True);p.add_argument('--gate',action='store_true');a=p.parse_args();d=DOMAINS.index(a.domain)
model,F0=build();A,B=factors(d);update=B@A;rows=[];start=time.perf_counter()
paths=sorted((R/'features'/('adapted_'+a.domain+('_gate' if a.gate else ''))).glob('*.pt'));assert len(paths)==(2 if a.gate else 32)
for p in paths:
 s=torch.load(p,weights_only=True,mmap=True);row=s['row'];h=s['h'];conditions={}
 for scale in [0.,.5,1.,2.]:
  model.draft_model.fc.weight.copy_((F0+scale*update).to(torch.bfloat16));conditions[str(scale)]=score(model,row,h,check=a.gate)
 rows.append({'group_id':row['group_id'],'response_length':len(row['full_ids'])-len(row['prompt_token_ids']),'original_response_length':row['full_response_length'],'finish_reason':row['finish_reason'],'conditions':conditions,'split':'heldout'})
 print('PROBE',a.domain,len(rows),len(paths),flush=True)
if not a.gate:
 train_paths=sorted((ROOT/'experiments'/FAMILIES[d]/'features/full').glob('*.pt'));assert train_paths
 selected=[train_paths[i] for i in torch.linspace(0,len(train_paths)-1,16).round().long().tolist()]
 heldout={x['group_id'] for x in rows}
 for i,p in enumerate(selected):
  shard=torch.load(p,weights_only=True,mmap=True);row=dict(shard['rows'][0]);h=shard['features'][0];assert row['group_id'] not in heldout
  row['full_response_length']=len(row['full_ids'])-len(row['prompt_token_ids']);conditions={}
  for scale in [0.,1.]:
   model.draft_model.fc.weight.copy_((F0+scale*update).to(torch.bfloat16));conditions[str(scale)]=score(model,row,h,check=i==0)
  rows.append({'group_id':row['group_id'],'response_length':row['full_response_length'],'original_response_length':row['full_response_length'],'finish_reason':row.get('finish_reason','unknown'),'conditions':conditions,'split':'training_diagnostic','source_shard':str(p)})
put(R/('validation' if a.gate else 'results')/f'probe_{a.domain}.json',{'passed':True,'domain':a.domain,'rows':rows,'seconds':time.perf_counter()-start,'fixed_anchor_protocol':'up to8 response anchors evenly spaced from first response token to penultimate saved token; valid prediction slots only; not live rejection-sampler visits','no_new_training':True})
