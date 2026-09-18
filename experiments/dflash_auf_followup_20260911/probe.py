"""Custom fixed-prefix causal diagnostic on pinned upstream DFlash blocks.
No new fitting, no target generation, no selection by evaluation performance.
"""
from probe_model import *
import argparse,time
p=argparse.ArgumentParser();p.add_argument('--gate',action='store_true');a=p.parse_args()
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32=False
model,F0=build();E=R.parent
paths={'individual':E/'dflash_auf_scale_20260910/modules'/DOMAIN/'seen_16000/final.pt','pooled':E/'dflash_pooled_auf_20260911/modules/full/fusion_r56/final.pt'}
if DOMAIN=='nanocoder':paths['individual']=E/'dflash_nanocoder_sampled_auf_20260911/modules/full/fusion_r56/final.pt'
factors={};svd={};geometry={};t0=time.perf_counter()
for name,path in paths.items():
 s=torch.load(path,weights_only=True,map_location='cuda');assert len(s)==2
 A=next(v.float() for k,v in s.items() if 'lora_A' in k);B=next(v.float() for k,v in s.items() if 'lora_B' in k)
 assert A.shape==(56,12800) and B.shape==(2560,56)
 factors[name]=(A,B)
 Qb,Rb=torch.linalg.qr(B.double(),mode='reduced');Qa,Ra=torch.linalg.qr(A.T.double(),mode='reduced');U,S,Vh=torch.linalg.svd(Rb@Ra.T,full_matrices=False)
 svd[name]=(((Qb@U[:,:2])*S[:2]).float(),(Vh[:2]@Qa.T).float())
 residual=float(((B.double()@A.double())-(Qb@U*S)@(Vh@Qa.T)).norm()/(B.double()@A.double()).norm());assert residual<1e-10,(name,residual)
 geometry[name]={'singular_values':S.cpu().tolist(),'svd_reconstruction_relative_error':residual,'checkpoint_sha256':sha(path)}
# Fixed training-only calibration: first row from each of 128 immutable shards.
calibration=[];sums={k:torch.zeros(2560,device='cuda',dtype=torch.float64) for k in factors};energies={k:0. for k in factors};count=0
for path in sorted((R/'features'/DOMAIN).glob('*.pt')):
 z=torch.load(path,weights_only=True,mmap=True);row=z['rows'][0];h=z['features'][0][len(row['prompt_token_ids']):].cuda().float();count+=len(h);calibration.append(row['group_id'])
 for k,(A,B) in factors.items():
  c=(h@A.T)@B.T;sums[k]+=c.double().sum(0);energies[k]+=float(c.double().square().sum())
assert len(calibration)==128
means={k:(v/count).float() for k,v in sums.items()}
for k in geometry:geometry[k].update(training_mean=means[k].cpu().tolist(),training_mean_energy_fraction=float(sums[k].square().sum())/count/energies[k])
# Load only already-captured actual target-LoRA prefixes.
items=[]
if DOMAIN=='nanocoder':
 for path in sorted((E/'dflash_nanocoder_scale_20260909/features/probe_all').glob('*.pt')):
  z=torch.load(path,weights_only=True,mmap=True)
  items.extend(zip(z['rows'],z['features']))
 assert len(items)==128
 items.sort(key=lambda x:(len(x[0]['full_ids']),x[0]['group_id']))
 items=[items[round(i*127/31)] for i in range(32)]
else:
 for path in sorted((E/'dflash_coding_diagnosis_20260909/features'/('adapted_'+DOMAIN)).glob('*.pt')):
  z=torch.load(path,weights_only=True,mmap=True);items.append((z['row'],z['h']))
 assert len(items)==32
if a.gate:items=[min(items,key=lambda x:len(x[0]['full_ids'])),max(items,key=lambda x:len(x[0]['full_ids']))]
training={x['group_id'] for x in json.loads((R/'setup'/f'{DOMAIN}_train.json').read_text())}
evalids={x['group_id'] for x in json.loads((R/'setup'/f'{DOMAIN}_eval.json').read_text())}
out=[]
for row,h in items:
 assert row['group_id'] not in training and row['group_id'] in evalids
 assert h.shape==(len(row['full_ids']),12800)
 hh=h.cuda().float();native=score(model,row,h,check=a.gate);conditions={'native':native};geo={}
 for name,(A,B) in factors.items():
  correction=(hh@A.T)@B.T;mu=means[name];Bs,As=svd[name];rank2=(hh@As.T)@Bs.T
  residual=correction-mu;assert torch.allclose(residual+mu,correction,atol=2e-5,rtol=2e-5)
  interventions={'full':correction,'mean':mu,'centered':residual,'svd2':rank2,'without_svd2':correction-rank2,'negative':-correction,'epsilon_plus':.01*correction,'epsilon_minus':-.01*correction}
  for seed in [10,11,12]:
   generator=torch.Generator(device='cuda').manual_seed(seed)
   perm=torch.randperm(2560,generator=generator,device='cuda');sign=torch.randint(0,2,(2560,),generator=generator,device='cuda')*2-1
   rnd=correction[:,perm]*sign;assert torch.allclose(rnd.norm(dim=-1),correction.norm(dim=-1),rtol=1e-5,atol=1e-5)
   interventions['random_'+str(seed)]=rnd
  if a.gate:interventions['zero']=torch.zeros_like(correction)
  for key,delta in interventions.items():
   def hook(mod,args,result,delta=delta):return (result.float()+delta).to(result.dtype)
   handle=model.draft_model.fc.register_forward_hook(hook)
   try:conditions[name+'_'+key]=score(model,row,h,check=a.gate,reference=native)
   finally:handle.remove()
  if a.gate:
   for x,y in zip(native['anchors'],conditions[name+'_zero']['anchors']):assert x['prediction_ids']==y['prediction_ids'] and x['ce']==y['ce']
  sl=slice(len(row['prompt_token_ids']),None);c=correction[sl].double()
  geo[name]={'response_positions':len(c),'correction_sum':c.sum(0).cpu().tolist(),'correction_energy':float(c.square().sum()),'centered_energy':float(residual[sl].double().square().sum()),'svd2_energy':float(rank2[sl].double().square().sum())}
 out.append({'group_id':row['group_id'],'conditions':conditions,'geometry':geo});print('PROBE',DOMAIN,len(out),len(items),flush=True)
put(R/('validation' if a.gate else 'results')/f'probe_{DOMAIN}.json',{'passed':True,'domain':DOMAIN,'rows':out,'geometry':geometry,'calibration_ids':calibration,'calibration_response_positions':count,'seconds':time.perf_counter()-t0,'hook':'FP32 additive correction to native BF16 fusion output before RMSNorm, cast BF16; counterfactual diagnostic, not merged live benchmark','anchor_rule':'8 evenly spaced valid response anchors; up to15 continuation labels','source_sha256':{p.name:sha(p) for p in [R/'probe.py',R/'probe_model.py']}})
