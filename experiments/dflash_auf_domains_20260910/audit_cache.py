from common import *
import torch,subprocess
stats={}
for dom,fam in [('math','dflash_lora_objective_20260907'),('kicad','dflash_kicad_mapping_20260908')]:
 paths=sorted((R.parent/fam/'features/full').glob('*.pt'));assert len(paths)==128
 ids=[];counts={};lengths=[]
 for p in paths:
  s=torch.load(p,weights_only=True,mmap=True)
  assert len(s['rows'])==len(s['features'])==32
  for row,h in zip(s['rows'],s['features']):
   assert row['full_ids']==row['prompt_token_ids']+row['output_ids']
   assert h.shape==(len(row['full_ids']),12800) and h.dtype==torch.bfloat16
   assert 0<len(row['output_ids'])<=4096
   ids.append(row['group_id']);lengths.append(len(row['output_ids']));reason=row['finish_reason'];counts[reason]=counts.get(reason,0)+1
 assert len(set(ids))==4096
 refs=json.loads((R/'setup'/f'ar_{dom}.json').read_text())['rows'];assert len(refs)==128 and not set(ids)&{x['group_id'] for x in refs}
 uniform=R.parent/'dflash_steering_20260909/modules'/dom/'fusion_r56/summary.json'
 baseline=json.loads(uniform.read_text());assert baseline['optimizer_steps']==1536 and baseline['anchors_per_example']==8 and baseline['seed']==42
 assert (R.parent/'dflash_steering_20260909/exports'/dom/'fusion_r56/model.safetensors').exists()
 stats[dom]={'examples':4096,'response_tokens':sum(lengths),'finish_reasons':counts,'shards':[{'path':str(p),'bytes':p.stat().st_size} for p in paths],'uniform_training':baseline}
pin=json.loads((R/'setup/upstream.json').read_text());rev=pin['revision']
for p,h in pin['sha256'].items():assert sha(UP/p)==h,p
put(R/'validation/cache.json',{'passed':True,'upstream_revision':rev,'domains':stats,'source_sha256':{p.name:sha(p) for p in R.glob('*.py')}})
print('CACHE_AUDIT_PASS',json.dumps({d:{k:v for k,v in s.items() if k!='shards' and k!='uniform_training'} for d,s in stats.items()}))
