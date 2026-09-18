"""Reference the exact final-AUF cohorts; never regenerate target responses."""
from common import *
import torch
P=R.parent/'dflash_pooled_auf_20260911'
N=R.parent/'dflash_nanocoder_sampled_auf_20260911'
S=R.parent/'dflash_auf_scale_20260910'
manifest={'source_sha256':{},'domains':{},'new_rollouts':0}
for d in ['math','kicad','nanocoder']:
 for tag in [d,'check_'+d]:
  src=P/'features'/tag;assert src.exists(),src
  dst=R/'features'/tag;dst.parent.mkdir(exist_ok=True)
  if not dst.exists():dst.symlink_to(src.resolve(),target_is_directory=True)
 if d=='math':evalpath=R.parent/'dflash_workload_transfer_20260908/setup/math_eval.json';trainpath=R.parent/'dflash_lora_pilot_20260906/setup/math_train.json'
 elif d=='kicad':evalpath=R.parent/'dflash_kicad_mapping_20260908/setup/eval.json';trainpath=evalpath.with_name('train.json')
 else:evalpath=N/'setup/eval.json';trainpath=N/'setup/train.json'
 refpath=N/'setup/references.json' if d=='nanocoder' else S/'setup'/f'ar_{d}.json'
 refs=json.loads(refpath.read_text())['rows'];data=json.loads(evalpath.read_text());training=json.loads(trainpath.read_text())
 assert len(data)==len(refs)==128 and len(training)==4096
 assert {x['group_id'] for x in data}=={x['group_id'] for x in refs}
 assert not {x['group_id'] for x in training}&{x['group_id'] for x in data}
 for suffix,value in [('eval',data),('train',training),('references',refs)]:put(R/'setup'/f'{d}_{suffix}.json',value)
 selected=[min(refs,key=lambda r:len(r['output_ids'])),max(refs,key=lambda r:len(r['output_ids']))]
 for reason in ['length','stop']:
  rows=[x for x in refs if x['finish_reason']==reason]
  if rows:selected.append(min(rows,key=lambda r:len(r['output_ids'])))
 put(R/'setup'/f'{d}_gate_ids.json',list(dict.fromkeys(x['group_id'] for x in selected)))
 paths=sorted((R/'features'/d).glob('*.pt'));assert len(paths)==128
 ids=[]
 for path in paths:
  z=torch.load(path,weights_only=True,mmap=True)
  for row,h in zip(z['rows'],z['features']):
   assert h.shape==(len(row['full_ids']),12800) and 0<len(row['full_ids'])-len(row['prompt_token_ids'])<=4096
   ids.append(row['group_id'])
 assert set(ids)=={x['group_id'] for x in training} and len(ids)==4096
 manifest['domains'][d]={'unique':4096,'training_ids_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),'gate_ids':list(dict.fromkeys(x['group_id'] for x in selected))}
 for path in [evalpath,trainpath,refpath]:manifest['source_sha256'][str(path)]=sha(path)
put(R/'validation/cache.json',dict(passed=True,**manifest))
put(R/'setup/protocol.json',{'body_baseline':{'rank':16,'alpha':32,'modules':['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],'fusion':'frozen','initialization':'native drafter; PEFT random A zero B','loss':'same custom AUF implementation on pinned SpecForge as final mappers; not official author implementation','unique_per_domain':4096,'rollout_cap':4096,'anchors':8,'steps':2000,'presentations':16000,'global_batch':8,'gpus':2,'microbatch':2,'accumulation':2,'lr':1e-4,'warmup_steps':100,'schedule':'cosine','weight_decay':0,'clip':1,'seed':42,'checkpoint':'fixed final'},'probe':'separate study; existing individual and pooled AUF fusion checkpoints; train-only calibration and fixed heldout prefixes','evaluation':'existing128/domain; active target LoRA; greedy nonthinking;2048/8192/2048 caps; L40S vLLM exact-reference audit','theory':'deferred until body baseline and probes finish','EDA':'excluded'})
print('CACHE_VALIDATED',manifest['domains'],flush=True)
