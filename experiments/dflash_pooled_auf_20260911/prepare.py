"""Validate and reference immutable prior caches/router/workloads; no decoding."""
from common import *
import torch,shutil
P=R.parent/'dflash_auf_serving_20260911'
for d in ['setup','results','validation','features','modules']:(R/d).mkdir(exist_ok=True)
provenance={}
for relative in ['router','systems.json','router_fit.json','triple_bank.pt']+[f'requests_{policy}_trial{rep}.json' for policy in ['oracle','learned'] for rep in range(2)]:
 src=P/'setup'/relative;dst=R/'setup'/relative;assert src.exists(),src
 if not dst.exists():dst.symlink_to(src.resolve(),target_is_directory=src.is_dir())
 for f in src.rglob('*') if src.is_dir() else [src]:
  if f.is_file():provenance[str(f)]=sha(f)
for name in ['oracle','learned']:
 x=json.loads((P/'results'/f'{name}.json').read_text());assert x['complete'] and x['exact_requests']==1536
 put(R/'setup'/f'inherited_{name}.json',x)
 for rep in range(2):
  rows=json.loads((R/'setup'/f'requests_{name}_trial{rep}.json').read_text())['full'];assert len(rows)==384
  assert [sum(x['source_domain']==d for x in rows) for d in range(3)]==[128]*3
cache_sources={'math':R.parent/'dflash_lora_objective_20260907','kicad':R.parent/'dflash_kicad_mapping_20260908','nanocoder':R.parent/'dflash_nanocoder_20260909'}
cache=[]
for domain,base in cache_sources.items():
 paths=sorted((base/'features/full').glob('*.pt'));assert len(paths)==128,(domain,len(paths))
 ids=[];tokens=0;lengths=[];probe=[]
 for path in paths:
  z=torch.load(path,weights_only=True,mmap=True);assert len(z['rows'])==32
  for i,row in enumerate(z['rows']):
   n=len(row['full_ids']);p=len(row['prompt_token_ids']);assert 0<n-p<=4096
   assert tuple(z['features'][i].shape)==(n,12800)
   assert z['features'][i].dtype==torch.bfloat16
   if i==0:assert torch.isfinite(z['features'][i][[0,n-1]]).all()
   ids.append(row['group_id']);tokens+=n-p;lengths.append(n)
  probe.append({'path':str(path),'bytes':path.stat().st_size,'rows':32})
 assert len(set(ids))==4096
 # Verify against the exact previously used training cohort, not a new sample.
 cohort=P/'data/train.json';training=json.loads(cohort.read_text())
 assert set(ids)=={x['group_id'] for x in training if x['domain']==domain}
 dst=R/'features'/domain
 if not dst.exists():dst.symlink_to((base/'features/full').resolve(),target_is_directory=True)
 check=R/'features'/('check_'+domain);check.mkdir(exist_ok=True)
 f=check/'00000.pt'
 if not f.exists():f.symlink_to(paths[0].resolve())
 cache.append({'domain':domain,'unique':4096,'response_tokens':tokens,'min_total_tokens':min(lengths),'max_total_tokens':max(lengths),'ids_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),'shards':probe})
put(R/'validation/cache.json',{'passed':True,'domains':cache,'inherited_source_sha256':provenance,'new_rollouts':0,'new_capture':0})
put(R/'setup/protocol.json',{'architecture':'one fusion-r56 alpha56; native F0 plus BA; frozen body/norm/embed/head','objective':'same sampled AUF as final three-expert bank','unique_per_domain':4096,'rollout_cap':4096,'anchors':8,'presentations_per_domain':16000,'total_presentations':48000,'optimizer_updates':6000,'global_batch':8,'domain_order':['math','kicad','nanocoder'],'schedule':'same LR at corresponding domain update:100 warmup then cosine to2000; each shared-optimizer triplet uses that LR','seed':42,'epochs_max':4,'router':'reused frozen TF-IDF classifier; no training','workload':'exact prior manifests and orders;128 each;12 clients;2 repetitions/policy; caps2048/8192/2048','new_modes':['pooled','ar'],'inherited_modes':['native','three_separate'],'initialization':'native fusion; randomA zeroB','static_export':'single pooled BA folded into BF16 fusion for every target','limits':'different shared optimizer history is the intervention; per-domain examples, anchors and learning rates preserved'})
print('PREPARED',[(r['domain'],r['unique'],r['response_tokens']) for r in cache],flush=True)
