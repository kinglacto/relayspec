"""Link immutable old data; never replace its raw outputs or feature caches."""
from common import *
import os
S=R.parent/'dflash_nanocoder_scale_20260909'
F=R.parent/'dflash_nanocoder_objectives_20260909/features/expanded'
if not F.exists():F=S/'features/expanded'
assert F.exists()
for d in ['rollouts/full','features/full','teacher/full']:(R/d).mkdir(parents=True,exist_ok=True)
files=sorted(F.glob('*.pt'));assert len(files)==563,len(files)
for f in files:
 dst=R/'features/full'/f.name
 if not dst.exists():dst.symlink_to(os.path.relpath(f,dst.parent))
 # Feature shards themselves retain exact saved rollouts, even if rollout JSON
 # was not copied in an earlier node migration.
import torch
for f in files:
 dst=R/'rollouts/full'/f.with_suffix('.json').name
 if not dst.exists():
  x=torch.load(f,weights_only=True,mmap=True,map_location='cpu')
  put(dst,{'rows':x['rows'],'feature_source':str(f),'original_rollout_sha256':x.get('rollout_sha256')})
print('REUSED_SHARDS',len(files),flush=True)

# Reconstruct the immutable initial fitted fusion from its saved FP32 factors.
from safetensors.torch import load_file,save_file
init=R/'setup/initial';init.mkdir(exist_ok=True)
raw=R.parent/'dflash_nanocoder_20260909/modules/full/fusion_r56/final.pt'
state=load_file(PAIR/'draft/model.safetensors')
factors=torch.load(raw,weights_only=True,map_location='cpu')
a=factors['fc.lora_A.default.weight'];b=factors['fc.lora_B.default.weight']
state['fc.weight']=(state['fc.weight'].float()+b.float()@a.float()).bfloat16().contiguous()
if not (init/'model.safetensors').exists():save_file(state,str(init/'model.safetensors'))
put(init/'provenance.json',{'factors_sha256':sha(raw),'export_sha256':sha(init/'model.safetensors'),'alpha_over_rank':1})
# Cover short, longest, and added examples in the teacher-capture gate.
lengths=[]
for path in sorted((R/'rollouts/full').glob('*.json')):
 rows=json.loads(path.read_text())['rows']
 lengths.extend((len(x['full_ids']),path.stem,x['group_id']) for x in rows)
put(R/'setup/capture_gate.json',{'shards':sorted(set([min(lengths)[1],max(lengths)[1],'18016'])),'shortest':min(lengths),'longest':max(lengths)})
