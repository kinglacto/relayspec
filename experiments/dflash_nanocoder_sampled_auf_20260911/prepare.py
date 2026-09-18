from common import *
import torch
OLD_N=R.parent/'dflash_nanocoder_20260909'
data=json.loads((OLD_N/'setup/train.json').read_text());assert len(data)==4096
ids=[];tokens=0
paths=sorted((OLD_N/'features/full').glob('*.pt'));assert len(paths)==128
for p in paths:
 s=torch.load(p,weights_only=True,mmap=True);assert len(s['rows'])==32
 for x,h in zip(s['rows'],s['features']):
  n=len(x['full_ids']);prompt=len(x['prompt_token_ids']);assert 0<n-prompt<=4096 and tuple(h.shape)==(n,12800)
  ids.append(x['group_id']);tokens+=n-prompt
 dst=R/'features/full'/p.name;dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():dst.symlink_to(p.resolve())
assert ids==[x['group_id'] for x in data] and len(set(ids))==4096
p=R/'features/check/00000.pt';p.parent.mkdir(parents=True,exist_ok=True)
if not p.exists():p.symlink_to(paths[0].resolve())
evalrows=json.loads((OLD_N/'setup/eval.json').read_text());assert len(evalrows)==128
refs=[x for p in (OLD_N/'measurements/full_ar').glob('*.json') for x in json.loads(p.read_text())['rows']];assert len(refs)==128
assert {x['group_id'] for x in refs}=={x['group_id'] for x in evalrows}
assert not set(ids)&{x['group_id'] for x in evalrows}
put(R/'setup/train.json',data);put(R/'setup/eval.json',evalrows);put(R/'setup/references.json',{'rows':refs})
chosen=[min(refs,key=lambda x:len(x['output_ids'])),max(refs,key=lambda x:len(x['output_ids']))]
for reason in ['stop','length']:
 rr=[x for x in refs if x['finish_reason']==reason]
 if rr:chosen.append(min(rr,key=lambda x:len(x['output_ids'])))
put(R/'setup/gate_ids.json',list(dict.fromkeys(x['group_id'] for x in chosen)))
put(R/'validation/cache.json',{'passed':True,'unique_examples':4096,'response_cap':4096,'response_tokens':tokens,'source':str(OLD_N),'feature_cache':'dense BF16; loss samples8anchors','train_ids_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),'source_code_sha256':{p.name:sha(p) for p in R.glob('*.py')}})
print('CACHE_OK',tokens)
