from common import *
import torch
rows=[];tokens=0
for p in sorted((R/'features/base').glob('*.pt')):
 d=torch.load(p,weights_only=True,mmap=True);rp=R/'rollouts/base'/(p.stem+'.json');assert d['rollout_sha256']==sha(rp)
 assert d['rows']==json.loads(rp.read_text())['rows']
 for x,h in zip(d['rows'],d['features']):
  assert h.shape==(len(x['full_ids']),12800) and h.dtype==torch.bfloat16 and torch.isfinite(h).all()
  assert x['full_ids']==x['prompt_token_ids']+x['output_ids'] and 2<=len(x['output_ids'])<=4096
  rows.append(x);tokens+=len(x['output_ids'])
expected=json.loads((OLD/'setup/math_train.json').read_text())[:4096]
assert len(rows)==4096 and len({x['group_id'] for x in rows})==4096
assert {x['group_id'] for x in rows}=={x['group_id'] for x in expected}
put(R/'validation/base_data.json',{'passed':True,'examples':len(rows),'output_tokens':tokens,'capped':sum(x['finish_reason']=='length' for x in rows),'all_features_finite':True,'rollout_hashes_match':True,'same_training_questions':True})
