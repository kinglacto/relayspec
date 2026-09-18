from common import *
import shutil
expected=json.loads((R/'setup/mixture_train.json').read_text());ids=[];tokens=0;bytes_needed=0
for p in sorted((R/'rollouts/mixture').glob('*.json')):
 rows=json.loads(p.read_text())['rows'];assert len(rows)==32
 for x in rows:
  assert x['full_ids']==x['prompt_token_ids']+x['output_ids'] and 1<len(x['output_ids'])<=16384
  assert x['finish_reason'] in ['length','stop']
  if x['finish_reason']=='length':assert len(x['output_ids'])==16384
  ids.append(x['group_id']);tokens+=len(x['output_ids']);bytes_needed+=25600*len(x['full_ids'])
assert ids==[x['group_id'] for x in expected] and len(set(ids))==4000
assert shutil.disk_usage(R).free>bytes_needed*1.1,('Feature storage',bytes_needed)
put(R/'results/collection.json',{'complete':True,'unique_examples':4000,'response_tokens':tokens,'feature_bytes_estimate':bytes_needed,'cap':16384})
print('COLLECTION_PASS',tokens)
