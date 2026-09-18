"""Full data inventory without materializing the dense tensors in RAM."""
from common import *
import torch,numpy as np
expected=json.loads((R/'setup/train_ids.json').read_text());got=[];lengths=[];tokens=0;records=[]
paths=sorted((R/'teacher/full').glob('*.pt'));assert len(paths)==564,len(paths)
for path in paths:
 x=torch.load(path,weights_only=True,mmap=True,map_location='cpu');f=torch.load(R/'features/full'/path.name,weights_only=True,mmap=True,map_location='cpu')
 assert x['rows']==f['rows']
 assert len(x['rows'])==len(f['features'])==len(x['last_hidden'])
 meta=json.loads(path.with_suffix('.json').read_text());assert meta['paired_context_max_error']==0
 for row,h,g in zip(x['rows'],f['features'],x['last_hidden']):
  ids=row['full_ids'];p=row['prompt_token_ids'];y=row['output_ids']
  assert ids==p+y and p and 0<len(y)<=16384
  assert h.shape==(len(ids),12800) and g.shape==(len(ids),2560)
  got.append(row['group_id']);lengths.append(len(y));tokens+=len(ids)
 records.append({'shard':path.name,'sha256':meta['sha256'],'count':meta['count'],'bytes':path.stat().st_size,'seconds':meta['seconds']})
assert len(got)==len(set(got))==18019 and set(got)==set(expected)
summary={'passed':True,'examples':len(got),'response_tokens_per_epoch':sum(lengths),'supervised_tokens_three_epochs':3*sum(lengths),'prefix_including_prompt_tokens':tokens,'response_length_mean':float(np.mean(lengths)),'response_length_median':float(np.median(lengths)),'response_length_p99':float(np.quantile(lengths,.99)),'response_length_max':max(lengths),'at_cap':sum(x==16384 for x in lengths),'added_final_state_bytes':sum(x['bytes'] for x in records),'shards':records,'data_contract':'Every response token predicts the shifted next-token label; all original full prefixes retained'}
put(R/'results/data_inventory.json',summary);print('FULL_DATA_PASS',len(got),sum(lengths),flush=True)
