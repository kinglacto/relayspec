from common import *
rows=json.loads((R/'setup/generation_train.json').read_text());got=[];counts={};tokens=0;seconds=0
for p in sorted((R/'rollouts/full').glob('*.json')):
 x=json.loads(p.read_text());seconds+=x.get('seconds',0)
 for z in x['rows']:
  assert z['full_ids']==z['prompt_token_ids']+z['output_ids']
  assert 0<len(z['output_ids'])<=4096 and z['finish_reason'] in ['stop','length']
  if z['finish_reason']=='length':assert len(z['output_ids'])==4096
  got.append(z['group_id']);tokens+=len(z['output_ids']);counts[z['finish_reason']]=counts.get(z['finish_reason'],0)+1
assert len(got)==len(set(got))==len(rows) and got==[r['group_id'] for r in rows]
put(R/'results/rollouts_complete.json',{'complete':True,'unique_examples':len(rows),'reused_examples':4096,'new_examples':len(rows)-4096,'response_cap':4096,'tokens':tokens,'finish_reasons':counts,'sum_shard_seconds_including_reused':seconds})
print('ROLLOUT_COLLECTION_COMPLETE',len(rows))
