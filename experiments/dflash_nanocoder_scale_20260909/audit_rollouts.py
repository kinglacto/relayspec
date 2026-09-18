"""Describe length/cap/repetition effects without filtering target behavior."""
from common import *
import numpy as np
if (R/'results/rollout_audit.json').exists() and '--force' not in sys.argv:
 cached=json.loads((R/'results/rollout_audit.json').read_text());assert cached['count']==18016 and not cached['literal_thinking_tags']
 print('Reusing completed immutable-collection audit');raise SystemExit(0)
rows=[x for p in sorted((R/'rollouts/expanded').glob('*.json')) for x in json.loads(p.read_text())['rows']];old={x['group_id']:x for p in (R.parent/'dflash_nanocoder_20260909/rollouts/full').glob('*.json') for x in json.loads(p.read_text())['rows']}
assert len(rows)==18016;lengths=np.array([len(x['output_ids']) for x in rows]);extensions=[];repeated=[];tags=[]
for x in rows:
 gid=x['group_id'];before=old.get(gid)
 if before:
  assert x['output_ids'][:len(before['output_ids'])]==before['output_ids']
  if before['finish_reason']=='stop':assert x['output_ids']==before['output_ids'] and x['finish_reason']=='stop'
  else:extensions.append({'group_id':gid,'before_tokens':len(before['output_ids']),'after_tokens':len(x['output_ids']),'finish_reason':x['finish_reason']})
 longest=current=0;previous=None
 for line in x['text'].splitlines():
  line=line.strip();current=current+1 if line and line==previous else int(bool(line));longest=max(longest,current);previous=line
 if longest>=20:repeated.append({'group_id':gid,'max_consecutive_identical_nonempty_lines':longest,'tokens':len(x['output_ids']),'finish_reason':x['finish_reason']})
 if '<think>' in x['text'] or '</think>' in x['text']:tags.append(gid)
caps=[x for x in rows if x['finish_reason']=='length'];out={'count':len(rows),'response_tokens':int(lengths.sum()),'response_percentiles':dict(zip(['min','p50','p90','p95','p99','max'],np.quantile(lengths,[0,.5,.9,.95,.99,1]).tolist())),'cap_count':len(caps),'cap_token_share':sum(len(x['output_ids']) for x in caps)/lengths.sum(),'old_capped_extensions':extensions,'added_tokens_original4096':sum(x['after_tokens']-x['before_tokens'] for x in extensions),'literal_thinking_tags':tags,'at_least20_identical_consecutive_lines':repeated,'repetition_interpretation':'Descriptive string statistic, not a quality label or exclusion rule; inspect examples before interpreting.'};put(R/'results/rollout_audit.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ['old_capped_extensions','at_least20_identical_consecutive_lines']},indent=2))

assert not tags, "Unexpected literal thinking tags: manually review before training; raw outputs retained"
