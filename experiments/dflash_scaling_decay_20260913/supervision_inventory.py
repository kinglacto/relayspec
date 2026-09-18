"""Exact eligible/sample block counts from metadata; do not read feature tensors."""
from pathlib import Path
from collections import OrderedDict
import argparse, json, torch
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--domain',required=True);a=p.parse_args()
cache=OrderedDict();out=[]
for n in [4096,8192,12288,16384]:
 m=json.loads((R/f'setup/{a.domain}_{n}.json').read_text());responses=[]
 for item in m['items']:
  path=item['path']
  if path not in cache:
   cache[path]=torch.load(path,mmap=True,weights_only=True)
   if len(cache)>4:cache.popitem(last=False)
  cache.move_to_end(path)
  row=cache[path]['rows'][item['row']]
  responses.append(max(0,item['length']-len(row['prompt_token_ids'])))
 for anchors in ([8,24,32,64,128] if n==4096 else [32]):
  sampled=sum(min(anchors,max(0,length-1)) for length in responses)
  expected_labels=sum(min(anchors,max(0,length-1))*sum(min(15,k) for k in range(1,length))/max(1,length-1) for length in responses)
  out.append(dict(domain=a.domain,presentations=n,unique_examples=m['unique_examples'],anchors=anchors,
    response_token_presentations=sum(responses),sampled_valid_blocks=sampled,
    expected_valid_label_presentations=expected_labels,
    label_count_status='Expected under canonical uniform anchor sampling; realized sampled offsets and AUF retained prefix counts were not stored.',
    interpretation='Sampled block count is exact from eligibility. It is not distinct-token coverage or realized AUF supervision.'))
(R/'results').mkdir(exist_ok=True)
(R/f'results/{a.domain}_supervision.json').write_text(json.dumps(out,indent=2))
