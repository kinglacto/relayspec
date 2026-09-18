"""Check every cached row identity, length, conditioning contract and finite feature."""
from common import *
import torch,argparse

def main(tag,count):
 paths=sorted((R/'features'/tag).glob('*.pt'));ids=[];tokens=0;cap=0;short=10**9;long=0
 expected=json.loads((R/'setup/train.json').read_text())[:count];expected_ids={x['group_id'] for x in expected}
 for p in paths:
  d=torch.load(p,weights_only=True,mmap=True);source=R/'rollouts'/tag/(p.stem+'.json');assert d['rollout_sha256']==sha(source)
  raw=json.loads(source.read_text())['rows'];assert d['rows']==raw
  for x,h in zip(d['rows'],d['features']):
   assert x['full_ids']==x['prompt_token_ids']+x['output_ids']
   assert h.shape==(len(x['full_ids']),12800) and h.dtype==torch.bfloat16 and torch.isfinite(h).all()
   assert len(x['output_ids'])>1 and len(x['output_ids'])<=16384 and len(x['full_ids'])<=20480
   ids.append(x['group_id']);tokens+=len(x['output_ids']);cap+=x['finish_reason']=='length';short=min(short,len(x['output_ids']));long=max(long,len(x['full_ids']))
 assert len(ids)==count and len(set(ids))==count and set(ids)==expected_ids
 out={'passed':True,'count':count,'response_tokens':tokens,'cap_terminations':cap,'shortest_response':short,'longest_full_sequence':long,'target':'actual NanoCoder LoRA target','features':'dense BF16 five pinned target layers','bytes':sum(p.stat().st_size for p in paths)}
 put(R/f'validation/collection_{tag}.json',out);print(json.dumps(out),flush=True)
 if tag=='expanded' and count==18016:
  import runpy
  runpy.run_path(str(R/'audit_rollouts.py'),run_name='__main__')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--count',type=int,required=True);a=p.parse_args();main(a.tag,a.count)
