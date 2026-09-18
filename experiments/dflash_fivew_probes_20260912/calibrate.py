"""Bounded deterministic training-only token sample from existing dense feature shards."""
import argparse,hashlib,torch
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--features',required=True);p.add_argument('--out',required=True);p.add_argument('--examples',type=int,default=64);p.add_argument('--tokens-per-example',type=int,default=16);a=p.parse_args()
features=[];keys=[];sources=[];seen=set()
for path in sorted(Path(a.features).glob('*.pt')):
 shard=torch.load(path,weights_only=True,mmap=True);sources.append(str(path.resolve()))
 for row,h in zip(shard['rows'],shard['features']):
  prompt=row['prompt_token_ids'];ids=row['full_ids'];key=hashlib.sha256(str(ids).encode()).hexdigest()
  if key in seen:continue
  seen.add(key);start=len(prompt);end=len(ids)
  if end<=start:continue
  positions=torch.linspace(start,end-1,min(a.tokens_per_example,end-start)).long().unique()
  assert h.shape[0]>=end and h.shape[1]==12800
  features.append(h[positions].clone());keys.extend(f'{key}:{int(i)}' for i in positions)
  if len(seen)>=a.examples:break
 if len(seen)>=a.examples:break
assert features
Path(a.out).parent.mkdir(parents=True,exist_ok=True)
torch.save({'split':'train','adapted':torch.cat(features),'token_keys':keys,'provenance':{'sources':sources,'sampling':'sorted shards; evenly spaced generated positions','examples':len(seen)}},a.out)
