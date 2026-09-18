"""Explicit saved-ID contract. No regeneration, retokenization or sparse interpolation."""
import random,hashlib
from collections import OrderedDict
import torch
from common import *
def positions(ids,prompt_length,n=32):
 candidates=list(range(prompt_length,len(ids)-1))
 rng=random.Random(int(digest({'seed':42,'ids':ids})[:16],16))
 return sorted(rng.sample(candidates,min(n,len(candidates))))
def cohort(c,n):
 m=read(path(c['cohort_manifest']));assert m['target_revision']==c['target_revision']
 rows=m['rows'];assert len({r['id'] for r in rows})==len(rows)
 if n>len(rows):raise ValueError(f'{n} unique rows requested; only {len(rows)} audited. No automatic repeats or decoding.')
 return rows[:n]
class Cache:
 def __init__(self,c,n,root=None):
  self.root=Path(root) if root else path(c['cache_root']);self.contract=revision(c);self.rows=cohort(c,n);self.memory=OrderedDict()
 def load(self,index):
  # Tiny LRU retains only current example payloads; no full-cache RAM load.
  item=self.rows[index];key=item['id']
  if key not in self.memory:
   p=self.root/(digest(key)+'.pt');self.memory[key]=torch.load(p,weights_only=True,mmap=True)
   if len(self.memory)>4:self.memory.popitem(last=False)
  r=self.memory[key]
  assert r['id']==key and r['token_hash']==item['token_hash'] and r['contract_sha256']==self.contract
  return r
 def batch(self,indices,native=False,mse=False):
  rows=[self.load(i) for i in indices]
  if mse:
   n=max(len(r['positions']) for r in rows);dt=rows[0]['paired_target'].shape[-1];ds=rows[0]['paired_source'].shape[-1]
   x=torch.zeros(len(rows),n,dt);y=torch.zeros(len(rows),n,ds);m=torch.zeros(len(rows),n)
   for i,r in enumerate(rows):
    k=len(r['positions']);x[i,:k]=r['paired_target'];y[i,:k]=r['paired_source'];m[i,:k]=1
   return x.cuda(),y.cuda(),m.cuda()
  width=rows[0]['native_context' if native else 'target_context'].shape[-1];n=max(len(r['full_ids']) for r in rows)
  ids=torch.zeros(len(rows),n,dtype=torch.long);h=torch.zeros(len(rows),n,width,dtype=torch.bfloat16);m=torch.zeros(len(rows),n)
  for i,r in enumerate(rows):
   k=len(r['full_ids']);ids[i,:k]=torch.tensor(r['full_ids']);h[i,:k]=r['native_context' if native else 'target_context'];m[i,r['prompt_length']:k]=1
  return ids.cuda(),h.cuda(),m.cuda()
