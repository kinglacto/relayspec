"""Dense MSE view: reuse target stream and old half-source, add missing source only."""
from pathlib import Path
import torch
from data import Cache as OriginalCache
from common import digest,revision
HERE=Path(__file__).resolve().parent
HALF=HERE.parent/'dflash_mse50_20260914/cache/prompt_response/T1'
class Cache(OriginalCache):
 def __init__(self,c,n,root=None):
  super().__init__(c,n);self.extra=Path(root);self.c=c
 def load(self,index):
  raw=super().load(index);key=digest(raw['id']);half=torch.load(HALF/f'{key}.pt',weights_only=True,mmap=True);extra=torch.load(self.extra/f'{key}.pt',weights_only=True,mmap=True)
  for d in [half,extra]:assert d['id']==raw['id'] and d['token_hash']==raw['token_hash'] and d['contract_sha256']==revision(self.c)
  n=len(raw['full_ids']);a=half['positions'];b=extra['positions'];assert sorted(a+b)==list(range(n)) and not set(a)&set(b)
  assert extra['reference_relative_error']==0
  source=torch.empty(n,12800,dtype=torch.bfloat16);source[a]=half['paired_source'];source[b]=extra['paired_source']
  assert raw['target_context'].shape==(n,20480)
  return {**raw,'paired_target':raw['target_context'],'paired_source':source,'positions':list(range(n)),'fraction':1.,'segment':'prompt_response','sequence_length':n}
