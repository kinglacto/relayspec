"""Read existing half-cache tensors; select fewer rows, never rerun teachers."""
from pathlib import Path
import torch
from data import Cache as OriginalCache
from sampling import select_positions
HALF=Path(__file__).resolve().parent.parent/'dflash_mse50_20260914/cache/prompt_response/T1'
class Cache(OriginalCache):
 def __init__(self,c,n,root=None):super().__init__(c,n,root=HALF)
 def load(self,index):
  row=super().load(index)
  assert row['fraction']==.5 and row['segment']=='prompt_response'
  pos=select_positions(row['token_hash'],row['prompt_length'],row['sequence_length'],'prompt_response')
  lookup={p:i for i,p in enumerate(row['positions'])};idx=[lookup[p] for p in pos]
  return {**row,'positions':pos,'fraction':.25,'paired_target':row['paired_target'][idx],'paired_source':row['paired_source'][idx]}
