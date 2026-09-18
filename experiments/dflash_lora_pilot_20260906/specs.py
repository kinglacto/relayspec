"""One staged sweep; modules reused across compositions, selection uses dev only."""
from dataclasses import dataclass,asdict
import hashlib,json
LENGTHS=(4096,)
SIZES=(1024,4096,8192,16384)
ORDERS=('linear','pre','post')
@dataclass(frozen=True)
class ModuleSpec:
 interface:str
 length:int
 size:int=4096
 order:str='linear'
 fusion:str='added'
 def __post_init__(self):
  assert self.interface in ('C','E','H') and self.length in LENGTHS and self.size in SIZES and self.order in ORDERS
  assert self.fusion in ('added','replacement')
  assert self.interface=='C' or self.fusion=='added'
 @property
 def id(self):return f'{self.interface}_l{self.length}_n{self.size}_{self.fusion}_{self.order}'
@dataclass(frozen=True)
class Variant:
 length:int
 size:int=4096
 context:tuple|None=('added','linear')
 embedding:str|None=None
 head:str|None=None
 def __post_init__(self):
  assert self.length in LENGTHS and self.size in SIZES
  assert self.context is not None or self.embedding is not None or self.head is not None
  for m in self.modules():m.__post_init__()
 def modules(self):
  out=[]
  if self.context:out.append(ModuleSpec('C',self.length,self.size,self.context[1],self.context[0]))
  for k,v in [('E',self.embedding),('H',self.head)]:
   if v:out.append(ModuleSpec(k,self.length,self.size,v))
  return out
 @property
 def id(self):return '__'.join(m.id for m in self.modules())
 def json(self):return asdict(self)
 @classmethod
 def parse(cls,x):
  x=dict(x)
  if x.get('context') is not None:x['context']=tuple(x['context'])
  return cls(**x)
def screen(length):
 return [Variant(length,context=(f,o),embedding=e,head=e) for f in ('added','replacement') for o in ORDERS for e in (None,'linear')]+[Variant(length,context=None,**{k:o}) for k in ('embedding','head') for o in ORDERS]
def order_screen(best):
 assert best.context and best.embedding=='linear' and best.head=='linear'
 return [Variant(best.length,context=best.context,embedding=o if k=='embedding' else 'linear',head=o if k=='head' else 'linear') for k in ('embedding','head') for o in ('pre','post')]
def sizes(best):return [Variant(best.length,n,best.context,best.embedding,best.head) for n in SIZES if n!=4096]
def initial():return [v for l in LENGTHS for v in screen(l)]
if __name__=='__main__':print(json.dumps({'initial_variants':[v.json() for v in initial()],'staged_total':112,'controls':['ar4','native4','ar8','native8'],'eval_prompts':128,'eval_output_cap':2048},indent=2))

def reduced():
 base=[v for v in screen(4096) if v.context is not None]
 for full in (False,True):
  base+=sizes(Variant(4096,context=('added','linear'),embedding='linear' if full else None,head='linear' if full else None))
 assert len(base)==18 and len({v.id for v in base})==18
 return base
