"""Quarter coverage nested within the unchanged historical half sample."""
import hashlib,random,importlib.util
from pathlib import Path
p=Path(__file__).resolve().parent.parent/'dflash_mse50_20260914/sampling.py'
spec=importlib.util.spec_from_file_location('historical_half_sampling',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def select_positions(token_hash,prompt_length,length,segment):
 half=m.select_positions(token_hash,prompt_length,length,segment)
 spans=[('response',prompt_length,length)]
 if segment=='prompt_response':spans.insert(0,('prompt',0,prompt_length))
 out=[]
 for name,start,stop in spans:
  pool=[v for v in half if start<=v<stop]
  seed=int(hashlib.sha256(f'42:{token_hash}:mse25:{name}'.encode()).hexdigest()[:16],16)
  out.extend(random.Random(seed).sample(pool,(stop-start+3)//4))
 return sorted(out)
