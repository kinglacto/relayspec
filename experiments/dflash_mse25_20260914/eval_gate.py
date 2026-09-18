"""Check new exports against fresh native speculation on representative prompts."""
import sys,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import *
from runtime import setup,dflash_generate
import torch
p=argparse.ArgumentParser();p.add_argument('cell');a=p.parse_args();c=config(R/'configs/T1.json');release(c,'eval')
export=R/'runs'/a.cell/'export'
target,wrapped,draft,tok,stops=setup(c,'mapped',export)
_,native_wrapped,native_draft,_,_=setup(c,'native',None)
results=[]
for task in ['math','gsm','code','chat']:
 rows=read(path(c['eval'][task]))
 def inputs(r):
  if 'prompt_token_ids' in r:return torch.tensor([r['prompt_token_ids']],device='cuda')
  return tok(tok.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False),return_tensors='pt',add_special_tokens=False).input_ids.cuda()
 ranked=sorted(rows,key=lambda r:inputs(r).numel())
 for row in [ranked[0],ranked[len(ranked)//2],ranked[-1]]:
  ids=inputs(row)
  outs=[]
  for dr,ta in [(draft,wrapped),(native_draft,native_wrapped)]:
   out=dflash_generate(dr,ta,ids,64,stops,0,1,0,block_size=16,return_stats=True).output_ids[0,ids.shape[1]:].tolist();outs.append(out)
  results.append(dict(task=task,id=row['id'],mapped=outs[0],native=outs[1],exact=outs[0]==outs[1]))
  put(HERE/'validation_eval'/f'{a.cell}.json',dict(passed=all(x['exact'] for x in results),complete=False,rows=results))
  assert outs[0]==outs[1], 'New native-output discrepancy; manual audit required before scaling'
put(HERE/'validation_eval'/f'{a.cell}.json',dict(passed=True,complete=True,rows=results,contract='Native-speculative output equality; no AR-equivalence claim'))
