"""Compare mapped prefixes with saved native outputs; no native/AR execution."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import *
from runtime import setup,dflash_generate
import torch
cell=sys.argv[1];c=config(R/'configs/T1.json')
target,wrapped,draft,tok,stops=setup(c,'mapped',R/'runs'/cell/'export')
checks=[]
for task in ['math','gsm','code','chat']:
 reference_path=R/'measurements'/f'T1_native_{task}_part0.json';reference=read(reference_path)
 assert reference['complete'] and reference['method']=='native' and len(reference['rows'])==128
 byid={r['id']:r for r in reference['rows']};rows=read(path(c['eval'][task]))
 def inputs(r):
  if 'prompt_token_ids' in r:return torch.tensor([r['prompt_token_ids']],device='cuda')
  return tok(tok.apply_chat_template(r['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False),return_tensors='pt',add_special_tokens=False).input_ids.cuda()
 ranked=sorted(rows,key=lambda r:inputs(r).numel())
 for row in [ranked[0],ranked[len(ranked)//2],ranked[-1]]:
  ids=inputs(row);out=dflash_generate(draft,wrapped,ids,64,stops,0,1,0,block_size=16,return_stats=True).output_ids[0,ids.shape[1]:].tolist()
  expected=byid[row['id']]['output_ids'][:64];checks.append(dict(task=task,id=row['id'],mapped=out,reference=expected,exact=out==expected,reference_sha=sha(reference_path)))
  put(HERE/'validation_eval'/f'{cell}.json',dict(complete=False,passed=all(r['exact'] for r in checks),rows=checks))
  assert out==expected,'Mapped prefix disagrees with saved native: audit before full evaluation'
put(HERE/'validation_eval'/f'{cell}.json',dict(complete=True,passed=True,rows=checks))
