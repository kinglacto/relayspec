"""Teacher-force saved IDs; persist only source positions absent from MSE50."""
import sys,argparse,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import *
from data import cohort
import torch
p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
c=config(R/'configs/T1.json');rows=cohort(c,8192);dest=HERE/('validation' if a.preflight else 'cache')/'prompt_response/T1';dest.mkdir(parents=True,exist_ok=True)
if not a.preflight:assert (HERE/'validation/T1_prompt_response_approved.json').exists()
indices=list(range(a.worker,len(rows),a.workers))
if a.preflight:indices=sorted(set(list(range(8))+[min(range(len(rows)),key=lambda i:rows[i]['length']),max(range(len(rows)),key=lambda i:rows[i]['length']),8191]))
from transformers import AutoModel
model=AutoModel.from_pretrained(path(c['source_model']),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval();start=time.perf_counter();stats=[]
with torch.inference_mode():
 for i in indices:
  row=rows[i];saved=read(row['tokens_file']);ids=saved['full_ids'];assert digest(ids)==row['token_hash'];key=digest(row['id']);half=torch.load(HERE.parent/'dflash_mse50_20260914/cache/prompt_response/T1'/f'{key}.pt',weights_only=True,mmap=True)
  assert half['token_hash']==row['token_hash'] and half['contract_sha256']==revision(c)
  selected=set(half['positions']);missing=[j for j in range(len(ids)) if j not in selected];out=dest/f'{key}.pt'
  if out.exists():
   prev=torch.load(out,weights_only=True,mmap=True);assert prev['token_hash']==row['token_hash'] and prev['positions']==missing and prev['reference_relative_error']==0;continue
  h=model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False,output_hidden_states=True)
  source=torch.cat([h.hidden_states[l+1][0] for l in c['source_layers']],-1).cpu();del h
  diff=source[half['positions']].float()-half['paired_source'].float();err=float(diff.norm()/half['paired_source'].float().norm().clamp_min(1e-9));assert err==0, f'Existing labels changed: {err}'
  values=source[missing].contiguous();assert torch.isfinite(values).all()
  payload={'id':row['id'],'token_hash':row['token_hash'],'contract_sha256':revision(c),'positions':missing,'paired_source':values,'reference_relative_error':err,'sequence_length':len(ids),'prompt_length':saved['prompt_length'],'coverage':'complement of persisted MSE50'}
  tmp=out.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(out);stats.append({'id':row['id'],'full_positions':len(ids),'new_positions':len(missing),'reference_relative_error':err});put(dest/f'progress_{a.worker}.json',{'examples':len(stats),'expected':len(indices),'seconds':time.perf_counter()-start})
put(dest/f'worker_{a.worker}.json',{'complete':True,'examples':len(indices),'seconds':time.perf_counter()-start,'generated_tokens':0,'comparisons':stats})
