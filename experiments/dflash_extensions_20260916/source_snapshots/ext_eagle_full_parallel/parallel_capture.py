"""Three EAGLE features on existing identical saved trajectories; no generation."""
import argparse,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import *
from data import cohort
sys.path.insert(0,str(HERE.parent/'dflash_mse25_20260914'))
from sampling import select_positions
import torch
from transformers import AutoModel
p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--indices',required=True);a=p.parse_args()
c=read(HERE.parent/'dflash_phase2_20260913/configs/T1.json');r=read(HERE/'config.json')
if not a.preflight:assert read(HERE/'validation/eagle_capture_approved.json')['passed']
all_rows=cohort(c,r['examples']);indices=read(a.indices)['remaining_indices'][a.worker::a.workers];rows=[all_rows[i] for i in indices]
out=HERE/'cache/eagle';out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
models=[AutoModel.from_pretrained(path(c[k]),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval() for k in ['target_model','source_model']]
# Upstream collects the input of blocks 2, N//2 and N-3: HF hidden tuple indices.
for m in models:assert [2,m.config.num_hidden_layers//2,m.config.num_hidden_layers-3]==r['eagle_hf_hidden_indices']
for k,row in enumerate(rows):
 dest=out/(digest(row['id'])+'.pt')
 if dest.exists():
  old=torch.load(dest,weights_only=True,mmap=True);assert old['token_hash']==row['token_hash'] and old['layers']==r['eagle_hf_hidden_indices'];continue
 saved=read(path(row['tokens_file']));ids=saved['full_ids'];prompt=saved['prompt_length'];assert digest(ids)==row['token_hash']
 pos=select_positions(row['token_hash'],prompt,len(ids),'prompt_response');pairs=[]
 with torch.inference_mode():
  for m in models:
   captured={}
   handles=[m.layers[i].register_forward_pre_hook(lambda mod,args,i=i:captured.__setitem__(i,args[0][0,pos].detach().cpu())) for i in r['eagle_hf_hidden_indices']]
   m(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
   for h in handles:h.remove()
   pairs.append(torch.cat([captured[i] for i in r['eagle_hf_hidden_indices']],-1))
  assert all(torch.isfinite(x).all() for x in pairs)
 payload=dict(id=row['id'],token_hash=row['token_hash'],full_ids=ids,prompt_length=prompt,sequence_length=len(ids),positions=pos,fraction=.25,segment='prompt_response',paired_target=pairs[0],paired_source=pairs[1],contract_sha256=revision(c),layers=r['eagle_hf_hidden_indices'])
 tmp=dest.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(dest)
 put(HERE/f'parallel_capture_{a.worker}.json',dict(completed=k+1,total=len(rows),elapsed_seconds=time.perf_counter()-start,preflight=a.preflight))
put(HERE/f'parallel_capture_{a.worker}.json',dict(complete=True,total=len(rows),elapsed_seconds=time.perf_counter()-start,preflight=a.preflight))
