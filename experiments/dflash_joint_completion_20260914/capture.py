"""Teacher-forced paired features on fixed held-out saved native trajectories."""
from shared import *
import argparse,time,torch
from transformers import AutoModel
p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');a=p.parse_args()
if not a.preflight:gate('capture')
rows=read(HERE/'selection.json')['rows'];rows=[r for i,r in enumerate(rows) if i%8 in (0,7)] if a.preflight else rows
out=HERE/'features';out.mkdir(exist_ok=True)
for model_key,layers,key in [('target_model',C['target_layers'],'target'),('source_model',C['source_layers'],'source')]:
 model=AutoModel.from_pretrained(path(C[model_key]),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
 with torch.inference_mode():
  for r in rows:
   name=hashlib.sha256(r['id'].encode()).hexdigest();dest=out/f'{name}_{key}.pt'
   if dest.exists():continue
   toks=r['prompt_token_ids']+r['output_ids'];n=len(r['prompt_token_ids']);assert len(toks)<=8192
   t=time.perf_counter();x=torch.tensor([toks],device='cuda');y=model(x,use_cache=False,output_hidden_states=True)
   positions=sorted(set(torch.linspace(0,n-1,min(32,n)).long().tolist()+torch.linspace(n,len(toks)-1,min(32,len(toks)-n)).long().tolist()))
   z=torch.cat([y.hidden_states[i+1][0] for i in layers],-1).cpu();assert torch.isfinite(z).all()
   payload=dict(id=r['id'],task=r['task'],ids=toks,prompt_length=n,positions=positions,features=z if key=='target' else z[positions],full_features=key=='target',teacher_revision=C['target_revision' if key=='target' else 'source_revision'])
   tmp=dest.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(dest);print(key,r['task'],r['id'],len(toks),time.perf_counter()-t,flush=True);del y,z
 del model;torch.cuda.empty_cache()
put(HERE/'validation'/('capture_preflight.json' if a.preflight else 'capture_complete.json'),dict(complete=True,records=len(rows),source_hashes=source_hashes()))
