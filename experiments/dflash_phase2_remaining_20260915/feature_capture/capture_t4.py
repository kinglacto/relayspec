"""Original causal teacher passes over CPU-prepared, identically sampled prefixes."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contract import *
import torch
from transformers import AutoModel
p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');a=p.parse_args();pair='T4';c=config(pair);fp=fingerprint(pair)
if not a.preflight:
 gate(pair,'capture');check=read(run(pair)/'validation/prepared_capture_release.json');assert check['passed'] and check['manual_audit'] and check['fingerprint']==fp and check['script_sha']==sha(__file__)
m=read(run(pair)/('alignment_check' if a.preflight else 'alignment')/'manifest.json');assert m['complete'] and m['fingerprint']==fp
rows=m['rows'];assert len(rows)==(5 if a.preflight else 16384)
dest=run(pair)/('preflight_prepared_features' if a.preflight else 'features');dest.mkdir(parents=True,exist_ok=True)
for key,modelkey,layers in [('target','target_model','target_layers'),('source','source_model','source_layers')]:
 model=AutoModel.from_pretrained(resolve(c[modelkey]),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
 for index,r in enumerate(rows):
  f=dest/(digest(r['id'])+'_'+key+'.pt');positions=r[key+'_positions']
  if f.exists():
   old=torch.load(f,weights_only=True);assert old['fingerprint']==fp and old['positions']==positions;continue
  ids=torch.tensor([r[key+'_ids']],device='cuda')
  with torch.inference_mode():
   output=model(input_ids=ids,use_cache=False,output_hidden_states=True)
   h=torch.cat([output.hidden_states[i+1][0,positions] for i in c[layers]],-1).cpu().contiguous();assert torch.isfinite(h).all()
  if a.preflight:
   old=torch.load(run(pair)/'preflight_features'/f.name,weights_only=True);assert positions==old['positions'] and torch.equal(h,old['features']),'CPU-prepared capture differs from original capture'
  tmp=f.with_suffix('.tmp');torch.save(dict(id=r['id'],features=h,positions=positions,fingerprint=fp),tmp);tmp.replace(f);del output,h
  if (index+1)%128==0:print(key,index+1,len(rows),flush=True)
 del model;torch.cuda.empty_cache()
put(dest/'manifest.json',dict(complete=True,rows=rows,fingerprint=fp))
if a.preflight:put(run(pair)/'validation/prepared_capture_checks.json',dict(passed=True,fingerprint=fp,script_sha=sha(__file__),evidence='All10 target/source tensors exactly equal original causal capture; same source IDs and25% shared-prefix positions.'))
print('Complete',len(rows),'paired records')
