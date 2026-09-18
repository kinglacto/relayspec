"""Expand source samples once, reuse existing target tensors; no generation."""
from pathlib import Path
import sys,argparse,random,time,json
E=Path(__file__).resolve().parent;P=E.parent;sys.path.insert(0,str(P))
import torch
from common import config,read,put,digest,path,revision
from data import Cache
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--preflight',action='store_true');a=p.parse_args();c=config(P/'configs/T1.json');cache=Cache(c,8 if a.preflight else 16384);root=E/('validation_cache' if a.preflight else 'mse_cache');root.mkdir(parents=True,exist_ok=True)
from transformers import AutoModel
model=AutoModel.from_pretrained(path(c['source_model']),torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval();stats=[];t0=time.perf_counter()
with torch.inference_mode():
 for i in range(a.worker,len(cache.rows),a.workers):
  item=cache.rows[i];dest=root/(digest(item['id'])+'.pt')
  if dest.exists():continue
  r=cache.load(i);oldpos=r['positions'];rng=random.Random(int(digest({'id':r['id'],'sweep':42})[:16],16));order=list(range(len(oldpos)));rng.shuffle(order)
  if i<4096:
   candidates=[p for p in range(r['prompt_length'],len(r['full_ids'])-1) if p not in set(oldpos)];rng.shuffle(candidates);extra=candidates[:max(0,128-len(oldpos))];pos=oldpos+extra
   ids=torch.tensor([r['full_ids']],device='cuda');o=model(input_ids=ids,use_cache=False,output_hidden_states=True);hs=torch.cat([o.hidden_states[l+1][0,pos] for l in c['source_layers']],-1).cpu();ht=r['target_context'][pos].clone();del o
   diff=(hs[:len(oldpos)].float()-r['paired_source'].float());stats.append({'id':r['id'],'max_abs_source_difference':float(diff.abs().max()),'relative_source_error':float(diff.norm()/r['paired_source'].float().norm()),'positions':len(pos)})
   order+=list(range(len(oldpos),len(pos)))
  else:pos=oldpos;ht=r['paired_target'].clone();hs=r['paired_source'].clone()
  z={k:r[k] for k in ['id','token_hash','contract_sha256']};z.update(positions=pos,paired_target=ht,paired_source=hs,selection_order=order)
  assert torch.isfinite(ht).all() and torch.isfinite(hs).all() and ht.shape[0]==hs.shape[0]==len(pos)
  tmp=dest.with_suffix('.tmp');torch.save(z,tmp);tmp.replace(dest)
put(root/f'worker{a.worker}.json',{'complete':True,'records':len(range(a.worker,len(cache.rows),a.workers)),'comparisons':stats,'seconds':time.perf_counter()-t0,'generated_tokens':0,'contract':revision(c)})
