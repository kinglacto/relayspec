"""Persist final teacher states while verifying paired five-layer alignment."""
from common import *
import argparse,os,time
p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=4);p.add_argument('--gate',action='store_true');a=p.parse_args()
os.environ['SD_LONG']='1'
import capture_runtime
capture_runtime.install()
import torch
from vllm import PoolingParams
from runtime import llm,request
engine=llm(pool=True);paths=sorted((R/'rollouts/full').glob('*.json'));assert paths
selected=json.loads((R/'setup/capture_gate.json').read_text())['shards'] if a.gate else None
for i,path in enumerate(paths):
 if selected is not None and path.stem not in selected:continue
 if not a.gate and i%a.workers!=a.worker:continue
 dst=R/'teacher/full'/(path.stem+'.pt')
 if dst.exists() and not a.gate:continue
 rows=json.loads(path.read_text())['rows'];cached=R/'features/full'/(path.stem+'.pt')
 old=torch.load(cached,weights_only=True,mmap=True,map_location='cpu') if cached.exists() else None
 if old:assert [x['full_ids'] for x in old['rows']]==[x['full_ids'] for x in rows]
 features=[];last=[];t=time.perf_counter();maxerr=0.
 # Unchunked canonical prefill; bounded scheduled-token budget selects batching.
 for begin in range(0,len(rows),4):
  batch=rows[begin:begin+4]
  outputs=engine.encode([{'prompt_token_ids':row['full_ids']} for row in batch],pooling_task='token_embed',pooling_params=PoolingParams(task='token_embed'),lora_request=request(),use_tqdm=False)
  for offset,(row,output) in enumerate(zip(batch,outputs)):
   j=begin+offset;h=output.outputs.data.to(dtype=torch.bfloat16,device='cpu');assert h.shape==(len(row['full_ids']),15360) and torch.isfinite(h).all()
   if old:
    err=float((h[:,:12800].float()-old['features'][j].float()).abs().max());maxerr=max(maxerr,err)
    assert torch.equal(h[:,:12800],old['features'][j]),(path,j,err)
   else:features.append(h[:,:12800].contiguous())
   last.append(h[:,12800:].contiguous())
 dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_suffix('.tmp');torch.save({'last_hidden':last,'rows':rows,'rollout_sha256':sha(path)},tmp);tmp.replace(dst)
 if old is None:
  torch.save({'features':features,'rows':rows,'rollout_sha256':sha(path)},cached)
 put(dst.with_suffix('.json'),{'seconds':time.perf_counter()-t,'bytes':dst.stat().st_size,'sha256':sha(dst),'paired_context_max_error':maxerr,'count':len(rows)})
 print('TEACHER_CAPTURE',path.stem,len(rows),time.perf_counter()-t,flush=True)
