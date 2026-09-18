"""Dense context capture on already saved target-LoRA token sequences; no decode."""
import os,time,argparse,json
from common import *
def main(a):
 os.environ['SD_CAPTURE_INDEX']=str(OLD/'setup/index_full.json')
 os.environ['SD_CAPTURE_DENSE_CHECK']='1'
 import capture_runtime
 capture_runtime.install()
 import torch
 from vllm import PoolingParams
 import benchmark_safe_r3 as b
 from vllm import LLM
 engine=LLM(model=str(PAIR/'target'),dtype='bfloat16',enable_lora=True,max_lora_rank=32,max_loras=1,max_model_len=5120,max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',runner='pooling',hf_overrides={'architectures':['CaptureQwen3ForCausalLM']},pooler_config={'task':'token_embed'},enable_chunked_prefill=False,compilation_config={'mode':0},async_scheduling=False)
 paths=sorted((OLD/'rollouts/full').glob('*.json'))[:a.shards]
 if a.tag=='check_boundary':
  allrows=[(p,x) for p in sorted((OLD/'rollouts/full').glob('*.json')) for x in json.loads(p.read_text())['rows']]
  chosen={min(allrows,key=lambda px:len(px[1]['output_ids']))[0],max(allrows,key=lambda px:len(px[1]['full_ids']))[0]}
  chosen.update(p for p,x in allrows if x['finish_reason']=='length')
  paths=sorted(chosen)
 started=time.perf_counter();total=0
 for i,p in enumerate(paths):
  if i%a.workers!=a.worker:continue
  dst=R/'features'/a.tag/(p.stem+'.pt')
  if dst.exists():continue
  data=json.loads(p.read_text())['rows'];states=[];t=time.perf_counter()
  for start in range(0,len(data),4):
   batch=data[start:start+4]
   outs=engine.encode([{'prompt_token_ids':x['full_ids']} for x in batch],pooling_task='token_embed',pooling_params=PoolingParams(task='token_embed'),lora_request=b.request(),use_tqdm=False)
   for x,o in zip(batch,outs):
    h=o.outputs.data.to(dtype=torch.bfloat16,device='cpu');assert h.shape==(len(x['full_ids']),12800) and torch.isfinite(h).all()
    states.append(h.contiguous());total+=h.shape[0]
  dst.parent.mkdir(parents=True,exist_ok=True)
  tmp=dst.with_suffix('.tmp');torch.save({'features':states,'rows':data,'rollout_sha256':sha(p)},tmp);tmp.replace(dst)
  put(dst.with_suffix('.json'),{'seconds':time.perf_counter()-t,'bytes':dst.stat().st_size,'sha256':sha(dst),'source':str(p)})
  print('CAPTURE',p.stem,len(data),flush=True)
 put(R/'results'/f'capture_{a.tag}_{a.worker}.json',{'seconds_after_setup':time.perf_counter()-started,'tokens':total,'worker':a.worker})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--tag',default='check');p.add_argument('--shards',type=int,default=1);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);main(p.parse_args())
