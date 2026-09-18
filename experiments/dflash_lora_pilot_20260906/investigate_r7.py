import sys,json,time,os
from pathlib import Path
from vllm import LLM,SamplingParams
from math_pipeline_r2 import R,PAIR,rows,inputs,request,put
side,mode=sys.argv[1:3];root=R/'validation/investigation_r7';root.mkdir(parents=True,exist_ok=True)
kw=dict(async_scheduling=False,worker_extension_cls='investigate_worker_r2.AuditWorker',model=str(PAIR/'target'),dtype='bfloat16',enable_lora=True,max_lora_rank=32,max_loras=1,max_model_len=5120,max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',enforce_eager=mode=='eager',compilation_config={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[1,2,4,8,16,32,64]})
if side in ('native','mapped'):kw['speculative_config']={'method':'dflash','model':str(R/('exports/explicit_mapped' if side=='mapped' else 'exports/explicit_native')),'num_speculative_tokens':15}
engine=LLM(**kw);data=rows('eval')[:8];ins=inputs(engine,data)
engine.generate(inputs(engine,rows('train')[:2]),SamplingParams(temperature=0,max_tokens=32),lora_request=request(),use_tqdm=False)
weights=engine.collective_rpc('fingerprints');
if side in ('native','mapped'):assert all(x['draft_sharing']['same_embedding_object'] is False and 'LoRA' not in x['draft_sharing']['embedding_type'] for x in weights)
put(root/f'{side}_{mode}_weights.json',weights)
out=[]
for repeat in range(2):
 for i in range(8):
  o=engine.generate([ins[i]],SamplingParams(temperature=0,max_tokens=256,logprobs=5,seed=0),lora_request=request(),use_tqdm=False)[0].outputs[0]
  out.append({'index':i,'repeat':repeat,'prompt_ids':ins[i]['prompt_token_ids'],'ids':list(o.token_ids),'text':o.text,'logprobs':[{str(k):v.logprob for k,v in d.items()} for d in o.logprobs]})
  put(root/f'{side}_{mode}.json',{'kwargs':kw,'batch_invariant':os.environ.get('VLLM_BATCH_INVARIANT'),'rows':out});print('DONE',side,mode,repeat,i,flush=True)
