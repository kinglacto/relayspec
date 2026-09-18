"""Pinned target, original messages, raw vLLM output IDs. No speculative draft."""
import sys,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contract import *

def main():
 p=argparse.ArgumentParser();p.add_argument('--pair',required=True);p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);p.add_argument('--preflight',action='store_true');p.add_argument('--cap',type=int,default=4096);a=p.parse_args()
 assert 0<=a.part<a.parts and (a.preflight or a.cap==4096)
 from transformers import AutoTokenizer,GenerationConfig
 from vllm import LLM,SamplingParams
 c=config(a.pair);model=str(resolve(c['target_model']));tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
 allrows=read(HERE/'prompts.json')['rows'][:16384];assert len(allrows)==16384 and len({r['id'] for r in allrows})==16384
 eval_ids={r['id'] for t in TASKS for r in read(resolve(c['eval'][t]))};assert not eval_ids&{r['id'] for r in allrows}
 prepared=[]
 for i,r in enumerate(allrows):
  ids=tok.apply_chat_template(r['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False,**({"date_string":"11 Sep 2026"} if a.pair=="T3" else {}))
  if a.pair=='T2':assert ids==r['original_qwen_prompt_ids']
  assert len(ids)+a.cap<=c['max_context']
  prepared.append((i,r,ids))
 if a.preflight:
  ranked=sorted(prepared,key=lambda z:len(z[2]));selected=[ranked[i] for i in [0,1,len(ranked)//2,-2,-1]]
 else:
  release=read(run(a.pair)/'validation/vllm_generation_release.json');assert release['passed'] and release['manual_audit'] and release['generator_sha']==sha(__file__) and release['fingerprint']==fingerprint(a.pair)
  selected=[z for z in prepared if z[0]%a.parts==a.part]
 dest=run(a.pair)/(f'preflight_vllm_date11_{a.cap}' if a.preflight else 'rollouts');dest.mkdir(parents=True,exist_ok=True)
 pending=[]
 fp=fingerprint(a.pair);psha=sha(HERE/'prompts.json');gsha=sha(__file__)
 for i,r,ids in selected:
  f=dest/(digest(r['id'])+'.json')
  if f.exists():
   old=read(f);assert old['prompt_token_ids']==ids and old['fingerprint']==fp and old['source_prompts_sha']==psha
  else:pending.append((i,r,ids))
 if not pending:print('Nothing missing',flush=True);return
 gc=GenerationConfig.from_pretrained(model,local_files_only=True);stops=gc.eos_token_id;stops=stops if isinstance(stops,list) else [stops]
 llm=LLM(model=model,dtype='bfloat16',seed=42,enable_prefix_caching=False,max_num_seqs=128,max_num_batched_tokens=8192,max_model_len=c['max_context'],gpu_memory_utilization=.9)
 params=SamplingParams(temperature=0,top_p=1,top_k=-1,max_tokens=a.cap,seed=42,stop_token_ids=stops)
 for offset in range(0,len(pending),128):
  batch=pending[offset:offset+128];start=time.perf_counter();outputs=llm.generate([{'prompt_token_ids':ids} for _,_,ids in batch],params,use_tqdm=False);elapsed=time.perf_counter()-start
  assert len(outputs)==len(batch)
  for (_,r,ids),o in zip(batch,outputs):
   assert list(o.prompt_token_ids)==ids and len(o.outputs)==1
   out=o.outputs[0];tokens=list(out.token_ids);assert tokens and len(tokens)<=a.cap and out.finish_reason in ['stop','length']
   if out.finish_reason=='length':assert len(tokens)==a.cap
   put(dest/(digest(r['id'])+'.json'),dict(id=r['id'],prompt_token_ids=ids,output_ids=tokens,full_ids=ids+tokens,prompt_length=len(ids),messages=r['messages'],fingerprint=fp,source_prompts_sha=psha,generator_sha=gsha,backend='vllm',finish_reason=out.finish_reason,stop_reason=out.stop_reason,batch_seconds=elapsed,response_cap=a.cap))
  print('Saved',offset+len(batch),'of',len(pending),'seconds',elapsed,flush=True)
 if a.preflight:put(dest/'manifest.json',dict(complete=True,files=[str(dest/(digest(r['id'])+'.json')) for _,r,_ in selected],fingerprint=fp,generator_sha=gsha))
if __name__=='__main__':main()
