"""Observe canonical vLLM engine.step outputs; persist finished requests atomically.
The upstream scheduler, sampling, outputs and LLM.generate loop are unchanged.
"""
from common import *
from collections import defaultdict,deque
import time,os
from vllm import SamplingParams
import benchmark_safe_r3 as b

def run(engine,pending,old,request):
 directory=R/'row_cache';directory.mkdir(exist_ok=True)
 def path(gid):return directory/(hashlib.sha256(gid.encode()).hexdigest()+'.json')
 contract={'target_revision':'f078bfc2722bdb7bf644906cc7d81662ab3de9d2','cap':16384,'temperature':0,'top_p':1,'top_k':-1,'seed':0,'thinking':False}
 inputs=b.inputs(engine,pending);new={};todo=[];prompts=[]
 for x,ins in zip(pending,inputs):
  p=path(x['group_id'])
  if p.exists():
   cached=json.loads(p.read_text());assert cached['contract']==contract and cached['row']['prompt_token_ids']==ins['prompt_token_ids'];new[x['group_id']]=cached['row']
  else:todo.append(x);prompts.append(ins)
 if not todo:return new
 original=engine.llm_engine.step;callback=lambda output:None
 def step(*args,**kwargs):
  outputs=original(*args,**kwargs)
  for output in outputs:
   if output.finished:callback(output)
  return outputs
 engine.llm_engine.step=step
 try:
  # Exercise the persistence observation on natural stop and cap completion;
  # compare every callback result with both canonical return and saved AR prefix.
  short=sorted(old.values(),key=lambda x:len(x['output_ids']));selected=[short[0],short[-1]];seen={}
  def check(o):seen[o.request_id]=(list(o.outputs[0].token_ids),o.outputs[0].finish_reason)
  callback=check
  outputs=engine.generate([{'prompt_token_ids':x['prompt_token_ids']} for x in selected],SamplingParams(temperature=0,top_p=1,top_k=-1,max_tokens=64,seed=0),lora_request=request(),use_tqdm=False)
  for x,o in zip(selected,outputs):
   expected=x['output_ids'][:64];finish='length' if len(x['output_ids'])>=64 else x['finish_reason'];assert seen[o.request_id]==(list(o.outputs[0].token_ids),o.outputs[0].finish_reason)==(expected,finish)
  put(R/f'validation/persistence_gate_{os.getpid()}.json',{'passed':True,'cases':[{'group_id':x['group_id'],'token_ids':seen[o.request_id][0],'finish_reason':seen[o.request_id][1]} for x,o in zip(selected,outputs)],'canonical_return_and_reference_exact':True,'hook':'observe unchanged LLMEngine.step finished RequestOutput values'})
  lookup=defaultdict(deque)
  for x,ins in zip(todo,prompts):lookup[tuple(ins['prompt_token_ids'])].append(x['group_id'])
  def save(o):
   gid=lookup[tuple(o.prompt_token_ids)].popleft();z=o.outputs[0];ids=list(z.token_ids)
   if gid in old:assert ids[:len(old[gid]['output_ids'])]==old[gid]['output_ids'],'Original prefix changed'
   row={'group_id':gid,'prompt_token_ids':list(o.prompt_token_ids),'output_ids':ids,'full_ids':list(o.prompt_token_ids)+ids,'text':z.text,'finish_reason':z.finish_reason}
   put(path(gid),{'contract':contract,'row':row});new[gid]=row
  callback=save
  outputs=engine.generate(prompts,SamplingParams(temperature=0,top_p=1,top_k=-1,max_tokens=16384,seed=0),lora_request=request(),use_tqdm=True)
  for x,o in zip(todo,outputs):assert new[x['group_id']]['output_ids']==list(o.outputs[0].token_ids) and new[x['group_id']]['finish_reason']==o.outputs[0].finish_reason
  assert len(new)==len(pending)
 finally:engine.llm_engine.step=original
 return new
