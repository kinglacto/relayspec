"""Generate only three previously omitted source-train rows with actual target LoRA."""
from common import *
import os,time
os.environ['SD_LONG']='1'
from runtime import llm,request
from vllm import SamplingParams
rows=json.loads((R/'setup/tail_train.json').read_text());assert len(rows)==3
engine=llm();tok=engine.get_tokenizer();ins=[{'prompt_token_ids':tok.apply_chat_template(x['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)} for x in rows]
t=time.perf_counter();outs=engine.generate(ins,SamplingParams(temperature=0,top_p=1,top_k=-1,seed=0,max_tokens=16384),lora_request=request(),use_tqdm=False)
saved=[]
for x,i,o in zip(rows,ins,outs):
 y=o.outputs[0];ids=list(y.token_ids);assert ids and len(ids)<=16384
 saved.append({'group_id':x['group_id'],'prompt_token_ids':i['prompt_token_ids'],'output_ids':ids,'full_ids':i['prompt_token_ids']+ids,'text':y.text,'finish_reason':y.finish_reason})
put(R/'rollouts/full/18016.json',{'rows':saved,'seconds':time.perf_counter()-t})
print('TAIL_COMPLETE',[(x['group_id'],len(x['output_ids']),x['finish_reason']) for x in saved],flush=True)
