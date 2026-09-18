"""Bounded active-LoRA output contract, no base-target inference."""
from runtime import *
import argparse,time
from vllm import SamplingParams
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['ar','native'],required=True);a=p.parse_args();engine=llm(spec=a.mode=='native');tok=engine.get_tokenizer()
SYSTEM='You are NanoCoder, an expert Senior Full-Stack Engineer and debugging agent.'
cases=[('short','Return only the Python expression for an empty dictionary.',32),('algorithm','Implement binary search in Python and explain its time complexity.',256),('debug','Fix this Python function: def add(a, b): return a - b',256),('frontend','Write a React button component with a disabled property.',256),('cap','Implement a complete AVL tree in Python with insertion and deletion.',16)];rows=[]
for key,text,cap in cases:
 ids=tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':text}],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False);assert tok.decode(ids).endswith('<think>\n\n</think>\n\n')
 t=time.perf_counter();o=engine.generate([{'prompt_token_ids':ids}],SamplingParams(temperature=0,top_p=1,top_k=-1,max_tokens=cap,seed=0),lora_request=request(),use_tqdm=False)[0].outputs[0]
 rows.append({'case':key,'prompt_token_ids':ids,'output_ids':list(o.token_ids),'text':o.text,'finish_reason':o.finish_reason,'seconds':time.perf_counter()-t,'emitted_thinking_tags':'<think>' in o.text or '</think>' in o.text})
put(R/f'validation/{a.mode}_probe.json',{'mode':a.mode,'rows':rows,'target':'BF16 Qwen3-4B plus active NanoCoder adapter','purpose':'Compatibility and output contract; not benchmark-quality estimate'})
