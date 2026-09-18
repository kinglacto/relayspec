"""Verify native vLLM LoRA target + frozen native DFlash, without training."""
import os,json,time,sys
from pathlib import Path
from vllm import LLM,SamplingParams
from vllm.lora.request import LoRARequest
R=Path(__file__).resolve().parent;BASE=R.parents[1]
name='math_grpo';adapter=BASE/'model_staging/qwen3_4b_math_lora_20260906'/name
(R/'validation').mkdir(exist_ok=True)
pair=BASE/'model_staging/dflash_qwen3_4b'
llm=LLM(model=str(pair/'target'),dtype='bfloat16',enable_lora=True,max_lora_rank=32,max_loras=1,max_model_len=4096,max_num_seqs=8,max_num_batched_tokens=2048,gpu_memory_utilization=.8,enable_prefix_caching=False,generation_config='vllm',seed=0,attention_config={'backend':'FLASH_ATTN'},speculative_config={'method':'dflash','model':str(pair/'draft'),'num_speculative_tokens':15},compilation_config={'cudagraph_capture_sizes':[1,2,4,8,16,32,64]})
tok=llm.get_tokenizer();req=LoRARequest(name,1,str(adapter));params=SamplingParams(temperature=0,top_p=1,top_k=-1,min_p=0,max_tokens=64,seed=0,stop_token_ids=[151645])
questions=['What is 2 + 2? Answer with only the number.','Repeat exactly: hello','Write a short paragraph about a rainy afternoon.','Compute 13 times 17 and briefly explain.']
inputs=[{'prompt_token_ids':tok.apply_chat_template([{'role':'user','content':q}],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)} for q in questions]
outputs=llm.generate(inputs,params,lora_request=req,use_tqdm=False)
rows=[{'prompt':q,'text':x.outputs[0].text,'output_ids':list(x.outputs[0].token_ids),'finish_reason':x.outputs[0].finish_reason} for q,x in zip(questions,outputs)]
assert len(rows)==4 and all(x['output_ids'] for x in rows)
loaded=llm.collective_rpc('list_loras');assert all(1 in x for x in loaded),loaded
(R/'validation'/f'{name}_runtime.json').write_text(json.dumps({'adapter':name,'adapter_loaded':True,'loaded_adapter_ids':[list(x) for x in loaded],'rows':rows,'backend':'vllm native LoRA + native DFlash','quality_claim':False},indent=2));print('PROBE_DONE',name,flush=True)
