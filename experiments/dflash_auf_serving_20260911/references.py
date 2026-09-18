def main():
 from pathlib import Path
 import json,os
 R=Path(__file__).resolve().parent;ROOT=R.parents[1];missing=json.loads((R/'setup/missing_references.json').read_text())
 if missing:
  from vllm import LLM,SamplingParams
  from vllm.lora.request import LoRARequest
  assert os.environ['VLLM_BATCH_INVARIANT']=='1'
  adapters=[LoRARequest('math',1,str(ROOT/'model_staging/qwen3_4b_math_lora_20260906/math_grpo')),LoRARequest('kicad',2,str(ROOT/'experiments/dflash_kicad_mechanism_20260908/adapter')),LoRARequest('nanocoder',3,str(ROOT/'experiments/dflash_nanocoder_20260909/adapter'))]
  engine=LLM(model=str(ROOT/'model_staging/dflash_qwen3_4b/target'),dtype='bfloat16',enable_lora=True,max_lora_rank=64,max_loras=3,max_model_len=16384,max_num_seqs=12,max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',async_scheduling=False,compilation_config={'mode':0})
  out={}
  for key,row in missing.items():
   r=engine.generate([{'prompt_token_ids':row['prompt_token_ids']}],SamplingParams(temperature=0,top_p=1,top_k=-1,seed=0,max_tokens=row['max_tokens']),lora_request=adapters[row['domain']],use_tqdm=False)[0].outputs[0];out[key]={'reference_ids':list(r.token_ids),'reference_finish':r.finish_reason}
  (R/'setup/extra_references.json').write_text(json.dumps(out,indent=2)+'\n')
 print('REFERENCES_READY')

if __name__ == "__main__":
 main()
