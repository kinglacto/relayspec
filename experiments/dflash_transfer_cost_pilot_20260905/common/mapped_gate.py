import json,time,hashlib
from pathlib import Path
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from vllm import LLM,SamplingParams
R=Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905")
ROOT=R.parents[1]
def sample(path,key):
 with safe_open(path,framework="pt") as f:
  s=f.get_slice(key);shape=s.get_shape()
  z=torch.stack([s[i,:] for i in [0,shape[0]//2,shape[0]-1]]).contiguous()
 return dict(shape=shape,sha256=hashlib.sha256(z.view(torch.uint8).numpy().tobytes()).hexdigest())
def target_sample(size,key):
 root=ROOT/"model_staging"/("dflash_qwen3_"+str(size)+"b")/"target"
 index=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
 return sample(root/index[key],key)
def main():
 draft=R/"variants/context_linear_16k/export"
 kw=dict(worker_extension_cls="mapped_worker.MappedWorker",model=str(ROOT/"model_staging/dflash_qwen3_8b/target"),
  dtype="bfloat16",max_model_len=2048,max_num_seqs=8,max_num_batched_tokens=2048,
  gpu_memory_utilization=.8,enable_prefix_caching=False,seed=42,
  attention_config={"backend":"FLASH_ATTN"},
  compilation_config={"cudagraph_capture_sizes":[1,2,4,8,16,32,64]},
  speculative_config={"method":"dflash","model":str(draft),"num_speculative_tokens":15})
 llm=LLM(**kw)
 observed=llm.collective_rpc("sd_weight_samples")[0]
 expected=dict(target_embedding=target_sample(8,"model.embed_tokens.weight"),
  target_head=target_sample(8,"lm_head.weight"),
  draft_embedding=target_sample(4,"model.embed_tokens.weight"),
  draft_head=target_sample(4,"model.embed_tokens.weight"),
  draft_fusion=sample(draft/"model.safetensors","fc.weight"),draft_head_tied=True)
 assert observed==expected,(observed,expected)
 tok=AutoTokenizer.from_pretrained(ROOT/"model_staging/dflash_qwen3_8b/target")
 texts=["What is 2 + 2? Answer with only the number.","Compute 13 * 17. Give a short explanation.",
  "Find the positive divisors of 196.","Repeat exactly: hello",
  "Numbers: "+", ".join(str(x) for x in range(200))+". What is the last number?"]
 prompts=[tok.apply_chat_template([{"role":"user","content":x}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for x in texts]
 rows=[]
 for cap in [1,15,16,17,64]:
  outputs=llm.generate(prompts,SamplingParams(temperature=0,max_tokens=cap),use_tqdm=False)
  for i,o in enumerate(outputs):
   out=o.outputs[0];assert 0<len(out.token_ids)<=cap
   rows.append(dict(prompt=i,cap=cap,ids=list(out.token_ids),text=out.text,finish_reason=out.finish_reason))
  assert outputs[0].outputs[0].text.strip()=="4"
  assert outputs[3].outputs[0].text.strip()=="hello"
 (R/"validation/mapped_contract.json").write_text(json.dumps(dict(passed=True,weight_samples=observed,
  known_correct=["2+2=4","exact hello"],rows=rows,config=kw),indent=2))
 print("MAPPED_CONTRACT_PASS",flush=True)
if __name__=="__main__":main()
