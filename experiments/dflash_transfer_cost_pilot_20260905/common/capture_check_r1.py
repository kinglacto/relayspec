import os,json,time,sys
from pathlib import Path
from vllm import LLM,PoolingParams
R=Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905")
def main():
 size=sys.argv[1]
 rows=[json.loads(x) for x in (R/"common/dataset/dev.jsonl").read_text().splitlines()[:4]]
 model=R.parents[1]/"model_staging"/("dflash_qwen3_"+size+"b")/"target"
 t=time.perf_counter()
 llm=LLM(model=str(model),runner="pooling",dtype="bfloat16",max_model_len=2048,
  hf_overrides={"architectures":["CaptureQwen3ForCausalLM"]},
  pooler_config={"task":"token_embed"},max_num_seqs=8,max_num_batched_tokens=2048,
  enable_chunked_prefill=False,enable_prefix_caching=False,gpu_memory_utilization=.8,
  attention_config={"backend":"FLASH_ATTN"})
 outs=llm.encode([{"prompt_token_ids":x["prompt_token_ids"]} for x in rows],
  pooling_task="token_embed",pooling_params=PoolingParams(task="token_embed"),use_tqdm=False)
 import torch
 vals=[]
 for x,o in zip(rows,outs):
  z=o.outputs.data
  assert z.shape==(min(32,len(x["prompt_token_ids"])),5*(2560 if size=="4" else 4096)),z.shape
  assert torch.isfinite(z).all()
  vals.append(z.to(torch.bfloat16).cpu())
 torch.save({"features":vals,"ids":[x["prompt_token_ids"] for x in rows]},
  R/"validation"/"capture_r1"/("capture_"+size+".pt"))
 print("CAPTURE_OK",size,[list(x.shape) for x in vals],"wall",time.perf_counter()-t,flush=True)
if __name__=="__main__":main()
