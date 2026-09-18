import os,json,time,sys,hashlib
from pathlib import Path
R=Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905")
ROOT=R.parents[1]
def main():
 import argparse,torch
 from vllm import LLM,PoolingParams
 ap=argparse.ArgumentParser();ap.add_argument("size",choices=["4","8"]);ap.add_argument("--count",type=int,required=True);ap.add_argument("--split",default="train");a=ap.parse_args()
 dst=R/"features"/a.split/a.size;dst.mkdir(parents=True,exist_ok=True)
 paths=sorted((R/"common/rollouts"/a.split).glob("*.jsonl"))[:(a.count+127)//128]
 assert len(paths)==(a.count+127)//128
 missing=[p for p in paths if not (dst/(p.stem+".pt")).exists()]
 if not missing:return
 t=time.perf_counter()
 llm=LLM(model=str(ROOT/"model_staging"/("dflash_qwen3_"+a.size+"b")/"target"),
  runner="pooling",hf_overrides={"architectures":["CaptureQwen3ForCausalLM"]},
  pooler_config={"task":"token_embed"},dtype="bfloat16",max_model_len=2048,
  max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.8,
  enable_chunked_prefill=False,enable_prefix_caching=False,
  attention_config={"backend":"FLASH_ATTN"})
 setup=time.perf_counter()-t
 for path in missing:
  rows=[json.loads(x) for x in path.read_text().splitlines()]
  t=time.perf_counter()
  outs=llm.encode([{"prompt_token_ids":x["full_ids"]} for x in rows],
   pooling_task="token_embed",pooling_params=PoolingParams(task="token_embed"),use_tqdm=False)
  capture_seconds=time.perf_counter()-t
  zs=[o.outputs.data.to(torch.bfloat16).cpu() for o in outs]
  for x,z in zip(rows,zs):
   assert z.shape==(min(32,len(x["full_ids"])),5*(2560 if a.size=="4" else 4096))
   assert torch.isfinite(z).all()
  # All selected prompts have at least 32 tokens; retain list support for shorter cases.
  t=time.perf_counter();out=dst/(path.stem+".pt");tmp=out.with_suffix(".part")
  torch.save(dict(features=zs,group_ids=[x["group_id"] for x in rows],
   positions=[torch.linspace(0,len(x["full_ids"])-1,min(32,len(x["full_ids"]))).round().long() for x in rows],
   rollout_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),layers=[1,9,17,25,33]),tmp)
  tmp.replace(out)
  meta=dict(count=len(rows),capture_wall_seconds=capture_seconds,
   write_wall_seconds=time.perf_counter()-t,bytes=out.stat().st_size,setup_wall_seconds=setup,
   slurm_job_id=os.environ.get("SLURM_JOB_ID"),positions=sum(len(z) for z in zs))
  out.with_suffix(".meta.json").write_text(json.dumps(meta,indent=2))
  print("CAPTURE",a.split,a.size,path.stem,meta,flush=True)
if __name__=="__main__":main()
