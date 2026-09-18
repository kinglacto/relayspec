import json,time,sys
from pathlib import Path
from vllm import LLM,SamplingParams
R=Path("/tmp/yashas.kotre/spec_decode/experiments/dflash_transfer_cost_pilot_20260905")
def main():
 size=sys.argv[1]
 rows=[json.loads(x) for x in (R/"common/dataset/dev.jsonl").read_text().splitlines()]
 d=R/"evaluation/cost32r1"
 ar=[json.loads(x) for x in (d/("ar"+size+"-r0.jsonl")).read_text().splitlines()]
 modes=["native4"] if size=="4" else ["native8","naive"]
 cases=[]
 for mode in modes:
  p=d/(mode+"-r0.jsonl")
  if not p.exists():continue
  for a,b in zip(ar,[json.loads(x) for x in p.read_text().splitlines()]):
   if a["output_ids"]==b["output_ids"]:continue
   i=next((i for i,(x,y) in enumerate(zip(a["output_ids"],b["output_ids"])) if x!=y),
          min(a["output_tokens"],b["output_tokens"]))
   if i>=min(a["output_tokens"],b["output_tokens"]):
    cases.append(dict(mode=mode,index=a["index"],kind="length_only",position=i));continue
   cases.append(dict(mode=mode,index=a["index"],kind="token",position=i,
    ar_token=a["output_ids"][i],spec_token=b["output_ids"][i],
    ids=rows[a["index"]]["prompt_token_ids"]+a["output_ids"][:i]))
 llm=LLM(model=str(R.parents[1]/"model_staging"/("dflash_qwen3_"+size+"b")/"target"),
  dtype="bfloat16",max_model_len=2048,max_num_seqs=8,max_num_batched_tokens=2048,
  enable_prefix_caching=False,seed=42,gpu_memory_utilization=.8,
  attention_config={"backend":"FLASH_ATTN"},disable_log_stats=False)
 for c in cases:
  if c["kind"]!="token":continue
  o=llm.generate([{"prompt_token_ids":c["ids"]}],
   SamplingParams(temperature=0,max_tokens=1,logprobs=20),use_tqdm=False)[0]
  lp=o.outputs[0].logprobs[0];top=max(v.logprob for v in lp.values())
  c["reference_token"]=o.outputs[0].token_ids[0]
  c["reference_top_logprob"]=top
  c["alternatives"]={str(k):dict(logprob=lp[k].logprob,rank=lp[k].rank,token=lp[k].decoded_token,
    gap_to_reference_top=top-lp[k].logprob) if k in lp else None for k in [c["ar_token"],c["spec_token"]]}
  print("AUDIT",c["mode"],c["index"],c["position"],c["alternatives"],flush=True)
 (R/"validation"/("numerical_audit_r1_"+size+".json")).write_text(json.dumps(cases,indent=2))
if __name__=="__main__":main()
