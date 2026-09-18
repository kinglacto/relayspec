import os,sys,time,json
from pathlib import Path
os.environ["VLLM_USE_V2_MODEL_RUNNER"]="0"
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
root=Path("/tmp/yashas.kotre/spec_decode")
run=root/"experiments/dflash_transfer_cost_pilot_20260905"
def main():
    mode=sys.argv[1]; size="4b" if "4" in mode else "8b"
    pair=root/"model_staging"/("dflash_qwen3_"+size)
    kwargs=dict(model=str(pair/"target"),dtype="bfloat16",max_model_len=2048,
     max_num_seqs=8,max_num_batched_tokens=2048,gpu_memory_utilization=0.80,
     enable_prefix_caching=False,seed=42,
     attention_config={"backend":"FLASH_ATTN"},
     compilation_config={"cudagraph_capture_sizes":[1,2,4,8,16,32,64]},
     disable_log_stats=False)
    if mode.startswith("native") or mode.startswith("naive"):
     kwargs["speculative_config"]={"method":"dflash","model":str((root/"model_staging/dflash_qwen3_4b/draft") if mode.startswith("naive") else pair/"draft"),"num_speculative_tokens":15}
    if mode.startswith("naive"):
        kwargs["hf_overrides"]={"architectures":["NaiveQwen3ForCausalLM"]}
    tok=AutoTokenizer.from_pretrained(pair/"target")
    texts=["What is 2 + 2? Answer with only the number.",
    "Compute 13 * 17. Give a short explanation.",
    "Find the positive divisors of 196.",
    "Repeat exactly: hello",
    "Numbers: "+", ".join(str(x) for x in range(200))+". What is the last number?"]
    prompts=[tok.apply_chat_template([{"role":"user","content":x}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for x in texts]
    t=time.perf_counter(); llm=LLM(**kwargs); setup=time.perf_counter()-t
    llm.generate(prompts[:1],SamplingParams(temperature=0,max_tokens=32),use_tqdm=False)
    rows=[]
    for cap in [64]:
     t=time.perf_counter()
     outputs=[llm.generate([p],SamplingParams(temperature=0,max_tokens=cap,logprobs=5),use_tqdm=False)[0] for p in prompts]
     elapsed=time.perf_counter()-t
     for i,o in enumerate(outputs):
      rows.append(dict(prompt=i,cap=cap,ids=list(o.outputs[0].token_ids),text=o.outputs[0].text,finish_reason=o.outputs[0].finish_reason,logprobs=[{str(k):v.logprob for k,v in z.items()} for z in o.outputs[0].logprobs]))
    result={"mode":mode,"kwargs":kwargs,"setup_wall_seconds":setup,"rows":rows}
    (run/"validation"/"custom_v3"/(mode+".json")).write_text(json.dumps(result,indent=2))
    print("NATIVE_CHECK_DONE",mode,setup,flush=True)

if __name__ == "__main__":
    main()
