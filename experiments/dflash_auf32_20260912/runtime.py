from common import *
ADAPTER=R.parent/'dflash_kicad_mechanism_20260908/adapter' if DOMAIN=='kicad' else (R.parent/'dflash_nanocoder_20260909/adapter' if DOMAIN=='nanocoder' else BASE/'model_staging/qwen3_4b_math_lora_20260906/math_grpo')
def request():
 from vllm.lora.request import LoRARequest
 return LoRARequest(DOMAIN,1,str(ADAPTER))
def llm(spec=False,pool=False,draft=None):
 from vllm import LLM
 assert os.environ.get('VLLM_BATCH_INVARIANT')=='1' or os.environ.get('SD_PERFORMANCE_PROFILE')=='optimized'
 if draft and (Path(draft)/'context_bias.pt').exists():os.environ['SD_BIAS_FILE']=str(Path(draft)/'context_bias.pt')
 else:os.environ.pop('SD_BIAS_FILE',None)
 kw=dict(disable_log_stats=False,model=str(TARGET),dtype='bfloat16',enable_lora=True,max_lora_rank=64 if DOMAIN=='kicad' else 32,max_loras=1,max_model_len=16384 if DOMAIN=='kicad' else (8192 if DOMAIN=='nanocoder' else 5120),max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',async_scheduling=False,worker_extension_cls='safe_benchmark_worker.SafeWorker',compilation_config={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[1,2,4,8,16,32,64]})
 if os.environ.get('SD_PERFORMANCE_PROFILE')=='optimized':
  kw.update(async_scheduling=None,compilation_config={'mode':3})
 if DOMAIN=='nanocoder':kw['tokenizer']=str(ADAPTER)
 if spec:kw['speculative_config']={'method':'dflash','model':str(draft or PAIR/'draft'),'num_speculative_tokens':15}
 return LLM(**kw)
