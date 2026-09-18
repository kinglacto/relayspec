from common import *
ADAPTER=R.parent/'dflash_kicad_mechanism_20260908/adapter' if DOMAIN=='kicad' else BASE/'model_staging/qwen3_4b_math_lora_20260906/math_grpo'
def request():
 from vllm.lora.request import LoRARequest
 return LoRARequest(DOMAIN,1,str(ADAPTER))
def llm(spec=False,pool=False,draft=None):
 from vllm import LLM
 assert os.environ.get('VLLM_BATCH_INVARIANT')=='1'
 if draft and (Path(draft)/'context_bias.pt').exists():os.environ['SD_BIAS_FILE']=str(Path(draft)/'context_bias.pt')
 else:os.environ.pop('SD_BIAS_FILE',None)
 kw=dict(disable_log_stats=False,model=str(PAIR/'target'),dtype='bfloat16',enable_lora=True,max_lora_rank=64 if DOMAIN=='kicad' else 32,max_loras=1,max_model_len=16384 if DOMAIN=='kicad' else 5120,max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',async_scheduling=False,worker_extension_cls='safe_benchmark_worker.SafeWorker',compilation_config={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[1,2,4,8,16,32,64]})
 if spec:kw['speculative_config']={'method':'dflash','model':str(draft or PAIR/'draft'),'num_speculative_tokens':15}
 return LLM(**kw)
def data(split):
 if DOMAIN=='kicad':p=R.parent/'dflash_kicad_mapping_20260908/setup'/('eval.json' if split=='eval' else 'train.json')
 else:p=R.parent/('dflash_workload_transfer_20260908/setup/math_eval.json' if split=='eval' else 'dflash_lora_pilot_20260906/setup/math_train.json')
 return json.loads(p.read_text())
