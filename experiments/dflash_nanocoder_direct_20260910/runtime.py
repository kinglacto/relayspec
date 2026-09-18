"""All runtime paths enforce the same frozen NanoCoder-LoRA deployment target."""
from common import *
ADAPTER=R.parent/'dflash_nanocoder_20260909/adapter'
def request():
 from vllm.lora.request import LoRARequest
 return LoRARequest('nanocoder',1,str(ADAPTER))
def llm(spec=False,pool=False,draft=None):
 from vllm import LLM
 import os
 if draft and (Path(draft)/'mlp.pt').exists():os.environ['SD_DIRECT_MLP']=str(Path(draft)/'mlp.pt')
 else:os.environ.pop('SD_DIRECT_MLP',None)
 assert os.environ.get('VLLM_BATCH_INVARIANT')=='1'
 long=os.environ.get('SD_LONG')=='1'
 kw=dict(disable_log_stats=False,model=str(PAIR/'target'),tokenizer=str(ADAPTER),dtype='bfloat16',enable_lora=True,max_lora_rank=32,max_loras=1,max_model_len=20480 if long else 8192,max_num_seqs=16 if long else 16,max_num_batched_tokens=20480 if long else 8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',async_scheduling=False)
 if pool:kw.update(max_model_len=20480 if long else 8192,runner='pooling',hf_overrides={'architectures':['CaptureQwen3ForCausalLM']},pooler_config={'task':'token_embed'},enable_chunked_prefill=False,compilation_config={'mode':0})
 else:kw.update(worker_extension_cls='worker.DirectWorker',compilation_config={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[1,2,4,8,16,32,64]})
 if spec:kw['speculative_config']={'method':'dflash','model':str(draft or PAIR/'draft'),'num_speculative_tokens':15}
 return LLM(**kw)
