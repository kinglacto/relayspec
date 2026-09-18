"""The same actual Prometheus BF16 target supplies generation, features, and verification."""
from common import *
def request():return None
def llm(spec=False,pool=False,draft=None):
 from vllm import LLM
 import os
 assert os.environ.get('VLLM_BATCH_INVARIANT')=='1'
 kw=dict(disable_log_stats=False,model=str(R/'target'),dtype='bfloat16',max_model_len=8192,max_num_seqs=32 if os.environ.get('SD_ROLLOUT')=='1' else 16,max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',async_scheduling=False)
 if pool:kw.update(runner='pooling',hf_overrides={'architectures':['CaptureQwen3ForCausalLM']},pooler_config={'task':'token_embed'},enable_chunked_prefill=False,compilation_config={'mode':0})
 else:kw.update(worker_extension_cls='full_target_worker.FullTargetWorker',compilation_config={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[1,2,4,8,16,32,64]})
 if spec:kw['speculative_config']={'method':'dflash','model':str(draft or PAIR/'draft'),'num_speculative_tokens':15}
 return LLM(**kw)
