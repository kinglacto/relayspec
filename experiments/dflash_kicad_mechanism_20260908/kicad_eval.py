"""vLLM KiCad screen; author messages, BF16 target, greedy diagnostic deviation."""
from pathlib import Path
import json,sys,argparse,os
R=Path(__file__).resolve().parent;E=R.parent;B=E.parent
sys.path.insert(0,str(E/'dflash_lora_pilot_20260906'));sys.path.insert(0,str(E/'dflash_workload_transfer_20260908'))
import benchmark_safe_r3 as b
import position_metrics
position_metrics.install()
p=argparse.ArgumentParser();p.add_argument('--target',choices=['base','kicad'],required=True);p.add_argument('--side',choices=['ar','native'],required=True);p.add_argument('--count',type=int,default=4);p.add_argument('--tag',default='probe');p.add_argument('--cap',type=int,default=8192);a=p.parse_args()
def llm(spec=False,pool=False,draft=None):
 from vllm import LLM
 assert not pool and os.environ.get('VLLM_BATCH_INVARIANT')=='1'
 kw=dict(disable_log_stats=False,async_scheduling=False,worker_extension_cls='safe_benchmark_worker.SafeWorker',model=str(B/'model_staging/dflash_qwen3_4b/target'),dtype='bfloat16',enable_lora=True,max_lora_rank=64,max_loras=1,max_model_len=16384,max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',compilation_config={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[1,2,4,8,16,32,64]})
 if spec:kw['speculative_config']={'method':'dflash','model':str(B/'model_staging/dflash_qwen3_4b/draft'),'num_speculative_tokens':15}
 return LLM(**kw)
b.llm=llm;b.R=R
b.rows=lambda split:json.loads((R/'setup'/('probe.json' if a.tag=='probe' and split=='eval' else 'eval.json' if split=='eval' else 'warmup.json')).read_text())
from vllm.lora.request import LoRARequest
b.request=lambda:LoRARequest('kicad',1,str(R/'adapter')) if a.target=='kicad' else None
a.results_tag='kicad_'+a.tag+'_'+a.target;a.worker=0;a.workers=1
b.bench(a)
