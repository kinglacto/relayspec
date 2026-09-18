if __name__ == '__main__':
 """Bounded profile test; reuse the existing vLLM benchmark and safe weight sharing."""
 import os,sys,json,argparse,hashlib
 from pathlib import Path
 R=Path(__file__).resolve().parent;ROOT=R.parents[1]
 p=argparse.ArgumentParser();p.add_argument('--domain',required=True);p.add_argument('--side',choices=['native','mapped'],required=True);p.add_argument('--profile',choices=['optimized','fixed_graph','invariant_compiled'],required=True);a=p.parse_args()
 os.environ['SD_DOMAIN']=a.domain
 os.environ['VLLM_BATCH_INVARIANT']='1' if a.profile=='invariant_compiled' else '0'
 os.environ['SD_PERFORMANCE_PROFILE']='optimized'
 if a.profile=='fixed_graph':
  os.environ['CUBLAS_WORKSPACE_CONFIG']=':16:8';os.environ['CUBLASLT_WORKSPACE_SIZE']='1'
 sys.path[:0]=[str(ROOT/'experiments/dflash_auf32_20260912'),str(ROOT/'experiments/dflash_lora_pilot_20260906'),str(ROOT/'experiments')]
 import runtime as rt
 import benchmark_safe_r3 as b
 import torch,vllm,transformers
 from vllm import LLM
 allrows=json.loads((rt.R/'setup'/f'{a.domain}_eval.json').read_text());gate=json.loads((rt.R/'setup'/f'{a.domain}_gate_ids.json').read_text())
 selected=[x for x in allrows if x['group_id'] in gate]
 selected += [x for x in allrows if x['group_id'] not in gate][:6-len(selected)]
 assert len(selected)==6
 config={};draft=R/'drafts'/a.domain
 assert draft.is_dir(),draft
 metadata=dict(profile=a.profile,domain=a.domain,torch=torch.__version__,vllm=vllm.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),job_id=os.environ.get('SLURM_JOB_ID'),batch_invariant=a.profile=='invariant_compiled',draft_path=str(draft),draft_config_sha256=hashlib.sha256((draft/'config.json').read_bytes()).hexdigest(),prompt_ids=[x['group_id'] for x in selected])
 def engine(spec=False,**ignored):
  kw=dict(model=str(rt.TARGET),dtype='bfloat16',enable_lora=True,max_lora_rank=64 if a.domain=='kicad' else 32,max_loras=1,max_model_len=16384 if a.domain=='kicad' else (8192 if a.domain=='nanocoder' else 5120),max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',worker_extension_cls='safe_benchmark_worker.SafeWorker',disable_log_stats=False,async_scheduling=None,compilation_config={'mode':3},speculative_config={'method':'dflash','model':str(draft if a.side=='mapped' else rt.PAIR/'draft'),'num_speculative_tokens':15})
  if a.domain=='nanocoder':kw['tokenizer']=str(rt.ADAPTER)
  if a.profile!='optimized':kw.update(async_scheduling=False,compilation_config={'mode':3,'custom_ops':['all']})
  if a.profile=='fixed_graph':
   kw['attention_config']['flash_attn_max_num_splits_for_cuda_graph']=1
   kw['compilation_config'].update(cudagraph_mode='FULL',cudagraph_capture_sizes=[16],max_cudagraph_capture_size=16)
  config.update(kw);e=LLM(**kw)
  metadata['resolved_compilation']=str(e.llm_engine.vllm_config.compilation_config);metadata['resolved_scheduler']=str(e.llm_engine.vllm_config.scheduler_config)
  return e
 b.R=R;b.llm=engine;b.request=rt.request;b.rows=lambda split:selected if split=='eval' else json.loads((rt.R/'setup'/f'{a.domain}_train.json').read_text())
 original=b.put
 def save(path,value):
  value.update(metadata);value.update(engine_configuration=config,compilation_mode=3,async_scheduling=config.get('async_scheduling'),cudagraph_mode=metadata.get('resolved_compilation'),requested_cudagraph_mode=config['compilation_config'].get('cudagraph_mode','default'))
  original(path,value)
 b.put=save
 a.tag='screen';a.results_tag=f'{a.domain}_{a.profile}';a.count=6;a.cap=1024 if a.domain=='kicad' else 512;a.worker=0;a.workers=1
 b.bench(a)
