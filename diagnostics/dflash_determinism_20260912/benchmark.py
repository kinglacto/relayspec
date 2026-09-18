"""Pinned vLLM standalone latency benchmark; compilation enabled, one request."""
import os,sys,json,argparse,time,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path[:0]=[str(ROOT/'experiments/dflash_auf32_20260912'),str(ROOT/'experiments/dflash_lora_pilot_20260906')]
import runtime as rt
import benchmark_safe_r3 as b
from vllm import LLM
p=argparse.ArgumentParser();p.add_argument('--side',choices=['ar','native'],required=True);p.add_argument('--phase',choices=['gate','confirm','full'],default='gate');p.add_argument('--profile',choices=['compiled_custom','fast_workspace','fast_fixedgraph','invariant_sync','legacy'],default='compiled_custom');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
d=rt.DOMAIN
if a.profile=='optimized_audit':
 auditpath=R/'validation'/f'{d}_{a.side}_optimized_verifier.jsonl';auditpath.parent.mkdir(parents=True,exist_ok=True);os.environ['SD_VERIFIER_AUDIT']=str(auditpath)
rows=json.loads((rt.R/'setup'/f'{d}_eval.json').read_text())
refs={x['group_id']:x for x in json.loads((rt.R/'setup'/f'{d}_references.json').read_text())}
if a.phase=='gate':
 ids=json.loads((rt.R/'setup'/f'{d}_gate_ids.json').read_text());rows=[x for x in rows if x['group_id'] in ids]
if a.phase=='confirm':rows=rows[:16]
if a.phase=='full':
 approval=json.loads((R/'validation'/f'{d}_approved.json').read_text());assert approval['passed'] and approval['profile']==a.profile
config={}
def engine(spec=False,**ignored):
 kw=dict(model=str(rt.TARGET),dtype='bfloat16',enable_lora=True,max_lora_rank=64 if d=='kicad' else 32,max_loras=1,max_model_len=16384 if d=='kicad' else (8192 if d=='nanocoder' else 5120),max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',worker_extension_cls='safe_benchmark_worker.SafeWorker',disable_log_stats=False)
 if a.profile in ['fast_workspace','fast_fixedgraph']:kw['attention_config']['flash_attn_max_num_splits_for_cuda_graph']=1
 if d=='nanocoder':kw['tokenizer']=str(rt.ADAPTER)
 if spec:kw['speculative_config']={'method':'dflash','model':str(rt.PAIR/'draft'),'num_speculative_tokens':15}
 if a.profile=='legacy':kw.update(async_scheduling=False,compilation_config={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[1,2,4,8,16,32,64]})
 else:kw.update(async_scheduling=False,compilation_config={'mode':3,**({'custom_ops':['all']} if a.profile in ['compiled_custom','fast_workspace','fast_fixedgraph'] else {})})
 if a.profile=='fast_fixedgraph':kw['compilation_config'].update(cudagraph_mode='FULL',cudagraph_capture_sizes=[16],max_cudagraph_capture_size=16)
 if a.profile=='optimized_audit':kw['worker_extension_cls']='audit_worker.AuditWorker'
 config.update(kw)
 e=LLM(**kw)
 if a.profile=='optimized_audit':e.collective_rpc('enable_verifier_audit',args=(str(auditpath),a.side))
 v=e.llm_engine.vllm_config
 config['resolved_compilation']=str(v.compilation_config);config['resolved_scheduler']=str(v.scheduler_config)
 return e
b.R=R;b.llm=engine;b.request=rt.request;b.rows=lambda split:rows if split=='eval' else json.loads((rt.R/'setup'/f'{d}_train.json').read_text())
original=b.put
def save(path,value):
 value.update(profile=a.profile,batch_invariant=os.environ.get('VLLM_BATCH_INVARIANT')=='1',compilation_mode=0 if a.profile=='legacy' else 3,engine_configuration=config,async_scheduling='see resolved_scheduler',cudagraph_mode='see resolved_compilation')
 value['reference_agreement']=[dict(group_id=x['group_id'],exact=(x['output_ids'],x['finish_reason'])==(refs[x['group_id']]['output_ids'],refs[x['group_id']]['finish_reason'])) for x in value.get('rows',[])]
 value['total_tokens']=sum(len(x['output_ids']) for x in value.get('rows',[]));value['total_seconds']=sum(x['seconds'] for x in value.get('rows',[]));value['tokens_per_second']=value['total_tokens']/value['total_seconds'] if value['total_seconds'] else None
 original(path,value)
b.put=save
a.tag='full';a.results_tag=f'{d}_{a.profile}_{a.phase}'+os.environ.get('SD_RESULT_SUFFIX','');a.count=len(rows);a.cap=8192 if d=='kicad' else 2048;a.worker=a.worker;a.workers=a.workers
b.bench(a)
