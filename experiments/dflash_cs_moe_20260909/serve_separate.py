"""Two persistent vLLM targets on one allocated GPU; one global request at a time.

Parent timed RPC includes engine selection, IPC, adapter/fusion selection and
generation. Acceptance instrumentation runs in separate untimed RPCs.
"""
from common import *
import argparse,os,time,multiprocessing as mp,traceback

def child(pipe,target,mode):
 try:
  os.environ['SD_ENGINE_TARGET']=target
  from vllm import LLM,SamplingParams
  from vllm.lora.request import LoRARequest
  sys.path.insert(0,str(R.parent/'dflash_workload_transfer_20260908'))
  import position_metrics
  position_metrics.install()
  from acceptance_metrics import snapshot,delta
  cs=target=='cs'
  kw=dict(model=str(R.parent/'dflash_cs_awq_20260909/target' if cs else PAIR/'target'),dtype='bfloat16',max_model_len=16384,max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.4,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',async_scheduling=False,disable_log_stats=False,worker_extension_cls='deployment_worker.SharedWorker',compilation_config={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[1,2,4,8,16,32,64]})
  if not cs:kw.update(enable_lora=True,max_lora_rank=64,max_loras=2)
  if mode!='ar':kw['speculative_config']={'method':'dflash','model':str(PAIR/'draft'),'num_speculative_tokens':15}
  engine=LLM(**kw)
  if mode!='ar':sharing=engine.collective_rpc('sd_assert_sharing')
  else:sharing=None
  adapters=[LoRARequest('math',1,str(BASE/'model_staging/qwen3_4b_math_lora_20260906/math_grpo')),LoRARequest('kicad',2,str(R.parent/'dflash_kicad_mechanism_20260908/adapter')),None]
  tok=engine.get_tokenizer();pipe.send({'ready':True,'sharing':sharing,'target':target})
  pending=None;before=None;counts=None
  while True:
   command,payload=pipe.recv()
   if command=='close':pipe.send({'closed':True});return
   if command=='monitor':engine.collective_rpc('sd_install_monitor');pipe.send(engine.collective_rpc('sd_model_memory'));continue
   if command=='switch':
    assert (payload==2)==cs
    pipe.send(engine.collective_rpc('sd_select',args=(payload,)));continue
   if command in ['prepare','warm']:
    d,row,cap=payload;assert (d==2)==cs
    ids=tok.apply_chat_template(row['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
    pending=(d,[{'prompt_token_ids':ids}],SamplingParams(temperature=0,top_p=1,top_k=-1,max_tokens=cap,seed=0))
    if command=='warm':
     engine.collective_rpc('sd_select',args=(d,));engine.generate(pending[1],pending[2],lora_request=adapters[d],use_tqdm=False);pipe.send({'warmed':True});continue
    counts=snapshot(engine) if mode!='ar' else None;before=engine.collective_rpc('sd_stats');pipe.send({'prepared':True});continue
   if command=='run':
    assert pending is not None
    d,inputs,params=pending;t=time.perf_counter();routing=engine.collective_rpc('sd_select',args=(d,));route_seconds=time.perf_counter()-t
    out=engine.generate(inputs,params,lora_request=adapters[d],use_tqdm=False)[0].outputs[0]
    pipe.send({'output_ids':list(out.token_ids),'text':out.text,'finish_reason':out.finish_reason,'route_wall_seconds':route_seconds,'route_worker':routing});continue
   if command=='finish':
    after=engine.collective_rpc('sd_stats');pipe.send({**(delta(counts,snapshot(engine)) if counts is not None else {}),'device':after,'jit_changed':before[0]['jit_events']!=after[0]['jit_events']});pending=None;continue
   raise ValueError(command)
 except BaseException:
  pipe.send({'error':traceback.format_exc()});raise

def rpc(pipe,command,payload=None):
 pipe.send((command,payload))
 if not pipe.poll(900):raise TimeoutError('Engine RPC '+command)
 result=pipe.recv()
 if isinstance(result,dict) and 'error' in result:raise RuntimeError(result['error'])
 return result

def main(a):
 assert os.environ['SD_SERVE_MODE']==a.mode and os.environ['VLLM_BATCH_INVARIANT']=='1'
 assert json.loads((R/'validation/base_embedding_comparison.json').read_text())['exact_embedding_and_tied_head_equal']
 data=[json.loads((R.parent/'dflash_workload_transfer_20260908/setup/math_eval.json').read_text()),json.loads((R.parent/'dflash_kicad_mapping_20260908/setup/eval.json').read_text()),json.loads((R.parent/'dflash_cs_awq_20260909/setup/eval.json').read_text())]
 ctx=mp.get_context('spawn');pipes=[];processes=[];start=time.perf_counter()
 try:
  for target in ['math_kicad','cs']:
   parent,end=ctx.Pipe();p=ctx.Process(target=child,args=(end,target,a.mode));p.start();end.close();pipes.append(parent);processes.append(p)
   if not parent.poll(600):raise TimeoutError('Engine startup')
   ready=parent.recv();assert ready.get('ready'),ready
  for d in list(range(3))*2:rpc(pipes[int(d==2)],'warm',(d,data[d][0],32))
  memory=[rpc(p,'monitor') for p in pipes];setup=time.perf_counter()-start;active={0:1,1:2}
  if a.tag=='gate':
   indices=json.loads((R/'setup/probe_indices.json').read_text());order=[(d,indices[DOMAINS[d]][i]) for i in range(a.count) for d in range(3)];order.extend((d,indices[DOMAINS[d]][0]) for d in reversed(range(3)))
  else:order=[(d,i) for i in range(a.worker,a.count,a.workers) for d in range(3)]
  dst=R/f'measurements/separate_{a.mode}_{a.tag}/part{a.worker}.json';results=json.loads(dst.read_text())['rows'] if dst.exists() else []
  assert all(x['domain']==d and x['group_id']==data[d][i]['group_id'] for x,(d,i) in zip(results,order))
  for d,i in order[len(results):]:
   row=data[d][i];engine_id=int(d==2);pipe=pipes[engine_id];previous=active[engine_id];payload=(d,row,8192 if d==1 else 2048)
   rpc(pipe,'prepare',payload);t=time.perf_counter();out=rpc(pipes[int(d==2)],'run');seconds=time.perf_counter()-t;extra=rpc(pipe,'finish');cold=None
   if extra.pop('jit_changed'):
    cold=seconds;rpc(pipe,'switch',previous);rpc(pipe,'prepare',payload);t=time.perf_counter();out=rpc(pipes[int(d==2)],'run');seconds=time.perf_counter()-t;extra=rpc(pipe,'finish');assert not extra.pop('jit_changed')
   active[engine_id]=d
   results.append({**out,**extra,'domain':d,'domain_name':DOMAINS[d],'group_id':row['group_id'],'seconds':seconds,'cold_seconds':cold})
   put(dst,{'rows':results,'complete':len(results)==len(order),'worker':a.worker,'workers':a.workers,'mode':a.mode,'target_engines':2,'drafter_copies':0 if a.mode=='ar' else 2,'gpu_count':1,'memory_fraction_per_engine':.4,'engine_memory':memory,'setup_and_warmup_seconds':setup,'timing':'parent RPC round trip including IPC, engine selection, fusion routing and generation; instrumentation outside timer','memory_scope':'engine allocated/reserved includes KV and graph state; not weights-only','one_outstanding_request':True})
   print('SEPARATE',a.mode,len(results),len(order),d,seconds,flush=True)
 finally:
  for pipe,p in zip(pipes,processes):
   if p.is_alive():
    try:
     pipe.send(('close',None))
     if pipe.poll(15):pipe.recv()
    except Exception:pass
    p.join(15)
    if p.is_alive():p.terminate();p.join(10)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['ar','native','select','router','scratch'],required=True);p.add_argument('--tag',default='gate');p.add_argument('--count',type=int,default=2);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);main(p.parse_args())
