"""Fixed target LoRA per request; alternate math/KiCad on one shared engine.
All request latency includes the host routing RPC and GPU weight update when used.
No simultaneous heterogeneous requests are admitted by this experiment.
"""
from common import *
import argparse,time,os
sys.path.insert(0,str(R.parent/'dflash_workload_transfer_20260908'))
import position_metrics
position_metrics.install()
from vllm import LLM,SamplingParams
from vllm.lora.request import LoRARequest
from acceptance_metrics import snapshot,delta

def main(a):
 assert os.environ['VLLM_BATCH_INVARIANT']=='1';assert os.environ['SD_SERVE_MODE']==a.mode
 started=time.perf_counter()
 kw=dict(model=str(PAIR/'target'),dtype='bfloat16',enable_lora=True,max_lora_rank=64,max_loras=len(domains(a.bank)),max_model_len=16384,max_num_seqs=16,max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',async_scheduling=False,disable_log_stats=False,worker_extension_cls='deployment_worker.SharedWorker',compilation_config={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[1,2,4,8,16,32,64]})
 if a.mode!='ar':kw['speculative_config']={'method':'dflash','model':str(PAIR/'draft'),'num_speculative_tokens':15}
 engine=LLM(**kw);tok=engine.get_tokenizer()
 if a.mode!='ar':engine.collective_rpc('sd_assert_sharing')
 D=domains(a.bank);E=len(D)
 adapters=[LoRARequest('math',1,str(BASE/'model_staging/qwen3_4b_math_lora_20260906/math_grpo')),LoRARequest('kicad',2,str(R.parent/'dflash_kicad_mechanism_20260908/adapter')),LoRARequest('rust',3,str(R.parent/'dflash_coding_lora_20260908/adapter'))][:E]
 data=[json.loads((R.parent/'dflash_workload_transfer_20260908/setup/math_eval.json').read_text()),json.loads((R.parent/'dflash_kicad_mapping_20260908/setup/eval.json').read_text()),json.loads((R.parent/'dflash_coding_lora_20260908/setup/eval.json').read_text())][:E]
 def inp(row):return {'prompt_token_ids':tok.apply_chat_template(row['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)}
 for domain in list(range(E))*2:
  engine.collective_rpc('sd_select',args=(domain,));engine.generate([inp(data[domain][0])],SamplingParams(temperature=0,max_tokens=32,seed=0),lora_request=adapters[domain],use_tqdm=False)
 setup=time.perf_counter()-started;engine.collective_rpc('sd_install_monitor')
 if a.tag in ['probe','checkmix']:
  indices=json.loads((R/'setup/probe_indices.json').read_text())
  order=[(d,indices[D[d]][i]) for i in range(a.count) for d in range(E)]
  order += [(d,indices[D[d]][0]) for d in reversed(range(E))]
 else:order=[(d,i) for i in range(a.worker,a.count,a.workers) for d in range(E)]
 dst=R/'measurements'/f'shared_{a.bank}_{a.mode}_{a.tag}'/f'part{a.worker}.json';result=json.loads(dst.read_text())['rows'] if dst.exists() else []
 assert all(x['domain']==d and x['group_id']==data[d][i]['group_id'] for x,(d,i) in zip(result,order))
 for d,i in order[len(result):]:
  row=data[d][i];params=SamplingParams(temperature=0,max_tokens=8192 if D[d]=='kicad' else 2048,seed=0);inputs=[inp(row)]
  count0=snapshot(engine) if a.mode!='ar' else None;before=engine.collective_rpc('sd_stats');t=time.perf_counter()
  rt=time.perf_counter();routing=engine.collective_rpc('sd_select',args=(d,));route_seconds=time.perf_counter()-rt
  out=engine.generate(inputs,params,lora_request=adapters[d],use_tqdm=False)[0].outputs[0];seconds=time.perf_counter()-t;after=engine.collective_rpc('sd_stats');cold=None
  if before[0]['jit_events']!=after[0]['jit_events']:
   cold=seconds;engine.collective_rpc('sd_select',args=((d+1)%E,));count0=snapshot(engine) if a.mode!='ar' else None;t=time.perf_counter();rt=time.perf_counter();routing=engine.collective_rpc('sd_select',args=(d,));route_seconds=time.perf_counter()-rt
   out=engine.generate(inputs,params,lora_request=adapters[d],use_tqdm=False)[0].outputs[0];seconds=time.perf_counter()-t;assert engine.collective_rpc('sd_stats')[0]['jit_events']==after[0]['jit_events']
  result.append({**(delta(count0,snapshot(engine)) if count0 is not None else {}),'domain':d,'group_id':row['group_id'],'output_ids':list(out.token_ids),'text':out.text,'finish_reason':out.finish_reason,'seconds':seconds,'route_wall_seconds':route_seconds,'route_worker':routing,'cold_seconds':cold,'device':after})
  put(dst,{'rows':result,'complete':len(result)==len(order),'worker':a.worker,'workers':a.workers,'mode':a.mode,'bank':a.bank,'backend':'vllm','max_loras':E,'max_lora_rank':64,'setup_and_warmup_seconds':setup,'model_memory':engine.collective_rpc('sd_model_memory'),'timing':'routing RPC plus generation; one outstanding request; alternating adapted targets'})
  print('SHARED',a.mode,len(result),len(order),d,seconds,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['ar','native','select','router','scratch'],required=True);p.add_argument('--bank',choices=['pair','triple'],required=True);p.add_argument('--tag',default='probe');p.add_argument('--count',type=int,default=8);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);main(p.parse_args())
