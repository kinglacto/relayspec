"""Loopback streaming service on canonical AsyncLLM. No custom decode loop."""
import os,json,asyncio,time,uuid
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI,HTTPException
from fastapi.responses import StreamingResponse
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind
from vllm.lora.request import LoRARequest
from counters import CounterLogger
from transformers import AutoTokenizer
from router import Router
from contract import messages
R=Path(__file__).resolve().parent;ROOT=R.parents[1];MODE=os.environ['SD_BATCH_MODE']
ADAPTERS=[LoRARequest('math',1,str(ROOT/'model_staging/qwen3_4b_math_lora_20260906/math_grpo')),LoRARequest('kicad',2,str(ROOT/'experiments/dflash_kicad_mechanism_20260908/adapter')),LoRARequest('nanocoder',3,str(ROOT/'experiments/dflash_nanocoder_20260909/adapter'))]
engine=None
resolved={}
router=Router(R/'setup/router');systems=json.loads((R/'setup/systems.json').read_text());route_mode=os.environ['SD_ROUTE_MODE'];tokenizer=None
assert route_mode in ['oracle','learned']
@asynccontextmanager
async def life(app):
 global engine,tokenizer,resolved
 base_tok=AutoTokenizer.from_pretrained(ROOT/'model_staging/dflash_qwen3_4b/target',local_files_only=True)
 tokenizer=[base_tok,base_tok,AutoTokenizer.from_pretrained(ROOT/'experiments/dflash_nanocoder_20260909/adapter',local_files_only=True)]
 kw=dict(model=str(ROOT/'model_staging/dflash_qwen3_4b/target'),dtype='bfloat16',enable_lora=True,max_lora_rank=64,max_loras=3,max_cpu_loras=3,max_model_len=16384,max_num_seqs=int(os.environ.get('SD_MAX_NUM_SEQS','12')),max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=True,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',async_scheduling=None,disable_log_stats=False,worker_extension_cls='batch_worker.BatchWorker',compilation_config={'mode':3})
 if os.environ.get('SD_PERFORMANCE_PROFILE')=='optimized':kw.update(async_scheduling=None,compilation_config={'mode':3})
 if MODE!='ar':kw['speculative_config']={'method':'dflash','model':os.environ.get('SD_POOLED_EXPORT',str(R/'exports/full/fusion_r56')) if MODE=='pooled' else str(ROOT/'model_staging/dflash_qwen3_4b/draft'),'num_speculative_tokens':15,'disable_padded_drafter_batch':False}
 engine=AsyncLLM.from_engine_args(AsyncEngineArgs(**kw),stat_loggers=[CounterLogger])
 resolved={'profile':os.environ.get('SD_PERFORMANCE_PROFILE'),'compilation':str(engine.vllm_config.compilation_config),'scheduler':str(engine.vllm_config.scheduler_config)}
 for adapter in ADAPTERS:await engine.add_lora(adapter);await engine.pin_lora(adapter.lora_int_id)
 if MODE!='ar':await engine.collective_rpc('sd_assert_sharing')
 await engine.collective_rpc('sd_install_monitor')
 yield
 engine.shutdown()
app=FastAPI(lifespan=life)
@app.get('/health')
async def health():await engine.check_health();return {'ready':True,'mode':MODE,'route_mode':route_mode}
@app.get('/stats')
async def stats():return {'resolved_configuration':resolved,'counts':CounterLogger.totals,'worker':await engine.collective_rpc('sd_batch_stats'),'jit':await engine.collective_rpc('sd_stats')}
@app.post('/verifier_audit')
async def verifier_audit(body:dict):
 if MODE=='ar':return {'mode':'ar','canonical_sampler':True}
 if body.get('enabled'):return await engine.collective_rpc('sd_enable_verifier_audit',args=(str(R/'validation'/f'{route_mode}_{MODE}_greedy_audit.jsonl'),))
 return await engine.collective_rpc('sd_disable_verifier_audit')
@app.post('/reset_prefix')
async def reset_prefix():return {'reset':await engine.reset_prefix_cache()}
@app.post('/kernel_check')
async def kernel():return await engine.collective_rpc('sd_kernel_check')
@app.post('/generate')
async def generate(body:dict):
 text=body.get('text');cap=body.get('max_tokens')
 if not isinstance(text,str) or not text.strip() or type(cap)!=int or not 0<cap<=8192:raise HTTPException(422,'Invalid user request or response cap')
 start=time.perf_counter()
 if route_mode=='learned':
  if 'domain' in body:raise HTTPException(422,'Automatic routing does not accept a target label')
  domain,probabilities=router.predict(text)
 else:
  domain=body.get('domain');probabilities=None
  if type(domain)!=int or domain not in range(3):raise HTTPException(422,'Invalid explicit target ID')
 route_seconds=time.perf_counter()-start
 start=time.perf_counter();tokens=tokenizer[domain].apply_chat_template(messages(domain,text,systems),tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False);render_seconds=time.perf_counter()-start
 if len(tokens)+cap>16384:raise HTTPException(422,'Context limit exceeded')
 request_id=uuid.uuid4().hex
 async def stream():
  try:
   yield json.dumps({'ids':[],'text':'','finish_reason':None,'selected_domain':domain,'route_probabilities':probabilities,'route_seconds':route_seconds,'render_seconds':render_seconds})+'\n'
   params=SamplingParams(temperature=0,top_p=1,top_k=-1,seed=0,max_tokens=cap,output_kind=RequestOutputKind.DELTA)
   async for out in engine.generate({'prompt_token_ids':tokens},params,request_id,lora_request=ADAPTERS[domain]):
    o=out.outputs[0];yield json.dumps({'ids':list(o.token_ids),'text':o.text,'finish_reason':o.finish_reason})+'\n'
  except asyncio.CancelledError:
   await engine.abort(request_id);raise
 return StreamingResponse(stream(),media_type='application/x-ndjson')
if __name__=='__main__':
 import uvicorn
 uvicorn.run(app,host='127.0.0.1',port=int(os.environ['SD_PORT']),log_level='warning',access_log=False)
