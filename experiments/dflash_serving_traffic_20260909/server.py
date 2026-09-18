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
R=Path(__file__).resolve().parent;ROOT=R.parents[1];MODE=os.environ['SD_BATCH_MODE']
ADAPTERS=[LoRARequest('math',1,str(ROOT/'model_staging/qwen3_4b_math_lora_20260906/math_grpo')),LoRARequest('kicad',2,str(ROOT/'experiments/dflash_kicad_mechanism_20260908/adapter')),LoRARequest('rust',3,str(ROOT/'experiments/dflash_coding_lora_20260908/adapter'))]
engine=None
@asynccontextmanager
async def life(app):
 global engine
 kw=dict(model=str(ROOT/'model_staging/dflash_qwen3_4b/target'),dtype='bfloat16',enable_lora=True,max_lora_rank=64,max_loras=3,max_cpu_loras=3,max_model_len=16384,max_num_seqs=12,max_num_batched_tokens=8192,gpu_memory_utilization=.8,enable_prefix_caching=False,attention_config={'backend':'FLASH_ATTN'},seed=0,generation_config='vllm',async_scheduling=False,disable_log_stats=False,worker_extension_cls='batch_worker.BatchWorker',compilation_config={'mode':0,'cudagraph_mode':'FULL','cudagraph_capture_sizes':[1,2,4,8,16,32,64,128,192]})
 if MODE!='ar':kw['speculative_config']={'method':'dflash','model':str(ROOT/'model_staging/dflash_qwen3_4b/draft'),'num_speculative_tokens':15,'disable_padded_drafter_batch':False}
 engine=AsyncLLM.from_engine_args(AsyncEngineArgs(**kw),stat_loggers=[CounterLogger])
 for adapter in ADAPTERS:await engine.add_lora(adapter);await engine.pin_lora(adapter.lora_int_id)
 if MODE!='ar':await engine.collective_rpc('sd_assert_sharing')
 await engine.collective_rpc('sd_install_monitor')
 yield
 engine.shutdown()
app=FastAPI(lifespan=life)
@app.get('/health')
async def health():await engine.check_health();return {'ready':True,'mode':MODE}
@app.get('/stats')
async def stats():return {'counts':CounterLogger.totals,'worker':await engine.collective_rpc('sd_batch_stats'),'jit':await engine.collective_rpc('sd_stats')}
@app.post('/kernel_check')
async def kernel():return await engine.collective_rpc('sd_kernel_check')
@app.post('/generate')
async def generate(body:dict):
 domain=body.get('domain');tokens=body.get('prompt_token_ids');cap=body.get('max_tokens')
 if type(domain)!=int or domain not in range(3) or not isinstance(tokens,list) or not tokens or any(type(x)!=int or x<0 or x>=151936 for x in tokens) or type(cap)!=int or not 0<cap<=(8192 if domain==1 else 2048) or len(tokens)+cap>16384:raise HTTPException(422,'Invalid target ID, tokens or response cap')
 request_id=uuid.uuid4().hex
 async def stream():
  try:
   params=SamplingParams(temperature=0,top_p=1,top_k=-1,seed=0,max_tokens=cap,output_kind=RequestOutputKind.DELTA)
   async for out in engine.generate({'prompt_token_ids':tokens},params,request_id,lora_request=ADAPTERS[domain]):
    o=out.outputs[0];yield json.dumps({'ids':list(o.token_ids),'text':o.text,'finish_reason':o.finish_reason})+'\n'
  except asyncio.CancelledError:
   await engine.abort(request_id);raise
 return StreamingResponse(stream(),media_type='application/x-ndjson')
if __name__=='__main__':
 import uvicorn
 uvicorn.run(app,host='127.0.0.1',port=int(os.environ['SD_PORT']),log_level='warning',access_log=False)
