"""Ordinary target HTTP service; one real vLLM AsyncLLM, no LoRA routing."""
import os,time,json,uuid
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from contract import *
path=resolve
R=HERE
from counters import CounterLogger
C=config(os.environ['PHASE2_PAIR']);METHOD=os.environ['PHASE2_METHOD'];engine=None
TARGET_VOCAB_SIZE=read(path(C['target_model'])/'config.json')['vocab_size']
@asynccontextmanager
async def life(app):
 global engine
 from transformers import AutoTokenizer
 global stop_ids
 from dflash.benchmark import stop_token_ids
 tok=AutoTokenizer.from_pretrained(path(C['target_model']),local_files_only=True)
 from transformers import GenerationConfig
 from types import SimpleNamespace
 stop_ids=stop_token_ids(SimpleNamespace(generation_config=GenerationConfig.from_pretrained(path(C['target_model']),local_files_only=True)),tok)
 from vllm.engine.arg_utils import AsyncEngineArgs
 from vllm.v1.engine.async_llm import AsyncLLM
 kw={'model':str(path(C['target_model'])),'dtype':'bfloat16','max_model_len':C['max_context'],'max_num_seqs':32,'max_num_batched_tokens':8192,'gpu_memory_utilization':.8,'enable_prefix_caching':True,'attention_config':{'backend':'FLASH_ATTN'},'seed':0,'generation_config':'vllm','async_scheduling':False,'enforce_eager':False,'compilation_config':{'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY'},'worker_extension_cls':'vllm_runtime.Phase2Worker'}
 if METHOD!='ar':kw['speculative_config']={'method':'dflash','model':str(run(C['pair'])/'serving_export') if METHOD=='mapped' else str(path(C['native_draft'])),'num_speculative_tokens':15,'disable_padded_drafter_batch':False}
 engine=AsyncLLM.from_engine_args(AsyncEngineArgs(**kw),stat_loggers=[CounterLogger]);await engine.collective_rpc('phase2_monitor');yield;engine.shutdown()
app=FastAPI(lifespan=life)
@app.get('/health')
async def health():await engine.check_health();return {'ready':True}
@app.get('/stats')
async def stats():
 import importlib.metadata as metadata
 return {'versions':{k:metadata.version(k) for k in ['vllm','torch','transformers']},'counts':dict(CounterLogger.totals),'workers':await engine.collective_rpc('phase2_stats'),'compilation':str(engine.vllm_config.compilation_config),'scheduler':str(engine.vllm_config.scheduler_config)}
@app.post('/reset_prefix')
async def reset():return {'reset':await engine.reset_prefix_cache()}
@app.post('/generate')
async def generate(body:dict):
 from vllm import SamplingParams
 from vllm.sampling_params import RequestOutputKind
 from fastapi import HTTPException
 ids=body.get('input_ids');cap=body.get('max_tokens')
 if not isinstance(ids,list) or not ids or any(type(i)!=int or not 0<=i<TARGET_VOCAB_SIZE for i in ids) or type(cap)!=int or not 0<cap<=2048:raise HTTPException(422,'Invalid tokens/cap')
 if len(ids)+cap>C['max_context']:raise HTTPException(422,'Context capacity exceeded')
 async def stream():
  params=SamplingParams(temperature=0,top_p=1,top_k=-1,seed=0,max_tokens=cap,output_kind=RequestOutputKind.DELTA,stop_token_ids=stop_ids)
  request_id=uuid.uuid4().hex
  try:
   async for output in engine.generate({'prompt_token_ids':ids},params,request_id):
    o=output.outputs[0];yield json.dumps({'ids':list(o.token_ids),'finish_reason':o.finish_reason})+'\n'
  finally:
   await engine.abort(request_id)
 return StreamingResponse(stream(),media_type='application/x-ndjson')
