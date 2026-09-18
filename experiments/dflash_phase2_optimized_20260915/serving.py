"""Persistent engine per pair/arm; task-separated closed-loop streaming measurements."""
from contract import *
import argparse,asyncio,os,sys,socket,subprocess,time

def subset(rows,n=8):
 ranked=sorted(rows,key=lambda r:len(r['input_ids']))
 base=[dict(ranked[k],cap=cap) for k,cap in zip([0,18,36,54,72,90,108,127],[1,16,64,64,64,64,64,2048])]
 return [dict(base[i%8],id=str(base[i%8]['id'])+f':gate:{i}') for i in range(max(8,n))]
def delta(before,after):
 out={}
 for k,v in after.items():
  if k=='num_spec_tokens':continue
  b=before.get(k,[0]*len(v) if isinstance(v,list) else 0)
  if isinstance(v,list):assert len(v)==len(b),'Counter shape changed'
  out[k]=[x-y for x,y in zip(v,b)] if isinstance(v,list) else v-b
 return out
async def measure(pair,method,n,task,port,small,process=None):
 import aiohttp
 from transformers import AutoTokenizer
 c=config(pair);tok=AutoTokenizer.from_pretrained(resolve(c['target_model']),local_files_only=True)
 def ids(r):return r['prompt_token_ids'] if 'prompt_token_ids' in r else tok.apply_chat_template(r['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False)
 rows=[dict(r,input_ids=ids(r),cap=2048) for r in read(resolve(c['eval'][task]))];assert len(rows)==128 and len({r['id'] for r in rows})==128
 warm=[dict(r,input_ids=ids(r),cap=64) for r in read(resolve(c['warmup']))];assert warm and not ({r['id'] for r in warm}&{r['id'] for r in rows})
 if small:rows=subset(rows,n)
 url=f'http://127.0.0.1:{port}'
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=7200)) as session:
  async def get(endpoint):
   async with session.get(url+endpoint) as r:r.raise_for_status();return await r.json()
  deadline=time.monotonic()+900
  while True:
   if process is not None and process.poll() is not None:raise RuntimeError('Service exited; inspect its runtime log')
   try:
    if (await get('/health'))['ready']:break
   except (aiohttp.ClientError,ConnectionError):pass
   if time.monotonic()>deadline:raise TimeoutError('Service did not start')
   await asyncio.sleep(2)
  async def one(r):
   t=time.perf_counter();first=None;output=[];finish=None
   async with session.post(url+'/generate',json={'input_ids':r['input_ids'],'max_tokens':r['cap']}) as response:
    response.raise_for_status()
    async for line in response.content:
     d=json.loads(line);finish=d['finish_reason']
     if d['ids'] and first is None:first=time.perf_counter()
     output+=d['ids']
   elapsed=time.perf_counter()-t
   assert output and finish is not None,'Empty or unfinished response'
   return dict(id=r['id'],input_ids=r['input_ids'],output_ids=output,cap=r['cap'],finish_reason=finish,seconds=elapsed,ttft=first-t,tpot=(elapsed-(first-t))/(len(output)-1) if len(output)>1 else None)
  for r in warm:await one(r)
  # Exercise the requested batch size before timing. Warmup cannot count as evaluation.
  await asyncio.gather(*[one(warm[i%len(warm)]) for i in range(n)])
  async with session.post(url+'/reset_prefix') as r:r.raise_for_status()
  before=await get('/stats');sem=asyncio.Semaphore(n)
  async def limited(r):
   async with sem:return await one(r)
  start=time.perf_counter();outputs=await asyncio.gather(*(limited(r) for r in rows));elapsed=time.perf_counter()-start
  # Flush scheduler metrics only after drain; this is outside timed workload.
  await asyncio.sleep(1)
  after=await get('/stats');jit=sum(x['jit_events'] for x in after['workers'])-sum(x['jit_events'] for x in before['workers'])
  d=dict(complete=True,timing_valid=jit==0,pair=pair,task=task,method=method,clients=n,rows=outputs,elapsed_seconds=elapsed,before=before,after=after,counters=delta(before['counts'],after['counts']),fingerprint=fingerprint(pair),export_sha=sha(run(pair)/'serving_export/provenance.json') if method=='mapped' else None,preflight=small,timing='Aggregate includes drain; request latency begins after client semaphore acquisition; loopback HTTP; prefix cache reset before each cell',jit_events=jit)
  folder='preflight_serving' if small else 'serving'
  put(run(pair)/folder/f'{method}_{task}_c{n}.json',d)
  if jit and not small:raise RuntimeError('JIT occurred during measured workload; raw cell saved, not valid timing')
def main():
 p=argparse.ArgumentParser();p.add_argument('--pair',required=True);p.add_argument('--method',required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();assert a.method in methods(a.pair)
 if not a.preflight:gate(a.pair,'serving')
 c=config(a.pair)
 env=dict(os.environ,PHASE2_PAIR=a.pair,PHASE2_METHOD=a.method,PHASE2_VLLM_TRANSFER='1',VLLM_BATCH_INVARIANT='0',VLLM_USE_V2_MODEL_RUNNER='1' if a.pair=='T4' else '0',VLLM_NO_USAGE_STATS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 env['PYTHONPATH']=os.pathsep.join(map(str,[HERE/'inference/t4_bootstrap',HERE/'bootstrap',HERE,OLD,UP,ROOT/'experiments/dflash_transformers_20260912/upstream']))
 if a.pair=='T4' and a.method=='mapped':env.update(CROSS_BRIDGE='1',CROSS_SOURCE_TOKENIZER=str(resolve(c['source_model'])),CROSS_TARGET_TOKENIZER=str(resolve(c['target_model'])))
 else:env['CROSS_BRIDGE']='0'
 with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
 log=run(a.pair)/'logs'/f'{a.method}_{"small" if a.preflight else "full"}.log';log.parent.mkdir(parents=True,exist_ok=True)
 with log.open('a') as f:
  proc=subprocess.Popen([sys.executable,'-m','uvicorn','server:app','--host','127.0.0.1','--port',str(port),'--no-access-log'],cwd=HERE,env=env,stdout=f,stderr=subprocess.STDOUT)
  try:
   for t in TASKS:
    for n in clients(a.pair):
     out=run(a.pair)/('preflight_serving' if a.preflight else 'serving')/f'{a.method}_{t}_c{n}.json'
     if out.exists():
      d=read(out);assert d['fingerprint']==fingerprint(a.pair),'Stale cell cannot be reused'
      if a.method=='mapped':assert d['export_sha']==sha(run(a.pair)/'serving_export/provenance.json'),'Checkpoint changed since saved cell'
      if d.get('complete') and d.get('timing_valid'):continue
      raise RuntimeError(f'Review existing invalid cell before retry: {out}')
     asyncio.run(measure(a.pair,a.method,n,t,port,a.preflight,proc))
  finally:
   # Only this runner's child server, never other Slurm jobs/processes.
   proc.terminate()
   try:proc.wait(timeout=30)
   except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=='__main__':main()
