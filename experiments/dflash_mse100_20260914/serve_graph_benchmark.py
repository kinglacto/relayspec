"""P5 closed-loop HTTP streaming clients, fixed 512-request workload, no routing."""
import argparse,asyncio,json,os,random,socket,subprocess,sys,time
from pathlib import Path
os.environ['VLLM_BATCH_INVARIANT']='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import *
async def measure(c,method,clients,port,preflight):
 import aiohttp
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(path(c['target_model']),local_files_only=True)
 def tokens(row):
  if 'prompt_token_ids' in row:return row['prompt_token_ids']
  return tok.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
 rows=[{**r,'task':task,'input_ids':tokens(r)} for task,file in c['eval'].items() for r in read(path(file))];assert len(rows)==512
 random.Random(42).shuffle(rows);warm=read(path(c['warmup']));url=f'http://127.0.0.1:{port}'
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=7200)) as session:
  async def get(endpoint):
   async with session.get(url+endpoint) as r:r.raise_for_status();return await r.json()
  deadline=time.monotonic()+600
  while True:
   try:
    if (await get('/health'))['ready']:break
   except (aiohttp.ClientError,ConnectionError):pass
   if time.monotonic()>deadline:raise TimeoutError('vLLM service startup failed; inspect server log')
   await asyncio.sleep(2)
  async def one(row,cap=2048):
   t=time.perf_counter();first=None;ids=[]
   async with session.post(url+'/generate',json={'input_ids':row['input_ids'],'max_tokens':cap}) as response:
    response.raise_for_status()
    async for line in response.content:
     item=json.loads(line)
     if item['ids'] and first is None:first=time.perf_counter()
     ids+=item['ids']
   elapsed=time.perf_counter()-t
   return {'id':row['id'],'task':row.get('task'),'output_ids':ids,'seconds':elapsed,'ttft':(first-t) if first else elapsed,'mean_tps':len(ids)/elapsed}
  # Exercise all disjoint warmup prompt lengths/tasks before measured requests.
  for row in warm:
   await one({**row,'input_ids':tokens(row)},64)
  for n in sorted(set([1,clients])):
   await asyncio.gather(*[one({**warm[i%len(warm)],'input_ids':tokens(warm[i%len(warm)])},64) for i in range(n)])
  async with session.post(url+'/reset_prefix') as response:response.raise_for_status()
  before=await get('/stats');sem=asyncio.Semaphore(clients)
  async def limited(row):
   async with sem:return await one(row,64 if preflight else 2048)
  t=time.perf_counter();outputs=await asyncio.gather(*[limited(r) for r in (rows[:max(clients,4)] if preflight else rows)]);seconds=time.perf_counter()-t;after=await get('/stats')
  jit=sum(r['jit_events'] for r in after['workers'])-sum(r['jit_events'] for r in before['workers'])
  result={'complete':True,'timing_valid':jit==0,'jit_during_measurement':jit,'pair':c['pair'],'method':method,'clients':clients,'rows':outputs,'elapsed_seconds':seconds,'mean_rollout_tps':sum(r['mean_tps'] for r in outputs)/len(outputs),'aggregate_tps':sum(len(r['output_ids']) for r in outputs)/seconds,'before':before,'after':after,'contract_sha256':revision(c),'preflight':preflight,'timing':'closed-loop loopback HTTP streaming; no semaphore wait in request latency; aggregate includes drain','acceptance_counters':{k:after['counts'].get(k,0)-before['counts'].get(k,0) for k in after['counts'] if isinstance(after['counts'][k],(int,float)) and k!='num_spec_tokens'},'acceptance_note':'Canonical scheduler counters; numerator/denominator names preserved for audit' }
  folder='validation_graph_uninstrumented' if preflight else 'cold_graph_serving' if jit else 'graph_serving_measurements';result.update(mapped_cell='T1_mse50_n8192_e3_lr0.001' if method=='mapped' else None,client_sha256=sha(Path(__file__)),server_sha256=sha(HERE/('serve_graph_eagle_server.py' if method=='eagle3' else 'serve_graph_server.py')),batch_invariant=True,compilation_mode=0,cudagraph_mode='FULL',logprob_instrumentation=False)
  put(HERE/folder/f'{method}_c{clients}.json',result)
  if jit and not preflight:raise RuntimeError('Measurement had compilation events; preserved as cold diagnostic, not a headline result')
def assert_reference(observed,reference):
 if not observed.get('complete') or not observed.get('preflight'):
  raise RuntimeError('Missing complete uninstrumented preflight')
 actual={row['id']:row['output_ids'] for row in observed['rows']}
 if len(actual)!=len(observed['rows']) or actual!=reference:
  raise RuntimeError('Uninstrumented preflight differs from reviewed graph-mode references; raw outputs preserved, full measurement not started')

async def checked_measure(c,method,clients,port,preflight,approval):
 # Recheck the actual non-logprob service before scaling in this same process.
 await measure(c,method,clients,port,True)
 if preflight:return
 observed=read(HERE/'validation_graph_uninstrumented'/f'{method}_c{clients}.json')
 assert_reference(observed,approval['preflight_reference_outputs'])
 # measure performs fresh warmup, drains all requests, resets APC and snapshots
 # counters; the validation pass is not part of the reported timed interval.
 await measure(c,method,clients,port,False)

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--method',choices=['ar','native','mapped','eagle3'],required=True);p.add_argument('--clients',type=int,choices=[1,4,8,16,32],required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args();c=config(a.config)
 assert c['pair']=='T1' and (a.preflight or read(R/'launch_state/scope.json')['launch_authorized']),'P5 scope authorization required'
 approval=None
 if not a.preflight:
  approval=read(HERE/'validation'/f'graph_serving_{a.method}_c{a.clients}_approved.json')
  assert approval['approved'] and approval['client_sha256']==sha(Path(__file__))
  assert approval['contract_sha256']==revision(c) and approval['method']==a.method and approval['clients']==a.clients
  assert approval['server_sha256']==sha(HERE/('serve_graph_eagle_server.py' if a.method=='eagle3' else 'serve_graph_server.py'))
 require_same_tokens(c)
 with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
 env={**os.environ,'PHASE2_CONFIG':str(Path(a.config).resolve()),'PHASE2_METHOD':a.method,'PHASE2_PREFLIGHT':'1' if a.preflight else '0','PHASE2_VLLM_TRANSFER':'1','PYTHONPATH':str(R/'worker_bootstrap')+os.pathsep+str(R)+os.pathsep+str(HERE)}
 folder=HERE/'serving_runtime_logs'/('graph_preflight' if a.preflight else 'graph_full');folder.mkdir(parents=True,exist_ok=True)
 with (folder/f'{a.method}_c{a.clients}.log').open('w') as log:
  server=subprocess.Popen([sys.executable,'-m','uvicorn',('serve_graph_eagle_server:app' if a.method=='eagle3' else 'serve_graph_server:app'),'--host','127.0.0.1','--port',str(port),'--no-access-log'],env=env,cwd=R,stdout=log,stderr=subprocess.STDOUT)
  try:asyncio.run(checked_measure(c,a.method,a.clients,port,a.preflight,approval))
  finally:
   server.terminate()
   try:server.wait(timeout=30)
   except subprocess.TimeoutExpired:server.kill();server.wait()
if __name__=='__main__':main()
