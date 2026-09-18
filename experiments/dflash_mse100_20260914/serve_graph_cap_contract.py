"""Diagnostic top-10 target-logprob replay of the existing EOS/cap contract checks.
No full benchmark release, timing claim, or automatic numerical-disagreement waiver.
"""
import argparse,asyncio,json,os,socket,subprocess,sys,time
from pathlib import Path
os.environ['VLLM_BATCH_INVARIANT']='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dflash_phase2_20260913'))
from common import R,read,put,config,revision,sha
async def check(c,method,port):
 import aiohttp
 cases=read(HERE/'serving_graph_cap_cases.json')['cases'];out=HERE/'validation_graph_cap_contract'/f'serving_contract_{method}.json'
 result={'complete':False,'method':method,'contract_sha256':revision(c),'case_file_sha256':sha(HERE/'serving_graph_cap_cases.json'),'validator_sha256':sha(Path(__file__)),'valid_cases':[],'malformed_cases':[],'full_serving_approved':False,'diagnostic_only':True,'enforce_eager':False,'compilation_mode':0,'cudagraph_mode':'FULL','batch_invariant':True,'server_sha256':sha(HERE/'serve_graph_logprob_server.py')}
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as session:
  url=f'http://127.0.0.1:{port}';deadline=time.monotonic()+600
  while True:
   try:
    async with session.get(url+'/health') as response:
     if response.status==200 and (await response.json())['ready']:break
   except aiohttp.ClientError:pass
   if time.monotonic()>deadline:raise TimeoutError('Server startup; inspect separate contract log')
   await asyncio.sleep(2)
  async def generate(ids,cap):
   tokens=[];finish=[];logprobs=[]
   async with session.post(url+'/generate',json={'input_ids':ids,'max_tokens':cap}) as response:
    response.raise_for_status()
    async for line in response.content:
     item=json.loads(line);tokens+=item['ids'];logprobs+=item['logprobs']
     if item.get('finish_reason') is not None:finish.append(item['finish_reason'])
   assert len(tokens)==len(logprobs)
   return tokens,finish,logprobs
  for case in cases:
   ids,finish,logprobs=await generate(case['input_ids'],case['cap'])
   result['valid_cases'].append({'name':case['name'],'id':case['id'],'cap':case['cap'],'prompt_tokens':len(case['input_ids']),'output_ids':ids,'logprobs':logprobs,'finish_reasons':finish,'within_cap':0<len(ids)<=case['cap'],'reference_ids':case['reference_ids']})
   put(out,result)
  prompt=cases[0]['input_ids'];bad=[('empty_ids',{'input_ids':[],'max_tokens':1}),('negative_id',{'input_ids':[-1],'max_tokens':1}),('noninteger_id',{'input_ids':[1.5],'max_tokens':1}),('zero_cap',{'input_ids':prompt,'max_tokens':0}),('over_cap',{'input_ids':prompt,'max_tokens':2049}),('noninteger_cap',{'input_ids':prompt,'max_tokens':'64'}),('context_overflow',{'input_ids':[1]*c['max_context'],'max_tokens':1})]
  for name,body in bad:
   async with session.post(url+'/generate',json=body) as response:
    result['malformed_cases'].append({'name':name,'status':response.status,'response':await response.text()})
   put(out,result)
 result['complete']=True
 byname={x['name']:x for x in result['valid_cases']}
 result['coverage_complete']=all(x['within_cap'] for x in result['valid_cases']) and all(x['status']==422 for x in result['malformed_cases']) and 'stop' in byname['known_short_eos']['finish_reasons'] and len(byname['known_short_eos']['output_ids'])<64 and len(byname['long_prompt_cap1']['output_ids'])==1 and len(byname['full_output_cap']['output_ids'])==2048
 result['review_required']='Compare matched vLLM AR/native/mapped/EAGLE outputs and inspect every disagreement; Transformers references only identify test types. A different valid stopping point is unresolved coverage, not an automatic malformed-answer label.'
 put(out,result);print(method,'coverage_complete',result['coverage_complete'],flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--method',choices=['ar','native','mapped','eagle3'],required=True);a=p.parse_args();c=config(R/'configs/T1.json')
 with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
 env={**os.environ,'PHASE2_CONFIG':str(R/'configs/T1.json'),'PHASE2_METHOD':a.method,'PHASE2_PREFLIGHT':'1','PHASE2_VLLM_TRANSFER':'1','PYTHONPATH':str(R/'worker_bootstrap')+os.pathsep+str(R)+os.pathsep+str(HERE)}
 folder=HERE/'serving_runtime_logs/graph_cap_contract';folder.mkdir(parents=True,exist_ok=True)
 with (folder/(a.method+'.log')).open('w') as log:
  server=subprocess.Popen([sys.executable,'-m','uvicorn','serve_graph_logprob_server:app','--host','127.0.0.1','--port',str(port),'--no-access-log'],env=env,cwd=R,stdout=log,stderr=subprocess.STDOUT)
  try:asyncio.run(check(c,a.method,port))
  finally:
   server.terminate()
   try:server.wait(timeout=30)
   except subprocess.TimeoutExpired:server.kill();server.wait()
if __name__=='__main__':main()
