"""Persistent engine per arm; preflight matrix must be manually released before scale."""
from shared import *
import argparse,os,socket,subprocess,sys,asyncio
from client import measure
p=argparse.ArgumentParser();p.add_argument('--method',choices=['ar','native','mapped'],required=True);p.add_argument('--preflight',action='store_true');a=p.parse_args()
if not a.preflight:gate('serving')
for folder in ['serving_exports','validation_serving_exports']:
 d=HERE/folder;d.mkdir(exist_ok=True);link=d/'T1'
 if not link.exists():link.symlink_to(HERE/'serving_export',target_is_directory=True)
with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
env=dict(os.environ,PHASE2_CONFIG=str(P/'configs/T1.json'),PHASE2_METHOD=a.method,PHASE2_PREFLIGHT='1' if a.preflight else '0',PHASE2_VLLM_TRANSFER='1',PYTHONPATH=str(P/'worker_bootstrap')+os.pathsep+str(P)+os.pathsep+str(HERE),VLLM_BATCH_INVARIANT='1',VLLM_NO_USAGE_STATS='1')
(HERE/'runtime_logs').mkdir(exist_ok=True)
with (HERE/'runtime_logs'/f'{a.method}_{"gate" if a.preflight else "full"}.log').open('w') as log:
 proc=subprocess.Popen([sys.executable,'-m','uvicorn','server:app','--host','127.0.0.1','--port',str(port),'--no-access-log'],env=env,cwd=HERE,stdout=log,stderr=subprocess.STDOUT)
 try:
  for clients in [1,4,8,16,32]:
   out=HERE/('validation_serving' if a.preflight else 'serving_measurements')/f'{a.method}_c{clients}.json'
   if out.exists() and read(out).get('complete') and read(out).get('timing_valid'):continue
   asyncio.run(measure(C,a.method,clients,port,a.preflight))
   if a.preflight and not read(out).get('timing_valid'):
    asyncio.run(measure(C,a.method,clients,port,True))
   print(a.method,clients,'complete',flush=True)
 finally:
  proc.terminate()
  try:proc.wait(timeout=30)
  except subprocess.TimeoutExpired:proc.kill();proc.wait()
