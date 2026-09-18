"""One warmed real vLLM engine per method; tiny requests at all planned client counts."""
from pathlib import Path
import sys,os,socket,subprocess,asyncio,time,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from serve import measure
method=sys.argv[1];cfg=R/'validation_audit/T1.json';c=read(cfg)
with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
cache=ROOT/'experiments/dflash_phase2_20260913/runtime_cache';cache.mkdir(exist_ok=True)
env={**os.environ,'PHASE2_CONFIG':str(cfg),'PHASE2_METHOD':method,'PHASE2_PREFLIGHT':'1','PHASE2_VLLM_TRANSFER':'1','PYTHONPATH':str(R/'worker_bootstrap')+os.pathsep+str(R),'HF_HOME':str(cache/'hf'),'XDG_CACHE_HOME':str(cache),'VLLM_CACHE_ROOT':str(cache/'vllm'),'TORCHINDUCTOR_CACHE_DIR':str(cache/'inductor'),'TRITON_CACHE_DIR':str(cache/'triton'),'VLLM_CONFIG_ROOT':str(cache/'vllm_config'),'VLLM_NO_USAGE_STATS':'1'}
logpath=R/'validation_audit'/f'serve_{method}.log'
with logpath.open('w') as log:
 server=subprocess.Popen([sys.executable,'-m','uvicorn','serve_server:app','--host','127.0.0.1','--port',str(port),'--no-access-log'],env=env,cwd=R,stdout=log,stderr=subprocess.STDOUT)
 try:
  for clients in ([int(x) for x in sys.argv[2:]] or [1,4,8,16,32]):
   asyncio.run(measure(c,method,clients,port,True));print(method,clients,'finished',flush=True)
 finally:
  server.terminate()
  try:server.wait(timeout=30)
  except subprocess.TimeoutExpired:server.kill();server.wait()
