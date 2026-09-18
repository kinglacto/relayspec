from pathlib import Path
import control as c
R=Path(__file__).resolve().parent;P=c.BASE+'/experiments/dflash_lora_pilot_20260906'
EXTRA=f'''export PYTHONPATH={c.REMOTE}/setup/runtime:{c.REMOTE}:{P}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export SD_BATCH_BANK={c.BASE}/experiments/dflash_serving_traffic_20260909/setup/triple_bank.pt
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT={P}/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR={P}/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR={P}/setup/cache_safe_v1/triton
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export SD_WARMUP_MAX_ATTEMPTS=5
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK'''
def stage(mode,policy,tag,rep,port):
 name=f'trial{rep}_{tag}_{policy}_{mode}'
 cmd=f'''python server.py > setup/{name}_server.log 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
python benchmark.py --tag {tag} --concurrency 12
'''
 return c.shell(name,cmd,EXTRA+f'\nexport SD_BATCH_MODE={mode}\nexport SD_ROUTE_MODE={policy}\nexport SD_PORT={port}\nexport SD_TRIAL=trial{rep}\nexport SD_REQUEST_FILE=requests_trial{rep}.json')
if __name__=='__main__':
 import json,time
 assert json.loads((R/'validation/local_release.json').read_text())['passed']
 names=[stage(m,p,'gate',0,18900+i) for i,(m,p) in enumerate([('native','learned'),('mapped','learned'),('mapped','oracle'),('ar','learned')])]
 c.sync();ids=[c.c.submit(n,minutes=15) for n in names]
 while True:
  raw=c.c.ssh('sacct -n -P -j '+','.join(ids)+' --format=JobID,State,ElapsedRaw');states={a[0]:a[1:] for line in raw.splitlines() if (a:=line.split('|'))[0] in ids};print('ROUTER_GATES',states,flush=True)
  if any(v[0].split()[0] in ['FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','NODE_FAIL'] for v in states.values()):c.c.reconcile();raise RuntimeError(states)
  if len(states)==4 and all(v[0]=='COMPLETED' for v in states.values()):break
  time.sleep(120)
 c.c.reconcile()
 from fetch import fetch
 fetch(['measurements','validation','setup']);print('ROUTER_GATES_READY',flush=True)
