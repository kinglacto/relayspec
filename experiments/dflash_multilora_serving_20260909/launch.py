import control as c
from pathlib import Path
R=Path(__file__).resolve().parent;P=c.BASE+'/experiments/dflash_lora_pilot_20260906'
EXTRA=f'''export PYTHONPATH={c.REMOTE}/setup/runtime:{c.REMOTE}:{P}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export SD_BATCH_BANK={c.REMOTE}/setup/triple_bank.pt
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT={P}/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR={P}/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR={P}/setup/cache_safe_v1/triton
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK'''
def stage(mode,tag,concurrency,port):
 name=f'{tag}_{mode}_c{concurrency}'
 cmd=f'''python server.py > setup/{name}_server.log 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
python benchmark.py --tag {tag} --concurrency {concurrency}
'''
 c.shell(name,cmd,EXTRA+f'\nexport SD_BATCH_MODE={mode}\nexport SD_PORT={port}')
 return name
if __name__=='__main__':
 import sys
 stages=[stage(m,'gate',6,18410+i) for i,m in enumerate(['ar','native','mapped'])]
 c.sync()
 for s in stages:c.c.submit(s,minutes=35)
