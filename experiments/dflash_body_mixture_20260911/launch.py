from pathlib import Path
import control as c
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
export SD_BODY_BANK={c.REMOTE}/setup/body_bank.pt
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export SD_WARMUP_MAX_ATTEMPTS=5'''
def stage(policy,mode,tag,rep,port,check=False):
 name=f'{policy}_{mode}_{tag}_{rep}'+('_check' if check else '')
 cmd=f'''python snapshot_runtime.py
python server.py > setup/{name}.log 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
python benchmark.py --tag {tag} --concurrency 12'''
 export=c.REMOTE+'/exports/'+('check' if check else 'full')+'/fusion_r56'
 return c.shell(name,cmd,EXTRA+f'\nexport SD_ROUTE_MODE={policy}\nexport SD_BATCH_MODE={mode}\nexport SD_TRIAL=trial{rep}\nexport SD_PORT={port}\nexport SD_REQUEST_FILE=requests_{policy}_trial{rep}.json\nexport SD_POOLED_EXPORT={export}')
