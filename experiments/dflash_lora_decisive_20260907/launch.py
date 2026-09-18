from common import *
import control as s
EXTRA=f'''export PYTHONPATH={s.REMOTE}:{s.BASE}/experiments/dflash_lora_pilot_20260906
export VLLM_BATCH_INVARIANT=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1'''
SAFE=EXTRA+f'''
export PYTHONPATH={s.BASE}/experiments/dflash_lora_pilot_20260906/setup/safe_draft_runtime:{s.REMOTE}:{s.BASE}/experiments/dflash_lora_pilot_20260906
export VLLM_CACHE_ROOT={s.BASE}/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR={s.BASE}/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR={s.BASE}/experiments/dflash_lora_pilot_20260906/setup/cache_safe_v1/triton
unset SD_VERIFIER_AUDIT'''

def fetch_many(paths):
    j=s.access()
    try:
        raw=s.c.remote('from pathlib import Path\nimport json\nprint(json.dumps({p:json.loads(Path(p).read_text()) for p in '+repr(paths)+'}))')
    finally:s.c.ssh('scancel '+j)
    result=json.loads(raw)
    for p,d in result.items():put(R/p,d)
    return result

def main():
 s.sync()
 j=s.access()
 try:
  print(s.c.remote("exec(open('prepare.py').read())"))
 finally:s.c.ssh('scancel '+j)
 s.tasks([s.shell('check_'+k,f'python check.py --kind {k}\npython boundary.py --kind {k}',EXTRA) for k in ['fusion_r2','fusion_r56','draft_r3']],minutes=10)
 data=fetch_many([f'validation/{p}_{k}.json' for k in ['fusion_r2','fusion_r56','draft_r3'] for p in ['check_r3','boundary']])
 assert all(x['passed'] for x in data.values())
 s.c.state('bounded_training_checks_complete_pending_manual_audit')
if __name__=='__main__':main()
