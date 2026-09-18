from common import *
import control_node06 as s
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
