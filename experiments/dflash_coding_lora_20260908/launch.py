"""Finite Slurm stages; fixed active target LoRA in every inference path."""
import control as c
import json
from pathlib import Path
R=Path(__file__).resolve().parent;B=c.BASE;P=B+'/experiments/dflash_lora_pilot_20260906'
EXTRA=f'''export PYTHONPATH={P}/setup/safe_draft_runtime:{c.REMOTE}:{P}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_BATCH_INVARIANT=1
export VLLM_CACHE_ROOT={P}/setup/cache_safe_v1/vllm
export TORCHINDUCTOR_CACHE_DIR={P}/setup/cache_safe_v1/inductor
export TRITON_CACHE_DIR={P}/setup/cache_safe_v1/triton
unset SD_CONTEXT_SCALE
unset SD_CAPTURE_INDEX
unset SD_CAPTURE_DENSE_CHECK'''
def submit(stage,cmd,gpus=1,minutes=30):
 c.shell(stage,cmd,EXTRA);c.sync();return c.c.submit(stage,gpus=gpus,minutes=minutes)
def group(label,program,args,minutes=60):
 stages=[c.shell(f'{label}_{i}',f'python {program} {args} --worker {i} --workers 4',EXTRA) for i in range(4)]
 c.sync();return [c.c.submit(s,gpus=1,minutes=minutes) for s in stages]
if __name__=='__main__':
 submit('collection_check','python generate.py --tag check_native --count 32 --cap 4096\npython capture.py --tag check_native\npython validate_collection.py --tag check_native --count 32\npython check.py --kind fusion_r56\npython boundary.py --kind fusion_r56',minutes=30)
